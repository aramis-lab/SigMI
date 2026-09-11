from pathlib import Path

from omegaconf import OmegaConf
import pytest
import torch

from eval.metrics.factory import build_metric
from eval.registration.solvers.fireants_syn import MappingSyNLoss
from eval.registration.solvers.multires_svf import MultiResSVFSolver

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("name", ["mattes_mi", "nmi"])
def test_syn_histogram_loss_differentiates_both_images(name):
    torch.manual_seed(42)
    metric = build_metric(OmegaConf.load(ROOT / f"config/eval/metric/{name}.yaml"), None)
    assert not metric.differentiable_in_fixed_image
    fixed = torch.rand(1, 1, 17, 19, 21, requires_grad=True)
    moving = torch.rand_like(fixed, requires_grad=True)
    mask = torch.ones_like(fixed, dtype=torch.bool)
    cfg = OmegaConf.create({"mask_threshold": 0.999, "symmetrize_asymmetric_metrics": False})
    wrapper = MappingSyNLoss(metric, torch.eye(4, dtype=torch.float64), fixed.shape[2:], cfg)
    assert wrapper.symmetrize
    loss = wrapper(torch.cat([moving, mask], 1).permute(0, 1, 4, 3, 2),
                   torch.cat([fixed, mask], 1).permute(0, 1, 4, 3, 2))
    reference = (metric.tensor_loss(fixed, moving, mask) + metric.tensor_loss(moving, fixed, mask)) / 2
    torch.testing.assert_close(loss, reference)
    gradients = torch.autograd.grad(loss, (fixed, moving))
    assert all(torch.isfinite(gradient).all() and gradient.abs().sum() > 0 for gradient in gradients)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="checks CPU-tagged identity on CUDA")
def test_dense_only_svf_returns_cuda_computed_outputs():
    axes = [torch.linspace(-1, 1, n) for n in (34, 36, 38)]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    fixed = torch.exp(-((x + 0.2).square() * 7 + y.square() * 11 + z.square() * 5))[None, None]
    moving = torch.exp(-((x + 0.1).square() * 7 + (y + 0.05).square() * 11 + z.square() * 5))[None, None]
    affine = torch.diag(torch.tensor([1.2, 1.7, 2.1, 1.], dtype=torch.float64))
    sample = {"fixed": fixed, "moving": moving, "fixed_mask": torch.ones_like(fixed, dtype=torch.bool),
              "moving_mask": torch.ones_like(moving, dtype=torch.bool), "fixed_nifti_affine": affine,
              "moving_nifti_affine": affine.clone(), "initial_affine": torch.eye(3, 4)}
    solver_cfg = OmegaConf.load(ROOT / "config/eval/registration/solver/svf_trusted.yaml")
    solver_cfg.use_masks = False
    solver_cfg.base_dense_learning_rate = 0.04
    solver_cfg.regularization_base_weight = 400.
    for stage in solver_cfg.dense_stages:
        stage.n_iterations = 1
    cfg = OmegaConf.create({"solver": solver_cfg})
    metric = build_metric(OmegaConf.load(ROOT / "config/eval/metric/local_ncc.yaml"), None)
    result = MultiResSVFSolver(cfg, "cuda:0").register(metric, sample, None)
    assert result["displacement"].shape == (3, 34, 36, 38)
    assert result["displacement"].device.type == "cpu"
    assert torch.isfinite(result["displacement"]).all()
    assert torch.isfinite(result["warped_moving"]).all()
    assert result["displacement"].abs().max() > 0

