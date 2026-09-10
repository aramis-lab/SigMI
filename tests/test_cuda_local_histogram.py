from pathlib import Path

from omegaconf import OmegaConf
import pytest
import torch

from eval.metrics.factory import build_metric
from eval.metrics.cuda_histogram import cuda_histogram_costs
from eval.metrics.histogram_cost_volume import histogram_cost_volume
from eval.metrics.local_histogram_reference import reference_tensor_costs
from eval.registration.mapping_utils import tensor_to_mapping
from eval.registration.solvers.convex_adam import ConvexAdamSolver
from utils.scripts.benchmark_local_histogram import check

ROOT = Path(__file__).parents[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA histogram kernel")
def test_local_and_global_histogram_parity():
    check()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA histogram kernel")
@pytest.mark.parametrize("name", ["mattes_mi", "nmi"])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_convex_adam_cuda_matches_local_reference(name, dtype):
    torch.set_num_threads(1)
    torch.manual_seed(61)
    cfg = OmegaConf.create({"solver": OmegaConf.load(ROOT / "config/eval/registration/solver/ca_lumir.yaml")})
    cfg.solver.use_masks = False
    cfg.solver.lambda_weight = .1
    cfg.solver.learning_rate = .01
    cfg.solver.dtype = dtype
    cfg.solver.n_iterations = 2
    cfg.solver.displacement_half_width = 1
    cfg.solver.inverse_consistency_iterations = 2
    metric_cfg = OmegaConf.load(ROOT / f"config/eval/metric/{name}.yaml")
    metric_cfg.num_bins = 8
    metric_cfg.local_cost.patch_size = 3
    fixed = torch.rand(1, 1, 6, 8, 10)
    sample = {
        "sample_id": "cuda-parity", "fixed": fixed,
        "moving": torch.roll(fixed, 1, 2), "fixed_mask": None, "moving_mask": None,
        "spacing_xyz": torch.ones(3),
        "fixed_nifti_affine": torch.eye(4, dtype=torch.float64),
        "moving_nifti_affine": torch.eye(4, dtype=torch.float64),
        "initial_affine": torch.eye(4),
    }
    results = []
    for backend in ("monai", "cuda"):
        metric_cfg.local_cost.backend = backend
        solver = ConvexAdamSolver(cfg, "cuda", convex_stage_metric=None)
        results.append(solver.register(build_metric(metric_cfg, None), sample, sample_dir=None))
    for key in ("displacement", "warped_moving"):
        torch.testing.assert_close(results[0][key], results[1][key], atol=2e-4, rtol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA histogram kernel")
@pytest.mark.parametrize("name", ["mattes_mi", "nmi"])
def test_global_cuda_matches_legacy_with_mask_holes_and_channels(name):
    torch.manual_seed(104)
    cfg = OmegaConf.load(ROOT / f"config/eval/metric/{name}.yaml")
    cfg.channel_mode = "all"
    cfg.local_cost.patch_size = 5
    metric = build_metric(cfg, None)
    first = torch.rand(1, 2, 6, 8, 10, device="cuda")
    second = torch.rand_like(first) * 7 + 3
    fm = torch.rand(1, 1, 6, 8, 10, device="cuda") > .2
    mm = torch.rand_like(fm.float()) > .35
    offsets = torch.tensor([[0,0,0],[-2,2,0],[2,0,-2]], device="cuda")
    maps = [tensor_to_mapping(v,m,torch.eye(4,dtype=torch.float64))
            for v,m in ((first,fm),(second,mm))]
    reference = histogram_cost_volume(metric,0,*maps,-offsets.T.float()/2,2)
    actual = cuda_histogram_costs(metric,first,second,fm,mm,offsets,2,local=False)
    torch.testing.assert_close(actual,reference,atol=3e-6,rtol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA histogram kernel")
@pytest.mark.parametrize("name", ["mattes_mi", "nmi"])
def test_native_width_histograms_with_repeated_background(name):
    torch.manual_seed(112)
    cfg = OmegaConf.load(ROOT / f"config/eval/metric/{name}.yaml")
    metric = build_metric(cfg, None)
    first = torch.rand(1, 1, 24, 28, 32)
    second = torch.rand_like(first)
    first[:, :, :12] = 0
    second[:, :, :12] = 0
    mask = torch.ones_like(first, dtype=torch.bool)
    expected = reference_tensor_costs(metric,first,second,mask,mask,(0,0,0),4)
    actual = cuda_histogram_costs(
        metric,first.cuda(),second.cuda(),mask.cuda(),mask.cuda(),
        torch.zeros(1,3,device="cuda",dtype=torch.int64),4)[0].cpu()
    print(f"{name} native-window error: {(actual-expected).abs().max().item()}")
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=5e-5)
