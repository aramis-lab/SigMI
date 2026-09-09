import pytest
import torch

from data.registration_transforms import identity_affine
from eval.metrics.mindssc import MINDSSCMetric
from eval.registration.solvers import convex_adam
from eval.registration.upstream_parity.convex_adam import _metric_cfg, _registration_cfg


@pytest.mark.parametrize("use_masks", [False, True])
def test_convex_adam_reads_dataset_mask_policy(monkeypatch, use_masks):
    fixed = torch.rand((1, 1, 8, 8, 8), generator=torch.Generator().manual_seed(44))
    mask = torch.zeros_like(fixed, dtype=torch.bool)
    mask[:, :, 1:7, 1:7, 1:7] = True
    sample = {
        "fixed": fixed, "moving": torch.roll(fixed, shifts=1, dims=4),
        "fixed_mask": mask, "moving_mask": mask,
        "spacing_xyz": torch.ones(3),
        "fixed_nifti_affine": torch.eye(4, dtype=torch.float64),
        "moving_nifti_affine": torch.eye(4, dtype=torch.float64),
        "initial_affine": identity_affine(),
    }
    cfg = _registration_cfg(n_iterations=0)
    cfg.dataset.use_masks = use_masks
    assert "use_masks" not in cfg.solver
    observed = []
    original = convex_adam.registration_sample_mapping

    def mapping(sample, role, device, use_masks):
        observed.append((role, use_masks))
        return original(sample, role, device, use_masks)

    monkeypatch.setattr(convex_adam, "registration_sample_mapping", mapping)
    solution = convex_adam.ConvexAdamSolver(cfg, "cpu", convex_stage_metric=None).register(
        MINDSSCMetric(_metric_cfg()), sample, None,
    )
    assert observed == [("fixed", use_masks), ("moving", use_masks)]
    assert solution["displacement"].shape == (3, 8, 8, 8)
    assert torch.isfinite(solution["displacement"]).all()
