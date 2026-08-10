from omegaconf import OmegaConf
import torch

from data.registration_transforms import identity_affine
from eval.registration.metrics.locor import LocorMetric
from eval.registration.solvers.locor import LocorSolver
from eval.registration.solvers.locor import _locor_sample_mapping


def _metric_cfg():
    return OmegaConf.create(
        {
            "name": "locor",
            "requires_checkpoint": False,
            "channel_mode": "all",
            "feature_extractor": {
                "n_features": 2,
                "n_hidden_features": [2],
                "learning_rate": 0.01,
            },
            "local_least_squares": {
                "window_std": 0.8,
                "window_stride": 3,
                "window_truncate": 3.0,
                "matrix_solve_epsilon": 1.0e-4,
                "logarithm_epsilon": 1.0e-4,
            },
            "preprocessing": {
                "smoothing_std": 2.0 / 3.0,
                "smoothing_truncate": 4.0,
            },
            "static_feature_extractor_fit": {
                "enabled": True,
                "n_iterations": 1,
                "learning_rate": 0.01,
                "downsample_factor": 2,
                "window_stride": 3,
            },
        }
    )


def _registration_cfg():
    return OmegaConf.create(
        {
            "solver": {
                "name": "locor",
                "use_masks": False,
                "learning_rate_multiplier": 1.0,
                "bidirectional_for_symmetric_metrics": False,
                "base_dense_learning_rate": 0.04,
                "image_smoothing_truncate": 4.0,
                "regularization_base_weight": 400.0,
                "affine": {
                    "enabled": True,
                    "n_iterations": 1,
                    "transformation_learning_rate": 0.005,
                    "image_sampling_spacing_multiplier": 2.0,
                    "sampling_coordinates_padding": None,
                },
                "dense_stages": [],
            },
            "visualization": {"step_indices": [0]},
        }
    )


def test_locor_solver_uses_the_mapping_metric_boundary():
    fixed = torch.rand(
        (1, 1, 8, 10, 12),
        generator=torch.Generator().manual_seed(21),
    )
    sample = {
        "sample_id": "locor-mapping",
        "fixed": fixed,
        "moving": torch.roll(fixed, shifts=1, dims=4),
        "fixed_mask": None,
        "moving_mask": None,
        "spacing_xyz": torch.ones(3),
        "initial_affine": identity_affine(),
    }

    solution = LocorSolver(
        registration_cfg=_registration_cfg(),
        device="cpu",
    ).register(
        metric=LocorMetric(_metric_cfg()),
        sample=sample,
        sample_dir=None,
    )

    assert solution["displacement"].shape == (3, 8, 10, 12)
    assert solution["warped_moving"].shape == fixed.shape
    assert torch.isfinite(solution["displacement"]).all()
    assert torch.isfinite(solution["warped_moving"]).all()
    assert solution["debug_warped"][0]["displacement"].shape == (3, 8, 10, 12)
    torch.testing.assert_close(
        solution["debug_warped"][0]["displacement"],
        solution["displacement"],
    )


def test_locor_mapping_ignores_registration_mask_when_disabled():
    fixed = torch.zeros((1, 1, 4, 5, 6))
    fixed_mask = torch.zeros_like(fixed, dtype=torch.bool)
    fixed_mask[:, :, 1:3, 1:4, 1:5] = True
    sample = {
        "fixed": fixed,
        "fixed_mask": fixed_mask,
        "spacing_xyz": torch.tensor([1.0, 2.0, 3.0]),
    }

    mapping = _locor_sample_mapping(sample, role="fixed", use_masks=False)
    values, mask = mapping.sample().generate()

    assert values.shape == fixed.shape
    assert mask.all()
    torch.testing.assert_close(
        mapping.coordinate_system.grid_spacing_cpu(),
        sample["spacing_xyz"],
    )


def test_locor_mapping_passes_registration_mask_when_enabled():
    fixed = torch.zeros((1, 1, 4, 5, 6))
    fixed_mask = torch.zeros_like(fixed, dtype=torch.bool)
    fixed_mask[:, :, 1:3, 1:4, 1:5] = True
    sample = {
        "fixed": fixed,
        "fixed_mask": fixed_mask,
        "spacing_xyz": torch.tensor([1.0, 2.0, 3.0]),
    }

    mapping = _locor_sample_mapping(sample, role="fixed", use_masks=True)
    values, mask = mapping.sample().generate()

    assert values.shape == fixed.shape
    assert torch.equal(mask, fixed_mask)
