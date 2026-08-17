from omegaconf import OmegaConf
import pytest
import torch

from data.registration_transforms import identity_affine
from eval.registration.mapping_utils import registration_sample_mapping
from eval.registration.metrics.locor import LocorMetric
from eval.registration.metrics.ssd import SSDMetric
from eval.registration.exceptions import EmptyRegistrationOverlapError
from eval.registration.solvers.locor import (
    LocorSolver,
    _require_nonempty_stage_mask,
)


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
                "regularization_base_weight": 400.0,
                "n_scalings_and_squarings": 6,
                "image_smoothing_truncate": 4.0,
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


def _ssd_cfg():
    return OmegaConf.create(
        {
            "name": "ssd",
            "requires_checkpoint": False,
            "channel_mode": "first",
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
        }
    )


def test_empty_stage_masks_raise_project_specific_overlap_error():
    _require_nonempty_stage_mask(torch.ones(2, 2, 2, dtype=torch.bool), "fixed image")

    with pytest.raises(
        EmptyRegistrationOverlapError,
        match="warped moving image has no valid voxels",
    ):
        _require_nonempty_stage_mask(
            torch.zeros(2, 2, 2, dtype=torch.bool),
            "warped moving image",
        )


class VisualizationRecordingSSDMetric(SSDMetric):
    def __init__(self):
        super().__init__(_ssd_cfg())
        self.visualization_dirs = []

    def loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
        visualization_dir=None,
    ):
        self.visualization_dirs.append(visualization_dir)
        return super().loss_and_backward(
            fixed=fixed,
            warped_moving=warped_moving,
            weight=weight,
            cache_key=cache_key,
            retain_graph=retain_graph,
            visualization_dir=visualization_dir,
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
        "fixed_nifti_affine": torch.eye(4, dtype=torch.float64),
        "moving_nifti_affine": torch.eye(4, dtype=torch.float64),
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


def test_locor_passes_solver_owned_visualization_dir_at_every_stage(tmp_path):
    fixed = torch.rand(
        (1, 1, 8, 10, 12),
        generator=torch.Generator().manual_seed(22),
    )
    sample = {
        "sample_id": "locor-stage-visualization",
        "fixed": fixed,
        "moving": torch.roll(fixed, shifts=1, dims=4),
        "fixed_mask": None,
        "moving_mask": None,
        "spacing_xyz": torch.ones(3),
        "fixed_nifti_affine": torch.eye(4, dtype=torch.float64),
        "moving_nifti_affine": torch.eye(4, dtype=torch.float64),
        "initial_affine": identity_affine(),
    }
    registration_cfg = _registration_cfg()
    registration_cfg.solver.dense_stages = [
        {
            "n_iterations": 1,
            "deformation_learning_rate_multiplier": 1.0,
            "spline_grid_spacing_multiplier": 4.0,
            "deformation_sampling_spacing_multiplier": 1.0,
            "image_sampling_spacing_multiplier": 1.0,
            "sampling_coordinates_padding": None,
        }
    ]
    metric = VisualizationRecordingSSDMetric()

    LocorSolver(
        registration_cfg=registration_cfg,
        device="cpu",
    ).register(
        metric=metric,
        sample=sample,
        sample_dir=tmp_path,
    )

    assert metric.visualization_dirs == [
        tmp_path / "metric_stages" / "affine",
        tmp_path / "metric_stages" / "dense_1",
    ]
    assert (tmp_path / "metric_stages" / "affine").is_dir()
    assert (tmp_path / "metric_stages" / "dense_1").is_dir()


def test_locor_mapping_ignores_registration_mask_when_disabled():
    fixed = torch.zeros((1, 1, 4, 5, 6))
    fixed_mask = torch.zeros_like(fixed, dtype=torch.bool)
    fixed_mask[:, :, 1:3, 1:4, 1:5] = True
    sample = {
        "fixed": fixed,
        "fixed_mask": fixed_mask,
        "spacing_xyz": torch.tensor([1.0, 2.0, 3.0]),
        "fixed_nifti_affine": torch.diag(
            torch.tensor([1.0, 2.0, 3.0, 1.0], dtype=torch.float64)
        ),
    }

    mapping = registration_sample_mapping(
        sample,
        role="fixed",
        device="cpu",
        use_masks=False,
    )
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
        "fixed_nifti_affine": torch.diag(
            torch.tensor([1.0, 2.0, 3.0, 1.0], dtype=torch.float64)
        ),
    }

    mapping = registration_sample_mapping(
        sample,
        role="fixed",
        device="cpu",
        use_masks=True,
    )
    values, mask = mapping.sample().generate()

    assert values.shape == fixed.shape
    assert torch.equal(mask, fixed_mask)
