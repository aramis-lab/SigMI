import json
from functools import partial
from inspect import isabstract

from composable_mapping import CoordinateSystem, Identity, samplable_volume
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from eval.registration.metrics.cost_volume import enumerate_cost_volume
from eval.registration.metrics.interface import (
    RegistrationMetric,
)
from eval.registration.mapping_utils import (
    axis_aligned_nifti_affine,
    identity_mapping_filter,
    inner_grid_coordinate_system,
    mapping_values,
    moving_voxel_displacement,
    resample_mapping,
    sample_image_pair_and_valid_mask,
    smooth_mapping,
    tensor_to_mapping,
)
from eval.registration.metrics.locor import LocorMetric
from eval.registration.metrics.mindssc import MINDSSCMetric
from eval.registration.metrics.ssd import SSDMetric
from eval.registration.locor_upstream.registration import (
    _normalize,
    _smoothed_mapping,
)
from eval.registration.solvers.locor import (
    _active_direction_items,
)


def _ssd_cfg(channel_mode="first"):
    return OmegaConf.create(
        {
            "name": "ssd",
            "requires_checkpoint": False,
            "channel_mode": channel_mode,
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
        }
    )


def _locor_cfg():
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
                "window_stride": 2,
                "window_truncate": 3.0,
                "matrix_solve_epsilon": 1.0e-4,
                "logarithm_epsilon": 1.0e-4,
            },
            "static_feature_extractor_fit": {
                "enabled": True,
                "n_iterations": 1,
                "learning_rate": 0.01,
                "downsample_factor": 2,
                "window_stride": 2,
            },
        }
    )


def _mindssc_cfg():
    return OmegaConf.create(
        {
            "name": "mindssc",
            "requires_checkpoint": False,
            "radius": 1,
            "dilation": 2,
            "mask": {
                "erosion_kernel_size": 3,
                "erosion_threshold": 0.9,
                "downsample_factor": 2,
            },
            "loss_scale": 12.0,
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
        }
    )


def _mapping(values, mask=None):
    return tensor_to_mapping(
        image=values,
        mask=mask,
        nifti_affine=axis_aligned_nifti_affine(torch.ones(3)),
    )


def test_tensor_mapping_keeps_xyz_shape_and_spacing_order():
    values = torch.zeros((1, 1, 4, 5, 6))
    spacing_xyz = torch.tensor([1.0, 2.0, 3.0])

    mapping = tensor_to_mapping(
        image=values,
        mask=None,
        nifti_affine=axis_aligned_nifti_affine(spacing_xyz),
    )

    assert tuple(mapping.coordinate_system.spatial_shape) == (4, 5, 6)
    torch.testing.assert_close(
        mapping.coordinate_system.grid_spacing_cpu(),
        spacing_xyz,
    )


def test_tensor_mapping_keeps_full_voxel_to_world_geometry():
    values = torch.zeros((1, 1, 4, 5, 6))
    nifti_affine = torch.tensor(
        [
            [0.0, -2.0, 0.0, 12.0],
            [1.0, 0.0, 0.0, -4.0],
            [0.0, 0.0, 3.0, 7.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )

    mapping = tensor_to_mapping(
        image=values,
        mask=None,
        nifti_affine=nifti_affine,
    )

    torch.testing.assert_close(
        mapping.coordinate_system.from_voxel_coordinates.as_affine_matrix(),
        nifti_affine.to(values.dtype),
    )


def test_world_identity_includes_header_offset_in_evaluator_displacement():
    values = torch.zeros((1, 1, 4, 5, 6))
    fixed = tensor_to_mapping(
        image=values,
        mask=None,
        nifti_affine=torch.eye(4, dtype=torch.float64),
    )
    moving_affine = torch.eye(4, dtype=torch.float64)
    moving_affine[0, 3] = 2.0
    moving = tensor_to_mapping(
        image=values,
        mask=None,
        nifti_affine=moving_affine,
    )
    world_identity = Identity(dtype=torch.float32).assign_coordinates(
        fixed.coordinate_system
    )

    displacement = moving_voxel_displacement(world_identity, moving)

    torch.testing.assert_close(
        displacement[:, 0],
        torch.full_like(displacement[:, 0], -2.0),
    )
    torch.testing.assert_close(
        displacement[:, 1:],
        torch.zeros_like(displacement[:, 1:]),
    )


def test_world_identity_stays_zero_with_non_unit_voxel_spacing():
    values = torch.zeros((1, 1, 4, 5, 6))
    nifti_affine = torch.diag(
        torch.tensor([2.0, 3.0, 4.0, 1.0], dtype=torch.float64)
    )
    fixed = tensor_to_mapping(
        image=values,
        mask=None,
        nifti_affine=nifti_affine,
    )
    moving = tensor_to_mapping(
        image=values,
        mask=None,
        nifti_affine=nifti_affine,
    )
    world_identity = Identity(dtype=torch.float32).assign_coordinates(
        fixed.coordinate_system
    )

    displacement = moving_voxel_displacement(world_identity, moving)

    torch.testing.assert_close(displacement, torch.zeros_like(displacement))


class RecordingMetric(RegistrationMetric):
    name = "recording"
    is_symmetric = False
    channel_mode = "first"

    def __init__(self):
        self.input_shape = None

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        _ = role
        prepared = mapping_filter(image)
        if output_coordinate_system is not None:
            prepared = resample_mapping(prepared, output_coordinate_system)
        return prepared

    def initialize_pair(self, fixed, moving):
        _ = fixed, moving

    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        _ = fixed, moving

    def initialize_fixed_cache(self, fixed, cache_key=0):
        _ = fixed, cache_key

    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        _ = (
            direction_index,
            fixed,
            moving,
            displacement_mesh,
            sampling_spacing,
        )
        raise AssertionError("recording metric cost volume is not used")

    def loss(
        self,
        fixed,
        warped_moving,
        cache_key=0,
        visualization_dir=None,
    ):
        _ = cache_key, visualization_dir
        fixed_values, moving_values, _ = sample_image_pair_and_valid_mask(
            fixed,
            warped_moving,
            self.channel_mode,
        )
        self.input_shape = fixed_values.shape
        return (moving_values - fixed_values).square().mean()

    def loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
        visualization_dir=None,
    ):
        loss = self.loss(fixed, warped_moving, cache_key, visualization_dir)
        (weight * loss).backward(retain_graph=retain_graph)
        return loss.detach()

    def optimizers(self):
        return []


def test_ssd_preprocess_uses_solver_identity_filter_on_requested_grid():
    values = torch.rand(
        (1, 1, 10, 10, 10),
        generator=torch.Generator().manual_seed(14),
    ) * 8.0 - 3.0
    coordinate_system = CoordinateSystem.voxel(
        spatial_shape=values.shape[2:],
        voxel_size=[1.0, 1.0, 1.0],
    )
    mapping = samplable_volume(values, coordinate_system=coordinate_system)
    metric = SSDMetric(_ssd_cfg())

    expected_normalized = _normalize(mapping)
    actual_normalized = metric.preprocess(
        mapping,
        role="fixed",
        mapping_filter=identity_mapping_filter,
    )
    torch.testing.assert_close(
        actual_normalized.sample().generate_values(),
        expected_normalized.sample().generate_values(),
    )

    actual = metric.preprocess(
        mapping,
        role="fixed",
        mapping_filter=identity_mapping_filter,
        output_coordinate_system=inner_grid_coordinate_system(mapping),
    )
    expected = resample_mapping(
        expected_normalized,
        inner_grid_coordinate_system(mapping),
    )
    actual_values = actual.sample().generate_values()
    expected_values = expected.sample().generate_values()
    assert actual_values.shape[1] == values.shape[1]
    torch.testing.assert_close(actual_values, expected_values)


def test_locor_solver_filter_preprocessing_matches_upstream():
    values = torch.rand(
        (1, 1, 10, 10, 10),
        generator=torch.Generator().manual_seed(25),
    )
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[:, :, 1:-1, 1:-1, 1:-1] = True
    mapping = _mapping(values, mask)
    metric = LocorMetric(_locor_cfg())
    sampling_spacing = torch.tensor([2.0, 2.0, 2.0])
    smoothing_truncate = 4.0
    normalized = _normalize(mapping)
    actual = metric.preprocess(
        mapping,
        role="fixed",
        mapping_filter=partial(
            smooth_mapping,
            sampling_spacing=sampling_spacing,
            truncate_at_n_stds=smoothing_truncate,
        ),
        output_coordinate_system=inner_grid_coordinate_system(mapping),
    )
    expected = _smoothed_mapping(
        normalized,
        sampling_spacing=sampling_spacing,
        truncate_at_n_stds=smoothing_truncate,
    )
    assert normalized.sample().generate_values().shape[1] == 1
    assert actual.sample().generate_values().shape[1] == 2
    torch.testing.assert_close(
        actual.sample().generate_values(),
        expected.sample().generate_values(),
    )


def test_locor_visualization_dumps_window_count(tmp_path):
    values = torch.rand(
        (1, 1, 10, 10, 10),
        generator=torch.Generator().manual_seed(45),
    )
    mapping = _mapping(values)
    metric = LocorMetric(_locor_cfg())
    sampling_spacing = torch.tensor([2.0, 2.0, 2.0])
    prepared = metric.preprocess(
        mapping,
        role="fixed",
        mapping_filter=partial(
            smooth_mapping,
            sampling_spacing=sampling_spacing,
            truncate_at_n_stds=4.0,
        ),
        output_coordinate_system=inner_grid_coordinate_system(mapping),
    )
    metric.initialize_pair(prepared, prepared)
    visualization_dir = tmp_path / "locor_stage"
    visualization_dir.mkdir()

    loss = metric.loss(
        fixed=prepared,
        warped_moving=prepared,
        visualization_dir=visualization_dir,
    )

    diagnostics = json.loads((visualization_dir / "sampling.json").read_text())
    assert torch.isfinite(loss)
    assert diagnostics["window_count"] > 0


def test_mindssc_applies_solver_filter_before_extracting_features():
    values = torch.rand(
        (1, 1, 10, 10, 10),
        generator=torch.Generator().manual_seed(31),
    )
    mapping = _mapping(values, torch.ones_like(values, dtype=torch.bool))
    metric = MINDSSCMetric(_mindssc_cfg())
    sampling_spacing = torch.tensor([2.0, 2.0, 2.0])

    actual = metric.preprocess(
        mapping,
        role="fixed",
        mapping_filter=partial(
            smooth_mapping,
            sampling_spacing=sampling_spacing,
            truncate_at_n_stds=4.0,
        ),
        output_coordinate_system=inner_grid_coordinate_system(mapping),
    )
    smoothed_image = smooth_mapping(
        mapping,
        sampling_spacing=sampling_spacing,
        truncate_at_n_stds=4.0,
    )
    output_coordinate_system = inner_grid_coordinate_system(mapping)
    expected = resample_mapping(
        metric.preprocess(
            smoothed_image,
            role="fixed",
            mapping_filter=identity_mapping_filter,
        ),
        output_coordinate_system,
    )
    unsmoothed = resample_mapping(
        metric.preprocess(
            mapping,
            role="fixed",
            mapping_filter=identity_mapping_filter,
        ),
        output_coordinate_system,
    )

    torch.testing.assert_close(mapping_values(actual), mapping_values(expected))
    assert not torch.allclose(mapping_values(actual), mapping_values(unsmoothed))


def test_registration_metric_symmetry_contract():
    assert SSDMetric.is_symmetric
    assert not LocorMetric.is_symmetric
    assert isabstract(RegistrationMetric)


def test_locor_direction_selection_respects_symmetry_override():
    registration_inputs = ["forward_inputs", "inverse_inputs"]
    initial_deformations = ["forward_deformation", "inverse_deformation"]

    symmetric_items = _active_direction_items(
        metric=SSDMetric(_ssd_cfg()),
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=False,
    )
    forced_bidirectional_items = _active_direction_items(
        metric=SSDMetric(_ssd_cfg()),
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=True,
    )
    asymmetric_items = _active_direction_items(
        metric=RecordingMetric(),
        registration_inputs=registration_inputs,
        initial_deformations=initial_deformations,
        bidirectional_for_symmetric_metrics=False,
    )

    assert [direction_index for direction_index, _ in symmetric_items] == [0]
    assert [direction_index for direction_index, _ in forced_bidirectional_items] == [0, 1]
    assert [direction_index for direction_index, _ in asymmetric_items] == [0, 1]


def test_registration_metric_uses_full_stage_grid_not_locor_similarity_grid():
    metric = RecordingMetric()
    values = torch.ones((1, 1, 5, 6, 7), dtype=torch.float32)
    mapping = _mapping(values, torch.ones_like(values, dtype=torch.bool))

    metric.loss(mapping, mapping)

    assert metric.input_shape == (1, 1, 5, 6, 7)


def test_ssd_multichannel_mode_averages_channels():
    metric = SSDMetric(_ssd_cfg(channel_mode="all"))
    fixed = torch.zeros((1, 2, 2, 2, 2), dtype=torch.float32)
    warped = torch.stack(
        [torch.ones_like(fixed[:, 0]), 3.0 * torch.ones_like(fixed[:, 0])],
        dim=1,
    )
    mask = torch.ones((1, 1, 2, 2, 2), dtype=torch.bool)

    loss = metric.loss(_mapping(fixed, mask), _mapping(warped, mask))

    assert torch.allclose(loss, torch.tensor(5.0))


def test_cost_volume_rounds_only_numerically_integral_displacements():
    displacements = []

    def local_costs(**kwargs):
        displacements.append(kwargs["displacement"])
        return torch.tensor(0.0)

    enumerate_cost_volume(
        local_costs=local_costs,
        direction_index=0,
        fixed=None,
        moving=None,
        displacement_mesh=torch.tensor(
            [
                [1.99999988],
                [-0.99999994],
                [-7.4505806e-8],
            ]
        ),
        sampling_spacing=4,
    )

    assert displacements == [(-8, 4, 0)]

    with pytest.raises(
        AssertionError,
        match="displacement candidates must be numerically integral",
    ):
        enumerate_cost_volume(
            local_costs=local_costs,
            direction_index=0,
            fixed=None,
            moving=None,
            displacement_mesh=torch.tensor([[1.1], [0.0], [0.0]]),
            sampling_spacing=4,
        )
