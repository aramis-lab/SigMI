import json
from functools import partial
from inspect import isabstract
from itertools import product
import logging
from weakref import ref

from composable_mapping import CoordinateSystem, Identity, samplable_volume
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn as nn

from eval.registration.metrics.anatomix import AnatomixMetric
from eval.registration.metrics.cost_volume import enumerate_cost_volume
from eval.registration.metrics.deepmi import DeepMIMetric
from eval.registration.metrics.interface import (
    RegistrationMetric,
)
from eval.registration.mapping_utils import (
    axis_aligned_nifti_affine,
    identity_mapping_filter,
    inner_grid_coordinate_system,
    mapping_from_values,
    mapping_values,
    mapping_values_and_mask,
    moving_voxel_displacement,
    resample_mapping,
    sample_image_pair_and_valid_mask,
    shift_with_zeros,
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


def _deepmi_sliding_window_cfg(
    channel_mode="first",
    embedding_score="cosine",
    stride=(1, 1, 1),
    sampling_mode="full",
    effective_stride=(1, 1, 1),
    loss_mode="sliding_window",
    random_patch_count_coefficient=8.0,
    minimum_mask_fraction=0.0,
    zero_outside_mask=True,
):
    return OmegaConf.create(
        {
            "name": "deepmi",
            "requires_checkpoint": True,
            "channel_mode": channel_mode,
            "patch_size": [2, 2, 2],
            "patch_batch_size": 4,
            "minimum_mask_fraction": minimum_mask_fraction,
            "zero_outside_mask": zero_outside_mask,
            "loss_mode": loss_mode,
            "embedding_score": embedding_score,
            "visualization": {
                "n_patch_pairs": 3,
                "random_seed": 0,
            },
            "sliding_window": {
                "stride": list(stride),
                "sampling_mode": sampling_mode,
                "cyclic_offset": {
                    "effective_stride": list(effective_stride),
                },
                "include_edge_patches": True,
            },
            "random_patches": {
                "patch_count_coefficient": random_patch_count_coefficient,
            },
        }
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


class CountingEmbeddingModel(nn.Module):
    architecture = "siglip"

    def __init__(self):
        super().__init__()
        self.encode_batch_sizes = []

    def encode(self, imgs):
        self.encode_batch_sizes.append(int(imgs.shape[0]))
        flat = imgs.flatten(1)
        mean = flat.mean(dim=1)
        energy = flat.square().mean(dim=1)
        return torch.stack([mean, energy], dim=1)

    def encode_multiple(self, multiple_imgs):
        all_imgs = torch.cat(multiple_imgs, dim=0)
        all_emb = self.encode(all_imgs)
        batch_size = multiple_imgs[0].shape[0]
        return all_emb.split(batch_size, dim=0)


class GradModeRecordingEmbeddingModel(CountingEmbeddingModel):
    def __init__(self):
        super().__init__()
        self.encode_grad_modes = []
        self.fixed_batch_ref = None
        self.fixed_batch_alive_during_moving_encode = []

    def encode(self, imgs):
        grad_enabled = torch.is_grad_enabled()
        self.encode_grad_modes.append(grad_enabled)
        if grad_enabled:
            self.fixed_batch_alive_during_moving_encode.append(
                self.fixed_batch_ref() is not None
            )
        else:
            self.fixed_batch_ref = ref(imgs)
        return super().encode(imgs)


class PairedChannelModel(nn.Module):
    architecture = "paired_channel"

    def discriminate(self, fixed, moving):
        difference = (fixed - moving).abs().flatten(1).mean(dim=1, keepdim=True)
        return torch.exp(-difference)


class MLPHeadModel(CountingEmbeddingModel):
    architecture = "mlp_head"


class CalibratedSiglipModel(CountingEmbeddingModel):
    def __init__(self):
        super().__init__()
        self.discriminate_calls = 0

    def discriminate(self, fixed_emb, moving_emb):
        self.discriminate_calls += 1
        fixed_emb = torch.nn.functional.normalize(fixed_emb, dim=1)
        moving_emb = torch.nn.functional.normalize(moving_emb, dim=1)
        cosine = (fixed_emb * moving_emb).sum(dim=1, keepdim=True)
        return torch.sigmoid(4.0 * cosine - 1.25)


class ConvolutionalEmbeddingModel(nn.Module):
    architecture = "siglip"

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 3, kernel_size=3, padding=1)
        with torch.no_grad():
            self.conv.weight.copy_(
                torch.linspace(-0.2, 0.2, self.conv.weight.numel()).reshape_as(
                    self.conv.weight
                )
            )
            self.conv.bias.copy_(torch.tensor([-0.1, 0.0, 0.1]))

    def encode(self, imgs):
        return torch.tanh(self.conv(imgs)).mean(dim=(2, 3, 4))


class EnumeratingDeepMIMetric(DeepMIMetric):
    """retain the pre-vectorization cost volume as a test oracle."""

    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        return enumerate_cost_volume(
            local_costs=self.local_costs,
            direction_index=direction_index,
            fixed=fixed,
            moving=moving,
            displacement_mesh=displacement_mesh,
            sampling_spacing=sampling_spacing,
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


def test_solver_smoothing_uses_mapping_mask_not_deepmi_value_policy():
    values = torch.ones((1, 1, 6, 6, 6), dtype=torch.float32)
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[:, :, ::2] = True
    values[~mask] = 9.0
    mapping = _mapping(values, mask)
    sampling_spacing = torch.ones(3)

    prepared_values = {}
    prepared_masks = {}
    for zero_outside_mask in (True, False):
        metric = DeepMIMetric(
            _deepmi_sliding_window_cfg(
                zero_outside_mask=zero_outside_mask,
            ),
            CountingEmbeddingModel(),
        )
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
        prepared_values[zero_outside_mask], prepared_masks[zero_outside_mask] = (
            mapping_values_and_mask(prepared)
        )

    torch.testing.assert_close(prepared_masks[True], prepared_masks[False])
    torch.testing.assert_close(prepared_values[True], prepared_values[False])
    assert prepared_values[False][~prepared_masks[False]].eq(0.0).all()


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
    deepmi = DeepMIMetric(_deepmi_sliding_window_cfg(), CountingEmbeddingModel())
    paired_deepmi = DeepMIMetric(_deepmi_sliding_window_cfg(), PairedChannelModel())
    mlp_deepmi = DeepMIMetric(_deepmi_sliding_window_cfg(), MLPHeadModel())

    assert deepmi.is_symmetric
    assert not paired_deepmi.is_symmetric
    assert not mlp_deepmi.is_symmetric
    assert SSDMetric.is_symmetric
    assert not LocorMetric.is_symmetric
    assert isabstract(RegistrationMetric)


def test_deepmi_accepts_solver_identity_or_smoothing_filter_on_same_grid():
    values = torch.rand(
        (1, 1, 8, 8, 8),
        generator=torch.Generator().manual_seed(27),
    )
    mapping = _mapping(values, torch.ones_like(values, dtype=torch.bool))
    sampling_spacing = torch.tensor([2.0, 2.0, 2.0])
    prepared = {}
    for smoothing_enabled in (True, False):
        metric = DeepMIMetric(
            _deepmi_sliding_window_cfg(),
            CountingEmbeddingModel(),
        )
        mapping_filter = identity_mapping_filter
        if smoothing_enabled:
            mapping_filter = partial(
                smooth_mapping,
                sampling_spacing=sampling_spacing,
                truncate_at_n_stds=4.0,
            )
        prepared[smoothing_enabled] = metric.preprocess(
            mapping,
            role="fixed",
            mapping_filter=mapping_filter,
            output_coordinate_system=inner_grid_coordinate_system(mapping),
        )

    smoothed_values, smoothed_mask = mapping_values_and_mask(prepared[True])
    unsmoothed_values, unsmoothed_mask = mapping_values_and_mask(prepared[False])
    expected_unsmoothed = _normalize(mapping).sample().generate_values()[
        :, :, 1:-1, 1:-1, 1:-1
    ]
    assert (
        prepared[True].coordinate_system.spatial_shape
        == prepared[False].coordinate_system.spatial_shape
    )
    torch.testing.assert_close(
        prepared[True].coordinate_system.grid_spacing_cpu(),
        prepared[False].coordinate_system.grid_spacing_cpu(),
    )
    torch.testing.assert_close(smoothed_mask, unsmoothed_mask)
    torch.testing.assert_close(unsmoothed_values, expected_unsmoothed)
    assert not torch.allclose(smoothed_values, unsmoothed_values)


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


def test_deepmi_sliding_window_encodes_overlapping_pairs_and_keeps_moving_grad():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)

    metric.initialize_fixed_cache(fixed_mapping)
    loss = metric.loss_and_backward(
        fixed=fixed_mapping,
        warped_moving=moving_mapping,
    )

    assert len(metric._patch_grid_slices((3, 3, 3), (2, 2, 2))) == 8
    assert model.encode_batch_sizes == [4, 4, 4, 4]
    assert moving.grad is not None
    assert torch.isfinite(moving.grad).all()


@pytest.mark.parametrize("zero_outside_mask", [True, False])
def test_deepmi_sliding_window_filters_patches_outside_the_common_valid_mask(
    zero_outside_mask,
):
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            stride=(2, 2, 2),
            minimum_mask_fraction=0.5,
            zero_outside_mask=zero_outside_mask,
        ),
        model=CountingEmbeddingModel(),
    )
    fixed = torch.rand(
        (1, 1, 4, 4, 4),
        generator=torch.Generator().manual_seed(35),
    )
    fixed_mask = torch.ones((1, 1, 4, 4, 4), dtype=torch.bool)
    moving_mask = torch.zeros((1, 1, 4, 4, 4), dtype=torch.bool)
    moving_mask[:, :, :2] = True
    fixed_mapping = _mapping(fixed, fixed_mask)
    moving_mapping = _mapping(fixed, moving_mask)

    metric.initialize_fixed_cache(fixed_mapping)
    loss = metric.loss(
        fixed=fixed_mapping,
        warped_moving=moving_mapping,
    )

    assert torch.isfinite(loss)


def test_deepmi_can_retain_values_outside_mask_for_kept_patches():
    class RecordingEmbeddingModel(CountingEmbeddingModel):
        def __init__(self):
            super().__init__()
            self.encoded_batches = []

        def encode(self, imgs):
            self.encoded_batches.append(imgs.detach().clone())
            return super().encode(imgs)

    image = torch.ones((1, 1, 4, 4, 4), dtype=torch.float32)
    mask = torch.zeros_like(image, dtype=torch.bool)
    mask[:, :, ::2] = True
    image[~mask] = 9.0

    encoded_values = {}
    local_cost_values = {}
    for zero_outside_mask in (True, False):
        model = RecordingEmbeddingModel()
        metric = DeepMIMetric(
            _deepmi_sliding_window_cfg(
                stride=(2, 2, 2),
                minimum_mask_fraction=0.5,
                zero_outside_mask=zero_outside_mask,
            ),
            model=model,
        )
        mapping = _mapping(image, mask)

        metric.initialize_pair(mapping, mapping)
        local_cost_values[zero_outside_mask] = metric.local_cost_images[0][0]
        metric.initialize_fixed_cache(mapping)
        loss = metric.loss(mapping, mapping)

        assert torch.isfinite(loss)
        encoded_values[zero_outside_mask] = torch.cat(
            model.encoded_batches,
            dim=0,
        )

    assert not encoded_values[True].eq(9.0).any()
    assert encoded_values[False].eq(9.0).any()
    assert not local_cost_values[True].eq(9.0).any()
    assert local_cost_values[False].eq(9.0).any()


def test_deepmi_minimum_mask_fraction_keeps_most_valid_patch_if_all_fail(caplog):
    caplog.set_level(logging.WARNING, logger="eval.registration.metrics.deepmi")
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            stride=(2, 2, 2),
            minimum_mask_fraction=0.5,
        ),
        model=CountingEmbeddingModel(),
    )
    image = torch.rand(
        (1, 1, 4, 4, 4),
        generator=torch.Generator().manual_seed(37),
    )
    full_mask = torch.ones_like(image, dtype=torch.bool)
    sparse_mask = torch.zeros_like(image, dtype=torch.bool)
    sparse_mask[:, :, 3, 3, 3] = True
    patch_slices = metric._patch_grid_slices((4, 4, 4), (2, 2, 2))

    kept_slices = metric._filter_patch_slices(
        patch_slices=patch_slices,
        valid_mask=sparse_mask,
        patch_size=(2, 2, 2),
    )

    metric.initialize_fixed_cache(_mapping(image, full_mask))
    loss = metric.loss(
        fixed=_mapping(image, full_mask),
        warped_moving=_mapping(image, sparse_mask),
    )

    assert kept_slices == [(slice(2, 4), slice(2, 4), slice(2, 4))]
    assert torch.isfinite(loss)
    assert "rejected all 8 patches" in caplog.text
    assert "keeping the maximum-validity patch" in caplog.text
    assert "valid_fraction=0.125" in caplog.text


def test_deepmi_rechecks_common_valid_mask_on_every_loss_call():
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            stride=(2, 2, 2),
            minimum_mask_fraction=0.5,
        ),
        model=CountingEmbeddingModel(),
    )
    fixed = torch.rand(
        (1, 1, 4, 4, 4),
        generator=torch.Generator().manual_seed(36),
    )
    full_mask = torch.ones_like(fixed, dtype=torch.bool)
    half_mask = full_mask.clone()
    half_mask[:, :, 2:] = False
    fixed_mapping = _mapping(fixed, full_mask)

    metric.initialize_fixed_cache(fixed_mapping)
    full_loss = metric.loss(
        fixed=fixed_mapping,
        warped_moving=_mapping(fixed, full_mask),
    )
    half_loss = metric.loss(
        fixed=fixed_mapping,
        warped_moving=_mapping(fixed, half_mask),
    )

    assert torch.isfinite(full_loss)
    assert torch.isfinite(half_loss)


def test_deepmi_visualization_dumps_overlap_crop_and_actual_patch_pairs(tmp_path):
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(stride=(2, 2, 2)),
        model=CountingEmbeddingModel(),
    )
    fixed = torch.arange(64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    moving = torch.flip(fixed, dims=(4,))
    fixed_mask = torch.zeros_like(fixed, dtype=torch.bool)
    fixed_mask[:, :, 1:, :, :] = True
    moving_mask = torch.zeros_like(moving, dtype=torch.bool)
    moving_mask[:, :, :, :, :3] = True
    fixed_mapping = _mapping(fixed, fixed_mask)
    moving_mapping = _mapping(moving, moving_mask)
    visualization_dir = tmp_path / "deepmi_stage"
    visualization_dir.mkdir()

    metric.initialize_fixed_cache(fixed_mapping)
    metric.loss(
        fixed=fixed_mapping,
        warped_moving=moving_mapping,
        visualization_dir=visualization_dir,
    )

    assert (visualization_dir / "overlap_crop.png").is_file()
    assert (visualization_dir / "overlap_crop.npz").is_file()
    assert (visualization_dir / "patch_pairs.png").is_file()
    assert (visualization_dir / "patch_pairs.npz").is_file()
    assert json.loads((visualization_dir / "sampling.json").read_text()) == {
        "patch_count": 8.0
    }
    overlap = dict(np.load(visualization_dir / "overlap_crop.npz"))
    patches = dict(np.load(visualization_dir / "patch_pairs.npz"))
    assert overlap["fixed"].shape == (3, 4, 3)
    assert patches["fixed"].shape == (3, 1, 2, 2, 2)
    assert patches["warped_moving"].shape == (3, 1, 2, 2, 2)
    assert patches["valid_mask"].shape == (3, 1, 2, 2, 2)


def test_deepmi_local_costs_prefer_the_known_patch_displacement():
    fixed = torch.rand(
        (1, 1, 8, 8, 8),
        generator=torch.Generator().manual_seed(31),
    )
    moving = shift_with_zeros(fixed, (0, 0, 2))
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(),
        model=CountingEmbeddingModel(),
    )
    metric.initialize_pair(fixed_mapping, moving_mapping)

    identity_costs = metric.local_costs(
        direction_index=0,
        fixed=fixed_mapping,
        moving=moving_mapping,
        displacement=(0, 0, 0),
        sampling_spacing=2,
    )
    aligned_costs = metric.local_costs(
        direction_index=0,
        fixed=fixed_mapping,
        moving=moving_mapping,
        displacement=(0, 0, -2),
        sampling_spacing=2,
    )

    assert aligned_costs.shape == (4, 4, 4)
    assert aligned_costs[:, :, :-1].mean() < identity_costs[:, :, :-1].mean()


def test_deepmi_cost_volume_matches_upstream_candidate_axis_order():
    fixed = torch.rand(
        (1, 1, 8, 8, 8),
        generator=torch.Generator().manual_seed(34),
    )
    moving = shift_with_zeros(fixed, (0, 0, 2))
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(),
        model=CountingEmbeddingModel(),
    )
    metric.initialize_pair(fixed_mapping, moving_mapping)
    displacement_mesh = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
        ]
    )

    costs = metric.cost_volume(
        direction_index=0,
        fixed=fixed_mapping,
        moving=moving_mapping,
        displacement_mesh=displacement_mesh,
        sampling_spacing=2,
    )

    assert costs.shape == (2, 4, 4, 4)
    assert costs[1, :, :, :-1].mean() < costs[0, :, :, :-1].mean()


@pytest.mark.parametrize("direction_index", [0, 1])
@pytest.mark.parametrize("embedding_score", ["cosine", "p_joint"])
@pytest.mark.parametrize(
    ("spatial_shape", "patch_size", "sampling_spacing", "half_width"),
    [
        ((8, 10, 12), (2, 2, 2), 2, 1),
        ((9, 12, 15), (4, 3, 5), 3, 2),
        ((12, 8, 16), (5, 4, 3), 4, 1),
    ],
)
def test_deepmi_vectorized_cost_volume_exactly_matches_enumeration(
    direction_index,
    embedding_score,
    spatial_shape,
    patch_size,
    sampling_spacing,
    half_width,
):
    generator = torch.Generator().manual_seed(71)
    fixed_values = torch.rand((1, 1, *spatial_shape), generator=generator)
    moving_values = torch.rand((1, 1, *spatial_shape), generator=generator)
    fixed_mask = torch.ones_like(fixed_values, dtype=torch.bool)
    moving_mask = torch.ones_like(moving_values, dtype=torch.bool)
    fixed_mask[:, :, 0] = False
    moving_mask[:, :, :, -1] = False
    fixed = _mapping(fixed_values, fixed_mask)
    moving = _mapping(moving_values, moving_mask)
    cfg = _deepmi_sliding_window_cfg(embedding_score=embedding_score)
    cfg.patch_size = list(patch_size)
    cfg.patch_batch_size = 5
    model_type = (
        CountingEmbeddingModel
        if embedding_score == "cosine"
        else CalibratedSiglipModel
    )
    vectorized = DeepMIMetric(cfg, model=model_type())
    enumerated = EnumeratingDeepMIMetric(cfg, model=model_type())
    vectorized.initialize_pair(fixed, moving)
    enumerated.initialize_pair(fixed, moving)
    candidates = torch.tensor(
        list(product(range(-half_width, half_width + 1), repeat=3)),
        dtype=torch.float32,
    ).transpose(0, 1)

    vectorized_costs = vectorized.cost_volume(
        direction_index=direction_index,
        fixed=fixed,
        moving=moving,
        displacement_mesh=candidates,
        sampling_spacing=sampling_spacing,
    )
    enumerated_costs = enumerated.cost_volume(
        direction_index=direction_index,
        fixed=fixed,
        moving=moving,
        displacement_mesh=candidates,
        sampling_spacing=sampling_spacing,
    )

    torch.testing.assert_close(
        vectorized_costs,
        enumerated_costs,
        rtol=0.0,
        atol=0.0,
    )
    assert torch.equal(vectorized_costs.argmin(0), enumerated_costs.argmin(0))


def test_deepmi_vectorized_cost_volume_preserves_sparse_candidate_order():
    fixed_values = torch.rand(
        (1, 1, 8, 8, 8),
        generator=torch.Generator().manual_seed(72),
    )
    moving_values = torch.flip(fixed_values, dims=(2, 4))
    fixed = _mapping(fixed_values)
    moving = _mapping(moving_values)
    cfg = _deepmi_sliding_window_cfg()
    cfg.patch_size = [4, 4, 4]
    cfg.patch_batch_size = 7
    vectorized = DeepMIMetric(cfg, model=CountingEmbeddingModel())
    enumerated = EnumeratingDeepMIMetric(cfg, model=CountingEmbeddingModel())
    vectorized.initialize_pair(fixed, moving)
    enumerated.initialize_pair(fixed, moving)
    candidates = torch.tensor(
        [
            [-1.0000001, 2.0, 0.0, -2.0],
            [2.0, -1.0, 0.0, 1.0],
            [0.0, 1.0, -2.0, 2.0],
        ]
    )

    actual = vectorized.cost_volume(
        direction_index=0,
        fixed=fixed,
        moving=moving,
        displacement_mesh=candidates,
        sampling_spacing=2,
    )
    expected = enumerated.cost_volume(
        direction_index=0,
        fixed=fixed,
        moving=moving,
        displacement_mesh=candidates,
        sampling_spacing=2,
    )

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("direction_index", [0, 1])
def test_deepmi_vectorized_cost_volume_matches_nonlinear_encoder(
    direction_index,
):
    generator = torch.Generator().manual_seed(76)
    fixed_values = torch.rand((1, 1, 12, 9, 15), generator=generator)
    moving_values = torch.rand((1, 1, 12, 9, 15), generator=generator)
    fixed = _mapping(fixed_values)
    moving = _mapping(moving_values)
    cfg = _deepmi_sliding_window_cfg()
    cfg.patch_size = [6, 5, 7]
    cfg.patch_batch_size = 7
    vectorized = DeepMIMetric(cfg, model=ConvolutionalEmbeddingModel())
    enumerated = EnumeratingDeepMIMetric(
        cfg,
        model=ConvolutionalEmbeddingModel(),
    )
    vectorized.initialize_pair(fixed, moving)
    enumerated.initialize_pair(fixed, moving)
    candidates = torch.tensor(
        list(product(range(-1, 2), repeat=3)),
        dtype=torch.float32,
    ).transpose(0, 1)

    actual = vectorized.cost_volume(
        direction_index=direction_index,
        fixed=fixed,
        moving=moving,
        displacement_mesh=candidates,
        sampling_spacing=3,
    )
    expected = enumerated.cost_volume(
        direction_index=direction_index,
        fixed=fixed,
        moving=moving,
        displacement_mesh=candidates,
        sampling_spacing=3,
    )

    torch.testing.assert_close(actual, expected, rtol=1.0e-6, atol=1.0e-7)
    assert torch.equal(actual.argmin(0), expected.argmin(0))


def test_deepmi_vectorized_cost_volume_encodes_each_lattice_center_once():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    values = torch.rand(
        (1, 1, 4, 4, 4),
        generator=torch.Generator().manual_seed(73),
    )
    mapping = _mapping(values)
    metric.initialize_pair(mapping, mapping)
    candidates = torch.tensor(
        list(product(range(-1, 2), repeat=3)),
        dtype=torch.float32,
    ).transpose(0, 1)

    metric.cost_volume(
        direction_index=0,
        fixed=mapping,
        moving=mapping,
        displacement_mesh=candidates,
        sampling_spacing=2,
    )

    assert sum(model.encode_batch_sizes) == 2**3 + 4**3
    assert model.encode_batch_sizes == [4] * 18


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


def test_deepmi_local_costs_cache_fixed_embeddings_and_batch_candidates():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    fixed = torch.rand(
        (1, 1, 4, 4, 4),
        generator=torch.Generator().manual_seed(32),
    )
    fixed_mapping = _mapping(fixed)
    metric.initialize_pair(fixed_mapping, fixed_mapping)

    first = metric.local_costs(
        direction_index=0,
        fixed=fixed_mapping,
        moving=fixed_mapping,
        displacement=(0, 0, 0),
        sampling_spacing=2,
    )
    second = metric.local_costs(
        direction_index=0,
        fixed=fixed_mapping,
        moving=fixed_mapping,
        displacement=(0, 0, 2),
        sampling_spacing=2,
    )
    repeated_first = metric.local_costs(
        direction_index=0,
        fixed=fixed_mapping,
        moving=fixed_mapping,
        displacement=(0, 0, 0),
        sampling_spacing=2,
    )

    assert first.shape == second.shape == (2, 2, 2)
    torch.testing.assert_close(repeated_first, first)
    assert model.encode_batch_sizes == [4, 4, 4, 4, 4]


def test_paired_channel_deepmi_returns_one_local_cost_per_control_point():
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(),
        model=PairedChannelModel(),
    )
    fixed = torch.rand(
        (1, 1, 4, 4, 4),
        generator=torch.Generator().manual_seed(33),
    )
    fixed_mapping = _mapping(fixed)
    metric.initialize_pair(fixed_mapping, fixed_mapping)

    costs = metric.local_costs(
        direction_index=0,
        fixed=fixed_mapping,
        moving=fixed_mapping,
        displacement=(0, 0, 0),
        sampling_spacing=2,
    )

    torch.testing.assert_close(costs, -torch.ones_like(costs))


def test_deepmi_sliding_window_reuses_fixed_embeddings_for_repeated_loss_calls():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,))
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)

    metric.initialize_fixed_cache(fixed_mapping)
    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)
    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)

    assert model.encode_batch_sizes == [4, 4, 4, 4, 4, 4]


def test_deepmi_loss_does_not_expose_patch_count():
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(),
        model=CountingEmbeddingModel(),
    )
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(
        1, 1, 3, 3, 3
    )
    moving = torch.flip(fixed, dims=(2,))
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    metric.initialize_fixed_cache(fixed_mapping)

    first_loss = metric.loss(
        fixed=fixed_mapping,
        warped_moving=moving_mapping,
    )
    second_loss = metric.loss(
        fixed=fixed_mapping,
        warped_moving=moving_mapping,
    )

    assert first_loss.ndim == 0
    assert second_loss.ndim == 0


def test_deepmi_cyclic_offsets_partition_dense_effective_stride_grid():
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            stride=(2, 2, 2),
            sampling_mode="cyclic_offset",
            effective_stride=(1, 1, 1),
        ),
        model=CountingEmbeddingModel(),
    )

    phases = metric._patch_grid_phases(
        spatial_shape=(6, 6, 6),
        patch_size=(2, 2, 2),
    )
    dense_slices = metric._patch_grid_slices_at_stride(
        spatial_shape=(6, 6, 6),
        patch_size=(2, 2, 2),
        stride=(1, 1, 1),
    )

    assert len(phases) == 8
    phase_starts = sorted(
        tuple(axis_slice.start for axis_slice in patch_slices)
        for phase in phases
        for patch_slices in phase
    )
    dense_starts = sorted(
        tuple(axis_slice.start for axis_slice in patch_slices)
        for patch_slices in dense_slices
    )
    assert phase_starts == dense_starts


def test_deepmi_cyclic_offset_cycle_averages_to_dense_objective():
    fixed = torch.linspace(0.0, 1.0, 216, dtype=torch.float32).reshape(
        1, 1, 6, 6, 6
    )
    moving = torch.flip(fixed, dims=(2,))
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    full_metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(stride=(1, 1, 1)),
        model=CountingEmbeddingModel(),
    )
    cyclic_model = CountingEmbeddingModel()
    cyclic_metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            stride=(2, 2, 2),
            sampling_mode="cyclic_offset",
            effective_stride=(1, 1, 1),
        ),
        model=cyclic_model,
    )
    full_metric.initialize_fixed_cache(fixed_mapping)
    cyclic_metric.initialize_fixed_cache(fixed_mapping)

    full_loss = full_metric.loss(
        fixed=fixed_mapping,
        warped_moving=moving_mapping,
    )
    encode_calls_after_fixed_cache = len(cyclic_model.encode_batch_sizes)
    cyclic_losses = [
        cyclic_metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)
        for _ in range(8)
    ]

    torch.testing.assert_close(torch.stack(cyclic_losses).mean(), full_loss)
    phase_batch_counts = [
        len(phase["patch_batches"])
        for phase in cyclic_metric.fixed_cache[0]["patch_phases"]
    ]
    assert (
        len(cyclic_model.encode_batch_sizes) - encode_calls_after_fixed_cache
        == sum(phase_batch_counts)
    )
    assert max(phase_batch_counts) < len(
        full_metric.fixed_cache[0]["patch_phases"][0]["patch_batches"]
    )


def test_deepmi_jitter_shifts_each_patch_axis_within_half_stride():
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            stride=(2, 2, 2),
            sampling_mode="jitter",
        ),
        model=CountingEmbeddingModel(),
    )
    base_patch_slices = metric._patch_grid_slices(
        spatial_shape=(6, 6, 6),
        patch_size=(2, 2, 2),
    )

    jittered_patch_slices = metric._jitter_patch_grid_slices(
        base_patch_slices=base_patch_slices,
        random_seed=0,
    )
    offsets = [
        tuple(
            jittered_axis.start - base_axis.start
            for jittered_axis, base_axis in zip(jittered_patch, base_patch)
        )
        for jittered_patch, base_patch in zip(
            jittered_patch_slices,
            base_patch_slices,
        )
    ]

    assert all(
        -1 <= offset <= 1
        for patch_offsets in offsets
        for offset in patch_offsets
    )
    assert len(set(offsets)) > 1


def test_deepmi_jitter_zero_pads_border_patch():
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            stride=(2, 2, 2),
            sampling_mode="jitter",
        ),
        model=CountingEmbeddingModel(),
    )
    image = torch.ones((1, 1, 6, 6, 6))
    base_patch_slices = [(slice(0, 2), slice(0, 2), slice(0, 2))]
    jittered_patch = metric._jitter_patch_grid_slices(
        base_patch_slices=base_patch_slices,
        random_seed=0,
    )[0]

    patch = metric._crop_pad_patch(
        image=image,
        patch_slices=jittered_patch,
        patch_size=(2, 2, 2),
    )

    assert any(axis_slice.start < 0 for axis_slice in jittered_patch)
    assert patch.shape == (1, 1, 2, 2, 2)
    assert 0 < patch.sum() < patch.numel()


def test_deepmi_sliding_window_zero_pads_image_smaller_than_patch():
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(stride=(2, 2, 2)),
        model=CountingEmbeddingModel(),
    )
    image = torch.ones((1, 1, 3, 3, 1))
    patch_size = (2, 2, 2)
    patch_slices = metric._patch_grid_slices(
        spatial_shape=image.shape[2:],
        patch_size=patch_size,
    )

    patches = metric._patch_grid_from_slices(
        image=image,
        patch_slices=patch_slices,
        patch_size=patch_size,
    )

    assert patches.shape == (4, 1, 2, 2, 2)
    assert torch.all(patches[:, :, :, :, 1] == 0)


def test_deepmi_jitter_resamples_and_lazily_caches_fixed_embeddings(
    monkeypatch,
):
    fixed = torch.linspace(0.0, 1.0, 216, dtype=torch.float32).reshape(
        1, 1, 6, 6, 6
    )
    moving = torch.flip(fixed, dims=(2,))
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            stride=(2, 2, 2),
            sampling_mode="jitter",
        ),
        model=model,
    )
    sampled_starts = []
    jitter_patch_grid_slices = metric._jitter_patch_grid_slices

    def record_jitter_patch_grid_slices(base_patch_slices, random_seed=None):
        patch_slices = jitter_patch_grid_slices(
            base_patch_slices=base_patch_slices,
            random_seed=random_seed,
        )
        sampled_starts.append(
            [
                tuple(axis_slice.start for axis_slice in patch)
                for patch in patch_slices
            ]
        )
        return patch_slices

    monkeypatch.setattr(
        metric,
        "_jitter_patch_grid_slices",
        record_jitter_patch_grid_slices,
    )

    metric.initialize_fixed_cache(fixed_mapping)
    assert model.encode_batch_sizes == []
    assert metric.fixed_cache[0]["fixed_embeddings_by_center"] == {}
    assert "patch_phases" not in metric.fixed_cache[0]

    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)
    assert metric.fixed_cache[0]["fixed_embeddings_by_center"]
    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)

    assert len(sampled_starts) == 2
    assert sampled_starts[0] != sampled_starts[1]


def test_deepmi_jitter_reuses_cached_fixed_embeddings(monkeypatch):
    fixed = torch.linspace(0.0, 1.0, 216, dtype=torch.float32).reshape(
        1, 1, 6, 6, 6
    )
    moving = torch.flip(fixed, dims=(2,))
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            stride=(2, 2, 2),
            sampling_mode="jitter",
        ),
        model=model,
    )
    base_patch_slices = metric._patch_grid_slices(
        spatial_shape=(6, 6, 6),
        patch_size=(2, 2, 2),
    )
    monkeypatch.setattr(
        metric,
        "_jitter_patch_grid_slices",
        lambda base_patch_slices, random_seed=None: base_patch_slices,
    )

    metric.initialize_fixed_cache(fixed_mapping)
    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)
    n_encode_calls_after_first_loss = len(model.encode_batch_sizes)
    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)

    assert len(metric.fixed_cache[0]["fixed_embeddings_by_center"]) == len(
        base_patch_slices
    )
    assert n_encode_calls_after_first_loss == 14
    assert len(model.encode_batch_sizes) == 21


def test_deepmi_random_patches_sample_voxel_centers_without_replacement():
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            loss_mode="random_patches",
            random_patch_count_coefficient=8.0,
        ),
        model=CountingEmbeddingModel(),
    )

    patch_slices = metric._random_patch_grid_slices(
        spatial_shape=(6, 6, 6),
        patch_size=(2, 2, 2),
    )
    centers = {
        tuple(axis_slice.start + 1 for axis_slice in patch)
        for patch in patch_slices
    }

    assert len(patch_slices) == 216
    assert len(centers) == 216
    assert centers == set(product(range(6), repeat=3))


def test_deepmi_random_edge_centered_patch_is_zero_padded():
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(loss_mode="random_patches"),
        model=CountingEmbeddingModel(),
    )
    image = torch.ones((1, 1, 3, 3, 3))

    patch = metric._crop_pad_patch(
        image=image,
        patch_slices=(slice(-1, 1), slice(-1, 1), slice(-1, 1)),
        patch_size=(2, 2, 2),
    )

    assert patch.shape == (1, 1, 2, 2, 2)
    assert patch.sum() == 1


def test_deepmi_random_sampling_resamples_without_caching_iteration_phases(
    monkeypatch,
):
    fixed = torch.linspace(0.0, 1.0, 216, dtype=torch.float32).reshape(
        1, 1, 6, 6, 6
    )
    moving = torch.flip(fixed, dims=(2,))
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            loss_mode="random_patches",
            random_patch_count_coefficient=1.0,
        ),
        model=CountingEmbeddingModel(),
    )
    sampled_starts = []
    random_patch_grid_slices = metric._random_patch_grid_slices

    def record_random_patch_grid_slices(
        spatial_shape,
        patch_size,
        random_seed=None,
    ):
        patch_slices = random_patch_grid_slices(
            spatial_shape=spatial_shape,
            patch_size=patch_size,
            random_seed=random_seed,
        )
        sampled_starts.append(
            [
                tuple(axis_slice.start for axis_slice in patch)
                for patch in patch_slices
            ]
        )
        return patch_slices

    monkeypatch.setattr(
        metric,
        "_random_patch_grid_slices",
        record_random_patch_grid_slices,
    )

    metric.initialize_fixed_cache(fixed_mapping)
    assert "patch_phases" not in metric.fixed_cache[0]
    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)
    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)

    assert len(sampled_starts) == 2
    assert sampled_starts[0] != sampled_starts[1]


def test_deepmi_random_sampling_caches_fixed_embeddings_by_voxel_center(
    monkeypatch,
):
    fixed = torch.linspace(0.0, 1.0, 216, dtype=torch.float32).reshape(
        1, 1, 6, 6, 6
    )
    moving = torch.flip(fixed, dims=(2,))
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            loss_mode="random_patches",
            random_patch_count_coefficient=1.0,
        ),
        model=model,
    )
    patch_slices = metric._random_patch_grid_slices(
        spatial_shape=(6, 6, 6),
        patch_size=(2, 2, 2),
        random_seed=0,
    )
    monkeypatch.setattr(
        metric,
        "_random_patch_grid_slices",
        lambda spatial_shape, patch_size, random_seed=None: patch_slices,
    )

    metric.initialize_fixed_cache(fixed_mapping)
    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)
    n_encode_calls_after_first_loss = len(model.encode_batch_sizes)
    metric.loss(fixed=fixed_mapping, warped_moving=moving_mapping)

    assert len(metric.fixed_cache[0]["fixed_embeddings_by_center"]) == 27
    assert n_encode_calls_after_first_loss == 14
    assert len(model.encode_batch_sizes) == 21


def test_deepmi_random_sampling_encodes_fixed_before_differentiable_moving_batch():
    fixed = torch.linspace(0.0, 1.0, 216, dtype=torch.float32).reshape(
        1, 1, 6, 6, 6
    )
    moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    model = GradModeRecordingEmbeddingModel()
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(
            loss_mode="random_patches",
            random_patch_count_coefficient=1.0,
        ),
        model=model,
    )

    metric.initialize_fixed_cache(fixed_mapping)
    loss = metric.loss(
        fixed=fixed_mapping,
        warped_moving=moving_mapping,
    )
    loss.backward()

    assert model.encode_grad_modes == [False, True] * 7
    assert model.fixed_batch_alive_during_moving_encode == [False] * 7
    assert moving.grad is not None
    assert torch.isfinite(moving.grad).all()


def test_deepmi_p_joint_uses_calibrated_discriminator_probability():
    model = CalibratedSiglipModel()
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(embedding_score="p_joint"),
        model=model,
    )
    fixed_emb = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    moving_emb = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

    loss = metric._embedding_loss(fixed_emb=fixed_emb, moving_emb=moving_emb)
    expected = -torch.sigmoid(torch.tensor([[-1.25], [4.0 / 2**0.5 - 1.25]])).mean()

    torch.testing.assert_close(loss, expected)
    assert model.discriminate_calls == 1


def test_deepmi_sliding_window_backpropagates_before_encoding_next_chunk():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)
    fixed_mapping = _mapping(fixed)
    moving_mapping = _mapping(moving)
    metric.initialize_fixed_cache(fixed_mapping)

    grad_ready_before_encode = []
    original_encode = model.encode

    def encode_and_record(imgs):
        grad_ready_before_encode.append(moving.grad is not None)
        return original_encode(imgs)

    model.encode = encode_and_record
    metric.loss_and_backward(
        fixed=fixed_mapping,
        warped_moving=moving_mapping,
    )

    assert grad_ready_before_encode == [False, True]


def test_deepmi_streamed_backward_matches_full_loss_backward():
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,))
    full_scale = torch.tensor(0.9, requires_grad=True)
    streamed_scale = torch.tensor(0.9, requires_grad=True)
    full_moving = moving * full_scale
    streamed_moving = moving * streamed_scale
    fixed_mapping = _mapping(fixed)
    full_moving_mapping = _mapping(full_moving)
    streamed_moving_mapping = _mapping(streamed_moving)
    full_metric = DeepMIMetric(_deepmi_sliding_window_cfg(), CountingEmbeddingModel())
    streamed_metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(),
        CountingEmbeddingModel(),
    )
    full_metric.initialize_fixed_cache(fixed_mapping)
    streamed_metric.initialize_fixed_cache(fixed_mapping)

    full_loss = full_metric.loss(
        fixed=fixed_mapping,
        warped_moving=full_moving_mapping,
    )
    full_loss.backward()
    streamed_loss = streamed_metric.loss_and_backward(
        fixed=fixed_mapping,
        warped_moving=streamed_moving_mapping,
    )

    assert torch.allclose(streamed_loss, full_loss.detach())
    assert torch.allclose(streamed_scale.grad, full_scale.grad)


def test_deepmi_reuses_explicit_fixed_mapping_cache():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_sliding_window_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    mask = torch.ones_like(fixed, dtype=torch.bool)
    fixed_mapping = _mapping(fixed, mask)
    metric.initialize_fixed_cache(fixed_mapping, cache_key=1)

    for _ in range(2):
        moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)
        moving_mapping = _mapping(moving, mask)
        metric.loss_and_backward(
            fixed=fixed_mapping,
            warped_moving=moving_mapping,
            cache_key=1,
            weight=1.0,
            retain_graph=False,
        )

    assert model.encode_batch_sizes == [4, 4, 4, 4, 4, 4]


def test_deepmi_multichannel_mode_scores_channels_as_single_channel_images():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(
        _deepmi_sliding_window_cfg(channel_mode="all"),
        model=model,
    )
    first_channel = torch.linspace(0.0, 1.0, 27).reshape(1, 1, 3, 3, 3)
    second_channel = torch.linspace(0.2, 0.8, 27).reshape(1, 1, 3, 3, 3)
    fixed = torch.cat([first_channel, second_channel], dim=1)
    moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)
    mask = torch.ones((1, 1, 3, 3, 3), dtype=torch.bool)
    fixed_mapping = _mapping(fixed, mask)
    moving_mapping = _mapping(moving, mask)

    metric.initialize_fixed_cache(fixed_mapping, cache_key=0)
    metric.loss_and_backward(
        fixed=fixed_mapping,
        warped_moving=moving_mapping,
        cache_key=0,
        weight=1.0,
        retain_graph=False,
    )

    assert model.encode_batch_sizes == [4] * 8
    assert moving.grad[:, 0].abs().sum() > 0
    assert moving.grad[:, 1].abs().sum() > 0
