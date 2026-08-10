from composable_mapping import (
    Center,
    CoordinateSystem,
    GridComposableMapping,
    LimitDirection,
    LinearInterpolator,
    OriginalFOV,
    OriginalShape,
    samplable_volume,
)
import torch
import torch.nn.functional as F

from eval.registration.convex_adam_upstream.convex_adam_utils import correlate
from eval.registration.locor_upstream.gaussian_sampler import GaussianSampler


def tensor_to_mapping(image, mask, spacing_xyz):
    """wrap one project-format tensor in the canonical registration mapping."""
    assert image.ndim == 5 and image.shape[0] == 1
    assert len(spacing_xyz) == 3
    if mask is None:
        mask = torch.ones(
            (1, 1, *image.shape[2:]),
            device=image.device,
            dtype=torch.bool,
        )
    assert mask.shape == (image.shape[0], 1, *image.shape[2:])
    coordinates = CoordinateSystem.voxel(
        spatial_shape=tuple(int(value) for value in image.shape[2:]),
        voxel_size=[float(value) for value in spacing_xyz],
        dtype=image.dtype,
        device=image.device,
    )
    return samplable_volume(
        image,
        mask=mask.bool(),
        coordinate_system=coordinates,
    )


def mapping_from_values(values, reference, mask):
    """wrap values on an existing mapping's coordinate system."""
    assert isinstance(reference, GridComposableMapping)
    assert values.ndim == 5 and values.shape[0] == 1
    assert tuple(values.shape[2:]) == tuple(reference.coordinate_system.spatial_shape)
    assert mask.shape == (values.shape[0], 1, *values.shape[2:])
    return samplable_volume(
        values,
        mask=mask.bool(),
        coordinate_system=reference.coordinate_system,
    )


def mapping_values_and_mask(image):
    """materialize one mapping together with its required validity mask."""
    assert isinstance(image, GridComposableMapping)
    values, mask = image.sample().generate(
        generate_missing_mask=True,
        cast_mask=False,
    )
    assert mask is not None, "registration mappings must carry validity masks"
    return values, mask[:, :1].bool()


def mapping_values(image):
    """materialize one mapping's values on its own grid."""
    return mapping_values_and_mask(image)[0]


def cast_mapping(image, dtype):
    """cast mapping values while retaining its grid and validity mask."""
    values, mask = mapping_values_and_mask(image)
    return mapping_from_values(values.to(dtype), image, mask)


def downsample_mapping(image, factor):
    """average-pool one mapping onto a centered coarser grid."""
    assert factor > 0
    values, mask = mapping_values_and_mask(image)
    assert all(size % factor == 0 for size in values.shape[2:])
    pooled_values = F.avg_pool3d(values, factor, stride=factor)
    pooled_mask = F.avg_pool3d(mask.float(), factor, stride=factor) == 1.0
    coordinates = image.coordinate_system.reformat(
        downsampling_factor=[factor] * 3,
        reference=Center(),
        spatial_shape=OriginalFOV(fitting_method="ceil"),
    )
    assert tuple(coordinates.spatial_shape) == tuple(pooled_values.shape[2:])
    return samplable_volume(
        pooled_values,
        mask=pooled_mask,
        coordinate_system=coordinates,
    )


def shift_with_zeros(image, displacement):
    """translate a tensor in spatial-axis order without wrapping boundaries."""
    assert image.ndim == 5
    assert len(displacement) == 3
    output = torch.zeros_like(image)
    source_slices = [slice(None), slice(None)]
    target_slices = [slice(None), slice(None)]
    for size, shift in zip(image.shape[2:], displacement):
        assert abs(shift) < size
        if shift >= 0:
            source_slices.append(slice(0, size - shift))
            target_slices.append(slice(shift, size))
        else:
            source_slices.append(slice(-shift, size))
            target_slices.append(slice(0, size + shift))
    output[tuple(target_slices)] = image[tuple(source_slices)]
    return output


def _smoothed_channels_mapping(image, sampling_spacing, truncate_at_n_stds):
    """apply the historical stage smoothing without adding descriptors."""
    voxel_size = image.coordinate_system.grid_spacing_cpu()
    smoothing_stds = 2.0 * sampling_spacing / voxel_size / 6.0
    smoothing_stds[sampling_spacing / voxel_size <= 1.0 + 1e-3] = 1e-6
    smoothing_sampler = GaussianSampler(
        truncate_at=[truncate_at_n_stds * std for std in smoothing_stds],
        std=smoothing_stds.tolist(),
    )
    values, mask = mapping_values_and_mask(image)
    values = values * mask
    smoothed_values = (
        samplable_volume(
            values,
            coordinate_system=image.coordinate_system,
            sampler=smoothing_sampler,
        )
        .sample()
        .generate_values()
    )
    smoothed_mask = (
        samplable_volume(
            mask.to(image.dtype),
            coordinate_system=image.coordinate_system,
            sampler=smoothing_sampler,
        )
        .sample()
        .generate_values()
    )
    smoothed_values = smoothed_values / (smoothed_mask + 1e-6)
    smoothed_image = samplable_volume(
        smoothed_values,
        coordinate_system=image.coordinate_system,
        mask=mask,
        sampler=LinearInterpolator(limit_direction=LimitDirection.average()),
    )
    coordinates = image.coordinate_system.reformat(
        reference=Center(),
        spatial_shape=OriginalShape() - 2,
    )
    smoothed_values, smoothed_mask = smoothed_image.sample_to(coordinates).generate()
    return samplable_volume(
        smoothed_values,
        mask=smoothed_mask,
        coordinate_system=coordinates,
    )


def metric_channel_mode(metric_cfg):
    """read and validate the metric's solver-independent channel selection."""
    channel_mode = metric_cfg.channel_mode
    assert channel_mode in ("first", "all"), "metric channel_mode must be 'first' or 'all'"
    return channel_mode


class RegistrationMetric:
    """base interface for similarities over coordinate-aware image mappings."""

    name = "base"
    is_symmetric = False
    channel_mode = "first"

    def normalize(self, image, role):
        """apply the metric's native-value preparation on the same grid."""
        values, mask = mapping_values_and_mask(image)
        processed = self._preprocess_values(values, role=role, mask=mask)
        return mapping_from_values(processed, image, mask)

    def preprocess(self, image, role):
        """prepare one mapping while retaining its coordinates and mask."""
        return self.normalize(image, role=role)

    def _preprocess_values(self, image, role, mask):
        _ = role, mask
        image = image.float()
        image_min = image.amin()
        image_max = image.amax()
        assert image_max > image_min, "registration images must be non-constant"
        return (image - image_min) / (image_max - image_min)

    def preprocess_stage(
        self,
        image,
        role,
        sampling_spacing,
        smoothing_truncate,
    ):
        """prepare one image for a solver-owned multiresolution stage."""
        image = self.preprocess(image, role=role)
        return _smoothed_channels_mapping(
            image,
            sampling_spacing=sampling_spacing,
            truncate_at_n_stds=smoothing_truncate,
        )

    def initialize(self, fixed, moving, trainable):
        """initialize metric-owned state for one fixed and moving pair."""
        _ = fixed, moving, trainable

    def local_costs(
        self,
        direction_index,
        fixed,
        moving,
        displacement,
        sampling_spacing,
    ):
        """score regular local pairs for one candidate spatial displacement."""
        raise NotImplementedError(
            f"metric {self.name} does not implement regular-grid local costs"
        )

    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        """enumerate candidate displacements into one regular local cost volume."""
        costs = []
        with torch.no_grad():
            for mesh_displacement in displacement_mesh.reshape(3, -1).transpose(0, 1):
                integer_mesh_displacement = tuple(
                    int(value.item()) for value in mesh_displacement
                )
                assert all(
                    float(value.item()) == integer_value
                    for value, integer_value in zip(
                        mesh_displacement,
                        integer_mesh_displacement,
                    )
                )
                moving_displacement = tuple(
                    -value * sampling_spacing for value in integer_mesh_displacement
                )
                costs.append(
                    self.local_costs(
                        direction_index=direction_index,
                        fixed=fixed,
                        moving=moving,
                        displacement=moving_displacement,
                        sampling_spacing=sampling_spacing,
                    )
                )
        return torch.stack(costs)

    def init_fixed(self, fixed, cache_key=0):
        """prepare fixed-image state that can be reused across loss calls."""
        _ = fixed, cache_key

    def loss(
        self,
        fixed,
        warped_moving,
        cache_key=0,
        visualization_dir=None,
    ):
        """score one fixed and transformed-moving mapping pair."""
        raise NotImplementedError

    def loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
        visualization_dir=None,
    ):
        """compute a weighted loss and backpropagate it."""
        loss, patch_count = self.loss(
            fixed=fixed,
            warped_moving=warped_moving,
            cache_key=cache_key,
            visualization_dir=visualization_dir,
        )
        (weight * loss).backward(retain_graph=retain_graph)
        return loss.detach(), patch_count

    def optimizers(self):
        """return optimizers for metric-owned trainable state."""
        return []

    def _sample_image_pair_and_valid_mask(self, fixed, warped_moving):
        fixed_values, moving_values, _, _, valid_mask = (
            self._sample_image_pair_and_masks(fixed, warped_moving)
        )
        return fixed_values, moving_values, valid_mask.to(fixed_values.dtype)

    def _sample_image_pair_and_masks(self, fixed, warped_moving):
        """sample one pair and retain both masks plus their intersection."""
        fixed_values, fixed_mask = mapping_values_and_mask(fixed)
        moving_values, moving_mask = warped_moving.sample_to(
            fixed.coordinate_system
        ).generate(
            generate_missing_mask=True,
            cast_mask=False,
        )
        assert moving_mask is not None
        fixed_mask = fixed_mask[:, :1].bool()
        moving_mask = moving_mask[:, :1].bool()
        valid_mask = fixed_mask & moving_mask
        return (
            self._selected_mapping_channels(fixed_values),
            self._selected_mapping_channels(moving_values),
            fixed_mask,
            moving_mask,
            valid_mask,
        )

    def _selected_mapping_channels(self, values):
        if self.channel_mode == "first":
            return values[:, :1]
        assert self.channel_mode == "all", "metric channel_mode must be 'first' or 'all'"
        return values


class SpatialFeatureSSDMetric(RegistrationMetric):
    """compare precomputed feature mappings with upstream-style local SSD."""

    def _initialize_local_cost(self, local_cost_cfg):
        self.local_cost_kernel_size = int(local_cost_cfg.kernel_size)
        self.local_cost_aggregation_passes = int(local_cost_cfg.aggregation_passes)
        assert self.local_cost_kernel_size % 2 == 1
        assert self.local_cost_aggregation_passes > 0
        assert self.local_cost_kernel_size == 3
        assert self.local_cost_aggregation_passes == 2
        self.local_cost_cache = {}

    def initialize(self, fixed, moving, trainable):
        _ = fixed, moving, trainable
        self.local_cost_cache = {}

    def local_costs(
        self,
        direction_index,
        fixed,
        moving,
        displacement,
        sampling_spacing,
    ):
        assert len(displacement) == 3
        assert all(value % sampling_spacing == 0 for value in displacement)
        cache_key = (direction_index, sampling_spacing)
        if cache_key not in self.local_cost_cache:
            fixed_values, _ = mapping_values_and_mask(fixed)
            moving_values, _ = mapping_values_and_mask(moving)
            assert fixed_values.shape == moving_values.shape
            self.local_cost_cache[cache_key] = (
                F.avg_pool3d(
                    fixed_values,
                    sampling_spacing,
                    stride=sampling_spacing,
                ),
                F.avg_pool3d(
                    moving_values,
                    sampling_spacing,
                    stride=sampling_spacing,
                ),
            )
        fixed_sampled, moving_sampled = self.local_cost_cache[cache_key]
        sampled_displacement = tuple(
            value // sampling_spacing for value in displacement
        )
        shifted_moving = shift_with_zeros(moving_sampled, sampled_displacement)
        costs = (fixed_sampled - shifted_moving).square().sum(dim=1, keepdim=True)
        for _ in range(self.local_cost_aggregation_passes):
            costs = F.avg_pool3d(
                costs,
                self.local_cost_kernel_size,
                stride=1,
                padding=self.local_cost_kernel_size // 2,
            )
        return costs[0, 0]

    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        """delegate dense SSD correlation to the copied upstream implementation."""
        _ = direction_index
        fixed_values, _ = mapping_values_and_mask(fixed)
        moving_values, _ = mapping_values_and_mask(moving)
        assert fixed_values.shape == moving_values.shape
        assert all(size % sampling_spacing == 0 for size in fixed_values.shape[2:])
        displacement_half_width = int(displacement_mesh.abs().max().item())
        fixed_pooled = F.avg_pool3d(
            fixed_values,
            sampling_spacing,
            stride=sampling_spacing,
        )
        moving_pooled = F.avg_pool3d(
            moving_values,
            sampling_spacing,
            stride=sampling_spacing,
        )
        costs, _ = correlate(
            fixed_pooled,
            moving_pooled,
            displacement_half_width,
            sampling_spacing,
            tuple(int(value) for value in fixed_values.shape[2:]),
            fixed_values.shape[1],
        )
        return costs
