import torch
import torch.nn.functional as F

from eval.registration.convex_adam_upstream.convex_adam_utils import correlate
from eval.registration.mapping_utils import (
    mapping_from_values,
    mapping_values_and_mask,
    resample_mapping,
    shift_with_zeros,
    smooth_mapping,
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
    sampling_spacing_smoothing_before_preprocessing = False
    sampling_spacing_smoothing_enabled = False
    sampling_spacing_smoothing_truncate = 4.0

    def _initialize_sampling_spacing_smoothing(self, metric_cfg):
        """load smoothing used when an output sampling spacing is requested."""
        smoothing_cfg = metric_cfg.sampling_spacing_smoothing
        self.sampling_spacing_smoothing_enabled = bool(smoothing_cfg.enabled)
        self.sampling_spacing_smoothing_truncate = float(smoothing_cfg.truncate)

    def preprocess(self, image, role):
        """prepare one mapping while retaining its coordinates and mask."""
        values, mask = mapping_values_and_mask(image)
        processed = self._preprocess_values(values, role=role, mask=mask)
        return mapping_from_values(processed, image, mask)

    def prepare_for_sampling_spacing(
        self,
        image,
        role,
        sampling_spacing,
        output_coordinates,
    ):
        """prepare metric inputs for one requested physical sampling spacing."""
        if self.sampling_spacing_smoothing_before_preprocessing:
            if self.sampling_spacing_smoothing_enabled:
                image = smooth_mapping(
                    image,
                    sampling_spacing=sampling_spacing,
                    truncate_at_n_stds=self.sampling_spacing_smoothing_truncate,
                )
            prepared = self.preprocess(image, role=role)
        else:
            prepared = self.preprocess(image, role=role)
            if self.sampling_spacing_smoothing_enabled:
                prepared = smooth_mapping(
                    prepared,
                    sampling_spacing=sampling_spacing,
                    truncate_at_n_stds=self.sampling_spacing_smoothing_truncate,
                )
        return resample_mapping(prepared, output_coordinates)

    def _preprocess_values(self, image, role, mask):
        _ = role, mask
        image = image.float()
        image_min = image.amin()
        image_max = image.amax()
        assert image_max > image_min, "registration images must be non-constant"
        return (image - image_min) / (image_max - image_min)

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
