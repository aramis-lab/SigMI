from abc import abstractmethod
from itertools import product

import torch

from eval.metrics.cost_volume import enumerate_cost_volume
from eval.metrics.exceptions import EmptyMetricOverlapError
from eval.metrics.interface import Metric
from eval.metrics.utils import metric_channel_mode, minmax_normalize_values
from eval.registration.mapping_utils import (
    mapping_from_values,
    mapping_values_and_mask,
    resample_mapping,
    sample_image_pair_and_masks,
    sample_image_pair_and_valid_mask,
    shift_with_zeros,
)


class IntensityMetric(Metric):
    """share intensity preprocessing and a literal patchwise convex cost path."""

    def __init__(self, metric_cfg):
        self.channel_mode = metric_channel_mode(metric_cfg)
        self.cost_patch_size = int(metric_cfg.local_cost.patch_size)
        assert self.cost_patch_size > 1
        self.fixed_cache = {}
        self.metric_optimizers = []

    @abstractmethod
    def tensor_loss(self, fixed, moving, mask):
        """score selected intensity channels and their shared validity mask."""

    def preprocess(self, image, role, mapping_filter, output_coordinate_system=None):
        values, mask = mapping_values_and_mask(image)
        prepared = mapping_filter(
            mapping_from_values(minmax_normalize_values(values), image, mask)
        )
        if output_coordinate_system is not None:
            prepared = resample_mapping(prepared, output_coordinate_system)
        return prepared

    def initialize_pair(self, fixed, moving):
        self.fixed_cache.clear()

    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        assert not self.optimizers()

    def initialize_fixed_cache(self, fixed, cache_key=0):
        self.fixed_cache[cache_key] = fixed

    def optimizers(self):
        return self.metric_optimizers

    def loss(self, fixed, warped_moving, cache_key=0, visualization_dir=None):
        fixed_values, moving_values, mask = sample_image_pair_and_valid_mask(
            fixed, warped_moving, self.channel_mode
        )
        assert fixed_values.shape[0] == 1, "registration metrics expect one image pair"
        if not mask.bool().any():
            raise EmptyMetricOverlapError(f"{self.name} has no valid overlap")
        return self.tensor_loss(fixed_values, moving_values, mask.bool())

    def cost_volume(self, direction_index, fixed, moving, displacement_mesh, sampling_spacing):
        return enumerate_cost_volume(
            self.local_costs, direction_index, fixed, moving,
            displacement_mesh, sampling_spacing,
        )

    def local_costs(self, direction_index, fixed, moving, displacement, sampling_spacing):
        """evaluate the same loss on overlapping patches at control-cell centers.

        crop boundary patches to the image domain; empty or constant patches
        carry the configured metric's neutral, uninformative cost.
        """
        fixed_values, moving_values, fixed_mask, moving_mask, _ = sample_image_pair_and_masks(
            fixed, moving, self.channel_mode
        )
        assert fixed_values.shape[0] == 1, "cost volumes expect one image pair"
        assert fixed_values.shape == moving_values.shape
        assert fixed_mask.shape == moving_mask.shape
        moving_values = shift_with_zeros(moving_values, displacement)
        mask = fixed_mask & shift_with_zeros(moving_mask, displacement)
        shape = fixed_values.shape[2:]
        assert all(size % sampling_spacing == 0 for size in shape)
        grid_shape = tuple(size // sampling_spacing for size in shape)
        costs = fixed_values.new_full(grid_shape, self.empty_cost)
        for index in product(*(range(size) for size in grid_shape)):
            centers = [value * sampling_spacing + sampling_spacing // 2 for value in index]
            slices = tuple(
                slice(max(0, center - self.cost_patch_size // 2),
                      min(size, center - self.cost_patch_size // 2 + self.cost_patch_size))
                for center, size in zip(centers, shape)
            )
            selection = (slice(None), slice(None), *slices)
            valid = mask[selection]
            if not valid.any():
                continue
            first = fixed_values[selection]
            second = moving_values[selection]
            channel_costs = []
            for channel in range(first.shape[1]):
                first_channel = first[:, channel:channel + 1]
                second_channel = second[:, channel:channel + 1]
                if (first_channel[valid].amax() == first_channel[valid].amin()
                        or second_channel[valid].amax() == second_channel[valid].amin()):
                    channel_costs.append(first.new_tensor(self.empty_cost))
                else:
                    channel_costs.append(self.tensor_loss(first_channel, second_channel, valid))
            costs[index] = torch.stack(channel_costs).mean()
        return costs
