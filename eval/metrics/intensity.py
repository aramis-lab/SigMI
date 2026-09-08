from abc import abstractmethod

import torch
import torch.nn.functional as F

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
    """share intensity preprocessing and the mapping metric lifecycle."""

    def __init__(self, metric_cfg):
        self.channel_mode = metric_channel_mode(metric_cfg)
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

    def loss(self, fixed, warped_moving, cache_key=None, visualization_dir=None):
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

    @abstractmethod
    def local_costs(self, direction_index, fixed, moving, displacement, sampling_spacing):
        """score one displacement on the solver's control grid."""


def pool_local_costs(costs, valid, spacing, empty_cost):
    """average dense local scores over valid support in each control cell."""
    assert all(size % spacing == 0 for size in costs.shape[2:])
    total = F.avg_pool3d(torch.where(valid, costs, 0), spacing, stride=spacing)
    fraction = F.avg_pool3d(valid.to(costs.dtype), spacing, stride=spacing)
    mean = total / torch.where(fraction > 0, fraction, 1)
    return torch.where(fraction > 0, mean, empty_cost).mean(dim=(0, 1))


def local_extrema(values, mask, width):
    """find masked window extrema with three separable max-pooling passes."""
    extrema = torch.cat((values, -values), dim=1).masked_fill(~mask, -torch.inf)
    for axis in range(3):
        kernel = tuple(width if i == axis else 1 for i in range(3))
        padding = tuple(width // 2 if i == axis else 0 for i in range(3))
        extrema = F.max_pool3d(extrema, kernel, stride=1, padding=padding)
    maximum, negative_minimum = extrema.chunk(2, dim=1)
    return -negative_minimum, maximum


class PatchIntensityMetric(IntensityMetric):
    """score native-grid windows in batches, then average into control cells."""

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        self.cost_patch_size = int(metric_cfg.local_cost.patch_size)
        self.cost_patch_batch_size = int(metric_cfg.local_cost.patch_batch_size)
        assert self.cost_patch_size > 1 and self.cost_patch_size % 2 == 1
        assert self.cost_patch_batch_size > 0

    @abstractmethod
    def patch_losses(self, fixed, moving):
        """return one loss per row of valid patch intensities."""

    @abstractmethod
    def masked_patch_losses(self, fixed, moving, support):
        """score equally shaped windows without compacting their valid samples."""

    def local_costs(self, direction_index, fixed, moving, displacement, sampling_spacing):
        first, second, first_mask, second_mask, _ = sample_image_pair_and_masks(
            fixed, moving, self.channel_mode
        )
        assert first.shape[0] == 1 and first.shape == second.shape
        second = shift_with_zeros(second, displacement)
        mask = first_mask & shift_with_zeros(second_mask, displacement)
        shape = first.shape[2:]
        width = self.cost_patch_size
        padding = (width // 2,) * 6
        # Unfold creates views; only the current batch of windows is materialized.
        windows = [F.pad(value, padding).unfold(2, width, 1).unfold(3, width, 1)
                   .unfold(4, width, 1) for value in (first, second, mask)]
        n_voxels = shape[0] * shape[1] * shape[2]
        channels = first.shape[1]
        dense = first.new_full((n_voxels, channels), self.empty_cost)
        amin, amax = local_extrema(first, mask, width)
        bmin, bmax = local_extrema(second, mask, width)
        valid = (amax >= amin).reshape(channels, -1).T
        informative = ((amax > amin) & (bmax > bmin)).reshape(channels, -1).T
        # One device synchronization per candidate; never one per window batch.
        active = informative.any(1).nonzero().flatten()
        for start in range(0, active.numel(), self.cost_patch_batch_size):
            indices = active[start:start + self.cost_patch_batch_size]
            x = indices // (shape[1] * shape[2])
            y = indices // shape[2] % shape[1]
            z = indices % shape[2]
            a, b, support = [window[0, :, x, y, z].transpose(0, 1).flatten(2)
                             for window in windows]
            support = support.expand(-1, channels, -1).reshape(-1, width ** 3)
            a, b = a.reshape(-1, width ** 3), b.reshape(-1, width ** 3)
            # Filling invalid samples with the valid minimum preserves MONAI's
            # per-window intensity range; their histogram weights are excluded.
            selected = informative[indices].reshape(-1)
            aa_min = amin.reshape(channels, -1).T[indices].reshape(-1, 1)
            bb_min = bmin.reshape(channels, -1).T[indices].reshape(-1, 1)
            a = torch.where(support, a, aa_min)
            b = torch.where(support, b, bb_min)
            placeholder = (torch.arange(width ** 3, device=a.device) == 0).to(a)
            a = torch.where(selected[:, None], a, placeholder)
            b = torch.where(selected[:, None], b, placeholder)
            losses = self.masked_patch_losses(a, b, support)
            losses = torch.where(selected, losses, self.empty_cost)
            dense[indices] = losses.to(dense).reshape(-1, channels)
        dense = dense.T.reshape(1, channels, *shape)
        valid = valid.T.reshape(1, channels, *shape)
        return pool_local_costs(dense, valid, sampling_spacing, self.empty_cost)


def masked_parzen_histograms(upstream, fixed, moving, support):
    """retain MONAI's per-window ranges while excluding masked samples."""
    wa, _, wb, _ = torch.vmap(upstream.parzen_windowing)(
        moving[:, None], fixed[:, None]
    )
    weights = support[:, :, None]
    wa, wb = wa[:, 0] * weights, wb[:, 0] * weights
    count = support.sum(1).clamp_min(1)[:, None, None]
    pa = wa.sum(1, keepdim=True) / count
    pb = wb.sum(1, keepdim=True) / count
    joint = torch.bmm(wa.transpose(1, 2), wb.to(wa)) / count
    return pa, pb, joint
