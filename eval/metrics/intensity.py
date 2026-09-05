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
        valid = torch.zeros_like(dense, dtype=torch.bool)
        for start in range(0, n_voxels, self.cost_patch_batch_size):
            indices = torch.arange(start, min(start + self.cost_patch_batch_size, n_voxels),
                                   device=first.device)
            x = indices // (shape[1] * shape[2])
            y = indices // shape[2] % shape[1]
            z = indices % shape[2]
            a, b, support = [window[0, :, x, y, z].transpose(0, 1).flatten(2)
                             for window in windows]
            support = support.expand(-1, channels, -1).reshape(-1, width ** 3)
            a, b = a.reshape(-1, width ** 3), b.reshape(-1, width ** 3)
            counts = support.sum(1)
            losses = a.new_full((a.shape[0],), self.empty_cost)
            # Equal support counts can share a batch without adding histogram samples.
            for count in counts.unique().tolist():
                if count == 0:
                    continue
                selection = counts == count
                selected_mask = support[selection]
                aa = a[selection][selected_mask].reshape(-1, count)
                bb = b[selection][selected_mask].reshape(-1, count)
                informative = (aa.amax(1) > aa.amin(1)) & (bb.amax(1) > bb.amin(1))
                selected_losses = losses[selection]
                if informative.any():
                    selected_losses[informative] = self.patch_losses(
                        aa[informative], bb[informative]
                    )
                losses[selection] = selected_losses
            dense[indices] = losses.reshape(-1, channels)
            valid[indices] = (counts > 0).reshape(-1, channels)
        dense = dense.T.reshape(1, channels, *shape)
        valid = valid.T.reshape(1, channels, *shape)
        return pool_local_costs(dense, valid, sampling_spacing, self.empty_cost)
