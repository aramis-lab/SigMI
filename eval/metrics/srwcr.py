from dataclasses import dataclass

from composable_mapping import mappable
import torch

from eval.metrics.intensity import IntensityMetric, pool_local_costs
from eval.metrics.srwcr_upstream.local_least_squares_error import (
    _extract_b_spline_features,
    _JointRegionalDensity,
    local_least_squares_error,
)
from eval.registration.mapping_utils import sample_image_pair_and_masks, shift_with_zeros


@dataclass
class RegionalFeatures:
    """cache soft bins and their zeroth, first and second intensity moments."""

    probabilities: torch.Tensor
    moments: torch.Tensor


def regional_features(values, mask, num_bins):
    """bin each full image channel once, keeping the upstream intensity range."""
    probabilities, moments = [], []
    for channel in range(values.shape[1]):
        image = values[:, channel:channel + 1].float()
        assert image.amax() > image.amin(), "SRWCR needs non-constant input"
        bins, centers = _extract_b_spline_features(image, num_bins)
        bins = bins * mask
        probabilities.append(bins)
        moments.append(torch.cat([
            bins.sum(1, keepdim=True),
            (bins * centers).sum(1, keepdim=True),
            (bins * centers.square()).sum(1, keepdim=True),
        ], dim=1))
    # Channels act as independent batch entries, not a joint distribution.
    return RegionalFeatures(torch.cat(probabilities), torch.cat(moments))


def regional_costs(target, source, displacement, kernel, spacing, padding, chunk_size, epsilon):
    """reduce the upstream joint histogram to sufficient moments per region.

    return conditional costs and region masses separately; the discrete
    solver needs a cost at each cell, not a globally weighted scalar.
    """
    def spatial_sum(values):
        return _JointRegionalDensity._spatially_separable_conv(
            values, kernel, spacing, padding, (0, 1, 2)
        )

    moments = spatial_sum(
        shift_with_zeros(source.moments[:, :1], displacement) * target.moments
    )
    mass, first, second = moments.split(1, dim=1)
    # Match upstream's global normalization before its regional epsilons.
    denominator = mass + epsilon * mass.sum((2, 3, 4), keepdim=True)
    valid = mass > 0
    denominator = torch.where(valid, denominator, 1)
    variance = second / denominator - (first / denominator).square()
    explained = torch.zeros_like(mass)
    for start in range(0, source.probabilities.shape[1], chunk_size):
        source_bins = shift_with_zeros(
            source.probabilities[:, start:start + chunk_size], displacement
        )
        n_bins = source_bins.shape[1]
        conditional = spatial_sum(torch.cat([
            source_bins * target.moments[:, :1],
            source_bins * target.moments[:, 1:2],
        ], dim=1))
        bin_mass, bin_first = conditional.split(n_bins, dim=1)
        conditional_mean = bin_first / (bin_mass + epsilon * denominator)
        explained += (bin_mass * conditional_mean.square()).sum(1, keepdim=True)
    costs = (second - explained) / torch.where(valid, mass, 1) / (variance + epsilon)
    return torch.where(valid, costs, 1), mass


class SRWCRMetric(IntensityMetric):
    """wrap the SRWCR baseline released with the LoCoR experiments."""

    name = "srwcr"
    is_symmetric = False
    empty_cost = 1.0

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        self.num_bins = int(metric_cfg.num_bins)
        self.window_stride = int(metric_cfg.window_stride)
        self.bin_chunk_size = int(metric_cfg.local_cost.bin_chunk_size)
        self.epsilon = float(metric_cfg.local_cost.epsilon)
        self.cost_feature_pairs = {}
        assert self.num_bins > 1 and self.window_stride > 0
        assert self.bin_chunk_size > 0 and self.epsilon > 0

    def initialize_pair(self, fixed, moving):
        super().initialize_pair(fixed, moving)
        self.cost_feature_pairs.clear()

    def cost_volume(self, direction_index, fixed, moving, displacement_mesh, sampling_spacing):
        if direction_index not in self.cost_feature_pairs:
            if direction_index == 1 and 0 in self.cost_feature_pairs:
                self.cost_feature_pairs[1] = self.cost_feature_pairs[0][::-1]
            else:
                with torch.no_grad():
                    first, second, first_mask, second_mask, _ = sample_image_pair_and_masks(
                        fixed, moving, self.channel_mode
                    )
                    assert first.shape[0] == 1 and first.shape == second.shape
                    self.cost_feature_pairs[direction_index] = (
                        regional_features(first, first_mask, self.num_bins),
                        regional_features(second, second_mask, self.num_bins),
                    )
        return super().cost_volume(
            direction_index, fixed, moving, displacement_mesh, sampling_spacing
        )

    def local_costs(self, direction_index, fixed, moving, displacement, sampling_spacing):
        target, source = self.cost_feature_pairs[direction_index]
        assert sampling_spacing > 0
        assert all(size % sampling_spacing == 0 for size in target.moments.shape[2:])
        # Sample the native B-spline support at every integer image voxel.
        # The extra endpoint is zero; support width remains 4 * window_stride.
        size = 4 * self.window_stride + 1
        kernel = _JointRegionalDensity._build_kernel(
            size, self.window_stride, target.moments.device, target.moments.dtype
        )
        costs, mass = regional_costs(
            target, source, displacement, kernel, 1,
            size // 2, self.bin_chunk_size, self.epsilon,
        )
        return pool_local_costs(costs, mass > 0, sampling_spacing, self.empty_cost)

    def tensor_loss(self, fixed, moving, mask):
        losses = []
        for channel in range(fixed.shape[1]):
            target = fixed[:, channel:channel + 1]
            source = moving[:, channel:channel + 1]
            assert target.amax() > target.amin(), "SRWCR needs non-constant fixed input"
            assert source.amax() > source.amin(), "SRWCR needs non-constant moving input"
            # Upstream differentiates only its first argument, the warped image.
            losses.append(local_least_squares_error(
                mappable(source, mask=mask), mappable(target.detach(), mask=mask),
                stride=self.window_stride, n_bins=self.num_bins,
            ).mean())
        return torch.stack(losses).mean()
