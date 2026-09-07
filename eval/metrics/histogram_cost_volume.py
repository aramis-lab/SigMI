import torch
import torch.nn.functional as F

from eval.metrics.cost_volume import enumerate_cost_volume
from eval.metrics.intensity import local_extrema, pool_local_costs
from eval.registration.mapping_utils import sample_image_pair_and_masks, shift_with_zeros


def window_mean(values, width):
    """average a zero-padded cube with separable filters."""
    for axis in range(3):
        kernel = tuple(width if i == axis else 1 for i in range(3))
        padding = tuple(width // 2 if i // 2 == 2 - axis else 0 for i in range(6))
        values = F.avg_pool3d(F.pad(values, padding), kernel, stride=1)
    return values


def image_weights(upstream, values, mask, order):
    # MONAI sees one valid image/channel, so its range is independent of
    # window position and candidate overlap. Float32 avoids half bin ties.
    channels = []
    for channel in values[0]:
        selected = channel[mask[0, 0]].float()
        weights = torch.zeros(
            (upstream.num_bins, *channel.shape),
            device=values.device, dtype=torch.float32,
        )
        if selected.numel() > 0 and selected.amax() > selected.amin():
            membership, _ = upstream.parzen_windowing_b_spline(
                selected[None], order=order,
            )
            weights[:, mask[0, 0]] = membership[0].T
        channels.append(weights)
    return torch.stack(channels)


def histogram_cost_volume(metric, direction_index, fixed, moving, displacement_mesh, sampling_spacing):
    """build Mattes MI/NMI costs using memberships shared across offsets."""
    with torch.no_grad():
        first, second, first_mask, second_mask, _ = sample_image_pair_and_masks(
            fixed, moving, metric.channel_mode,
        )
        first_weights = image_weights(metric.upstream, first, first_mask, 0)
        second_weights = image_weights(metric.upstream, second, second_mask, 3)

        def costs(direction_index, fixed, moving, displacement, sampling_spacing):
            return weighted_local_costs(
                metric,
                first, second, first_mask, second_mask,
                first_weights, second_weights, displacement, sampling_spacing,
            )

        return enumerate_cost_volume(
            costs, direction_index, fixed, moving, displacement_mesh, sampling_spacing,
        )


def histogram_local_costs(metric, direction_index, fixed, moving, displacement, sampling_spacing):
    """evaluate one offset with the same image-wide histogram ranges."""
    first, second, first_mask, second_mask, _ = sample_image_pair_and_masks(
        fixed, moving, metric.channel_mode,
    )
    return weighted_local_costs(
        metric,
        first, second, first_mask, second_mask,
        image_weights(metric.upstream, first, first_mask, 0),
        image_weights(metric.upstream, second, second_mask, 3),
        displacement, sampling_spacing,
    )


def weighted_local_costs(
    metric, first, second, first_mask, second_mask,
    first_weights, second_weights, displacement, sampling_spacing,
):
    width = metric.cost_patch_size
    second = shift_with_zeros(second, displacement)
    mask = first_mask & shift_with_zeros(second_mask, displacement)
    second_weights = shift_with_zeros(second_weights, displacement)
    fraction = window_mean(mask.float(), width)
    denominator = fraction.clamp_min(1 / width ** 3)
    amin, amax = local_extrema(first.float(), mask, width)
    bmin, bmax = local_extrema(second.float(), mask, width)
    informative = (amax > amin) & (bmax > bmin)
    bins = metric.upstream.num_bins
    costs = []
    for channel in range(first.shape[1]):
        fixed_weights = first_weights[channel:channel + 1] * mask
        moving_weights = second_weights[channel:channel + 1] * mask
        pa = window_mean(moving_weights, width) / denominator
        pb = window_mean(fixed_weights, width) / denominator
        accumulated = torch.zeros_like(fraction)
        for start in range(0, bins * bins, metric.bin_pair_batch_size):
            pairs = torch.arange(
                start, min(start + metric.bin_pair_batch_size, bins * bins),
                device=first.device,
            )
            a, b = pairs // bins, pairs % bins
            joint = window_mean(
                moving_weights[:, a] * fixed_weights[:, b], width,
            ) / denominator
            accumulated += metric.joint_terms(joint, pa[:, a] * pb[:, b]).sum(1, keepdim=True)
        loss = metric.histogram_cost(accumulated, pa, pb)
        costs.append(torch.where(informative[:, channel:channel + 1], loss, metric.empty_cost))
    dense = torch.cat(costs, dim=1)
    return pool_local_costs(dense, fraction > 0, sampling_spacing, metric.empty_cost)
