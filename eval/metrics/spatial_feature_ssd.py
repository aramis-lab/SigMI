import torch
import torch.nn.functional as F

from eval.registration.mapping_utils import mapping_values_and_mask


def _channel_chunked_correlate(
    fixed,
    moving,
    displacement_half_width,
    sampling_spacing,
    shape,
    n_channels,
    channel_chunk_size=12,
):
    """compute the convexadam upstream SSD volume without unfolding all channels at once.

    this keeps the original candidates, channel sum, box filters, and ordering.
    """
    height, width, depth = (int(value) for value in shape)
    displacement_width = displacement_half_width * 2 + 1
    assert channel_chunk_size > 0
    costs = torch.zeros(
        (
            displacement_width**3,
            height // sampling_spacing,
            width // sampling_spacing,
            depth // sampling_spacing,
        ),
        dtype=fixed.dtype,
        device=fixed.device,
    )
    with torch.no_grad():
        for channel_start in range(0, n_channels, channel_chunk_size):
            channel_end = min(channel_start + channel_chunk_size, n_channels)
            moving_unfolded = F.unfold(
                F.pad(
                    moving[:, channel_start:channel_end],
                    (
                        displacement_half_width,
                        displacement_half_width,
                        displacement_half_width,
                        displacement_half_width,
                        displacement_half_width,
                        displacement_half_width,
                    ),
                ).squeeze(0),
                displacement_width,
            ).view(
                channel_end - channel_start,
                -1,
                displacement_width**2,
                width // sampling_spacing,
                depth // sampling_spacing,
            )
            fixed_chunk = fixed[:, channel_start:channel_end].permute(
                1,
                2,
                0,
                3,
                4,
            )
            for index in range(displacement_width):
                channel_cost = (
                    fixed_chunk
                    - moving_unfolded[
                        :,
                        index : index + height // sampling_spacing,
                    ]
                ).square().sum(0)
                costs[index::displacement_width] += channel_cost.transpose(1, 0)
        for index in range(displacement_width):
            displacement_costs = costs[index::displacement_width].unsqueeze(1)
            costs[index::displacement_width] = F.avg_pool3d(
                F.avg_pool3d(
                    displacement_costs,
                    3,
                    stride=1,
                    padding=1,
                ),
                3,
                stride=1,
                padding=1,
            ).squeeze(1)
        costs = (
            costs.view(
                displacement_width,
                displacement_width,
                displacement_width,
                height // sampling_spacing,
                width // sampling_spacing,
                depth // sampling_spacing,
            )
            .transpose(1, 0)
            .reshape(
                displacement_width**3,
                height // sampling_spacing,
                width // sampling_spacing,
                depth // sampling_spacing,
            )
        )
        argmin = torch.argmin(costs, 0)
    return costs, argmin


def validate_spatial_feature_ssd_config(local_cost_cfg):
    """validate the optimized upstream SSD correlation configuration."""
    kernel_size = int(local_cost_cfg.kernel_size)
    aggregation_passes = int(local_cost_cfg.aggregation_passes)
    assert kernel_size == 3
    assert aggregation_passes == 2


def spatial_feature_ssd_cost_volume(
    fixed,
    moving,
    displacement_mesh,
    sampling_spacing,
):
    """construct every descriptor SSD candidate in one batched call."""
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
    costs, _ = _channel_chunked_correlate(
        fixed_pooled,
        moving_pooled,
        displacement_half_width,
        sampling_spacing,
        tuple(int(value) for value in fixed_values.shape[2:]),
        fixed_values.shape[1],
    )
    return costs
