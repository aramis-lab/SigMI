import torch.nn.functional as F

from eval.registration.convex_adam_upstream.convex_adam_utils import correlate
from eval.registration.mapping_utils import mapping_values_and_mask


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
    costs, _ = correlate(
        fixed_pooled,
        moving_pooled,
        displacement_half_width,
        sampling_spacing,
        tuple(int(value) for value in fixed_values.shape[2:]),
        fixed_values.shape[1],
    )
    return costs
