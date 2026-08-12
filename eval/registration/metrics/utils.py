import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


def metric_channel_mode(metric_cfg):
    """read and validate a metric's channel selection."""
    channel_mode = metric_cfg.channel_mode
    assert channel_mode in ("first", "all"), "metric channel_mode must be 'first' or 'all'"
    return channel_mode


def minmax_normalize_values(values):
    """convert one non-constant image tensor to the unit interval."""
    values = values.float()
    image_min = values.amin()
    image_max = values.amax()
    assert image_max > image_min, "registration images must be non-constant"
    return (values - image_min) / (image_max - image_min)


def fill_masked_image(
    image,
    mask,
    erosion_kernel_size,
    erosion_threshold,
    downsample_factor,
):
    """reproduce upstream masked-convexadam nearest-fill preprocessing."""
    spatial_shape = tuple(int(value) for value in image.shape[2:])
    assert erosion_kernel_size % 2 == 1
    assert all(value % downsample_factor == 0 for value in spatial_shape), (
        "masked ConvexAdam preprocessing expects divisible spatial sizes"
    )
    padding = erosion_kernel_size // 2
    average = nn.Sequential(
        nn.ReplicationPad3d(padding),
        nn.AvgPool3d(erosion_kernel_size, stride=1),
    ).to(image.device)
    eroded = (average(mask[:, :1].float()) > erosion_threshold).float()
    downsampled_outside = (
        eroded[0, 0, ::downsample_factor, ::downsample_factor, ::downsample_factor]
        == 0
    )
    _, indices = distance_transform_edt(
        downsampled_outside.cpu().numpy(),
        return_indices=True,
    )
    downsampled = image[
        0,
        0,
        ::downsample_factor,
        ::downsample_factor,
        ::downsample_factor,
    ]
    indices = tuple(torch.as_tensor(index, device=image.device) for index in indices)
    filled_downsampled = downsampled[indices][None, None]
    filled = F.interpolate(
        filled_downsampled,
        scale_factor=downsample_factor,
        mode="trilinear",
        align_corners=False,
    )
    filled[eroded.bool()] = image[eroded.bool()]
    return filled
