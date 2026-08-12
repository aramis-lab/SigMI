import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from eval.registration.convex_adam_upstream.convex_adam_utils import MINDSSC
from eval.registration.metrics.interface import SpatialFeatureSSDMetric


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


class MINDSSCMetric(SpatialFeatureSSDMetric):
    """extract MIND-SSC features and compare them with SSD."""

    name = "mindssc"
    is_symmetric = True
    channel_mode = "all"
    sampling_spacing_smoothing_before_preprocessing = True

    def __init__(self, metric_cfg):
        self._initialize_sampling_spacing_smoothing(metric_cfg)
        self.radius = int(metric_cfg.radius)
        self.dilation = int(metric_cfg.dilation)
        self.loss_scale = float(metric_cfg.loss_scale)
        self.mask_erosion_kernel_size = int(metric_cfg.mask.erosion_kernel_size)
        self.mask_erosion_threshold = float(metric_cfg.mask.erosion_threshold)
        self.mask_downsample_factor = int(metric_cfg.mask.downsample_factor)
        self._initialize_local_cost(metric_cfg.local_cost)

    def _preprocess_values(self, image, role, mask):
        _ = role
        assert image.ndim == 5 and image.shape[0] == 1, (
            "MIND-SSC preprocessing expects one 3D registration image"
        )
        image = image[:, :1].float()
        if mask is not None:
            image = fill_masked_image(
                image,
                mask,
                erosion_kernel_size=self.mask_erosion_kernel_size,
                erosion_threshold=self.mask_erosion_threshold,
                downsample_factor=self.mask_downsample_factor,
            )
        features = MINDSSC(
            image,
            radius=self.radius,
            dilation=self.dilation,
            device=image.device,
        )
        return features

    def loss(
        self,
        fixed,
        warped_moving,
        cache_key=0,
        visualization_dir=None,
    ):
        _ = cache_key, visualization_dir
        fixed_values, moving_values, valid_mask = (
            self._sample_image_pair_and_valid_mask(fixed, warped_moving)
        )
        square_error = (moving_values - fixed_values).square() * valid_mask
        loss = square_error.sum() / valid_mask.expand_as(square_error).sum()
        return self.loss_scale * loss, 1
