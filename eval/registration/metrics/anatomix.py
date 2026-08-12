from pathlib import Path

from monai.inferers import sliding_window_inference
import torch
import torch.nn.functional as F

from eval.registration.anatomix_upstream.network import Unet
from eval.registration.convex_adam_upstream.convex_adam_utils import MINDSSC
from eval.registration.metrics.interface import SpatialFeatureSSDMetric
from eval.registration.metrics.mindssc import fill_masked_image


def _minmax(image, clip):
    if clip is not None:
        image = image.clamp(float(clip[0]), float(clip[1]))
    image_min = image.amin()
    image_max = image.amax()
    assert image_max > image_min, "anatomix inputs must be non-constant"
    return (image - image_min) / (image_max - image_min)


class AnatomixMetric(SpatialFeatureSSDMetric):
    """combine published anatomix features with MIND-SSC.

    the configured feature scale reproduces the paper's SSD representation.
    """

    name = "anatomix"
    is_symmetric = True
    channel_mode = "all"
    sampling_spacing_smoothing_before_preprocessing = True

    def __init__(self, metric_cfg):
        self._initialize_sampling_spacing_smoothing(metric_cfg)
        self.metric_cfg = metric_cfg
        self.radius = int(metric_cfg.mind.radius)
        self.dilation = int(metric_cfg.mind.dilation)
        self.mask_erosion_kernel_size = int(
            metric_cfg.mind.mask.erosion_kernel_size
        )
        self.mask_erosion_threshold = float(metric_cfg.mind.mask.erosion_threshold)
        self.mask_downsample_factor = int(metric_cfg.mind.mask.downsample_factor)
        self.loss_scale = float(metric_cfg.loss_scale)
        self.feature_scale = float(metric_cfg.feature_scale)
        self.roi_size = tuple(int(value) for value in metric_cfg.sliding_window.roi_size)
        self.sw_batch_size = int(metric_cfg.sliding_window.batch_size)
        self.overlap = float(metric_cfg.sliding_window.overlap)
        self.sigma_scale = float(metric_cfg.sliding_window.sigma_scale)
        self.sliding_window_mode = str(metric_cfg.sliding_window.mode)
        self._initialize_local_cost(metric_cfg.local_cost)

        self.model = Unet(
            dimension=3,
            input_nc=1,
            output_nc=int(metric_cfg.model.output_channels),
            num_downs=int(metric_cfg.model.num_downs),
            ngf=int(metric_cfg.model.channel_multiplier),
            norm=str(metric_cfg.model.norm),
            interp=str(metric_cfg.model.interpolation),
            pooling=str(metric_cfg.model.pooling),
        )
        checkpoint_path = Path(str(metric_cfg.checkpoint_path)).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Anatomix checkpoint not found: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _role_clip(self, role):
        assert role in ("fixed", "moving")
        clip = (
            self.metric_cfg.fixed_clip
            if role == "fixed"
            else self.metric_cfg.moving_clip
        )
        return None if clip is None else tuple(float(value) for value in clip)

    def _preprocess_values(self, image, role, mask):
        assert image.ndim == 5 and image.shape[0] == 1, (
            "Anatomix preprocessing expects one 3D registration image"
        )
        image = image[:, :1].float()
        self.model.to(device=image.device)
        network_input = _minmax(image, self._role_clip(role))
        with torch.no_grad():
            network_features = sliding_window_inference(
                network_input,
                roi_size=self.roi_size,
                sw_batch_size=self.sw_batch_size,
                predictor=self.model,
                overlap=self.overlap,
                mode=self.sliding_window_mode,
                sigma_scale=self.sigma_scale,
            )
            mind_input = (
                image
                if mask is None
                else fill_masked_image(
                    image,
                    mask,
                    erosion_kernel_size=self.mask_erosion_kernel_size,
                    erosion_threshold=self.mask_erosion_threshold,
                    downsample_factor=self.mask_downsample_factor,
                )
            )
            mind_features = MINDSSC(
                mind_input,
                radius=self.radius,
                dilation=self.dilation,
                device=image.device,
            )
            if mask is not None:
                network_features = network_features * mask[:, :1].to(
                    network_features.dtype
                )
            return torch.cat(
                [mind_features, self.feature_scale * network_features],
                dim=1,
            )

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
