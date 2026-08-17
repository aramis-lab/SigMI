from pathlib import Path

from monai.inferers import sliding_window_inference
import torch

from eval.registration.anatomix_upstream.network import Unet
from eval.registration.convex_adam_upstream.convex_adam_utils import MINDSSC
from eval.registration.mapping_utils import (
    mapping_from_values,
    mapping_values_and_mask,
    resample_mapping,
    sample_image_pair_and_valid_mask,
)
from eval.registration.metrics.interface import RegistrationMetric
from eval.registration.metrics.spatial_feature_ssd import (
    spatial_feature_ssd_cost_volume,
    validate_spatial_feature_ssd_config,
)
from eval.registration.metrics.utils import fill_masked_image


def _minmax(image, clip):
    if clip is not None:
        image = image.clamp(float(clip[0]), float(clip[1]))
    image_min = image.amin()
    image_max = image.amax()
    assert image_max > image_min, "anatomix inputs must be non-constant"
    return (image - image_min) / (image_max - image_min)


class AnatomixMetric(RegistrationMetric):
    """combine published anatomix features with MIND-SSC.

    the configured feature scale reproduces the paper's SSD representation.
    """

    name = "anatomix"
    is_symmetric = True
    channel_mode = "all"

    def __init__(self, metric_cfg):
        self.metric_cfg = metric_cfg
        self.radius = int(metric_cfg.mind.radius)
        self.dilation = int(metric_cfg.mind.dilation)
        self.mask_erosion_kernel_size = int(
            metric_cfg.mind.mask.erosion_kernel_size
        )
        self.mask_erosion_threshold = float(metric_cfg.mind.mask.erosion_threshold)
        self.mask_downsample_factor = int(metric_cfg.mind.mask.downsample_factor)
        self.preprocess_spatial_multiple = self.mask_downsample_factor
        self.loss_scale = float(metric_cfg.loss_scale)
        self.feature_scale = float(metric_cfg.feature_scale)
        self.roi_size = tuple(int(value) for value in metric_cfg.sliding_window.roi_size)
        self.sw_batch_size = int(metric_cfg.sliding_window.batch_size)
        self.overlap = float(metric_cfg.sliding_window.overlap)
        self.sigma_scale = float(metric_cfg.sliding_window.sigma_scale)
        self.sliding_window_mode = str(metric_cfg.sliding_window.mode)
        validate_spatial_feature_ssd_config(metric_cfg.local_cost)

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

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        """filter the image, then construct Anatomix and MIND features."""
        image = mapping_filter(image)
        values, mask = mapping_values_and_mask(image)
        assert values.ndim == 5 and values.shape[0] == 1, (
            "Anatomix preprocessing expects one 3D registration image"
        )
        values = values[:, :1].float()
        self.model.to(device=values.device)
        assert role in ("fixed", "moving")
        clip = (
            self.metric_cfg.fixed_clip
            if role == "fixed"
            else self.metric_cfg.moving_clip
        )
        if clip is not None:
            clip = tuple(float(value) for value in clip)
        network_input = _minmax(values, clip)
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
            mind_input = fill_masked_image(
                values,
                mask,
                erosion_kernel_size=self.mask_erosion_kernel_size,
                erosion_threshold=self.mask_erosion_threshold,
                downsample_factor=self.mask_downsample_factor,
            )
            mind_features = MINDSSC(
                mind_input,
                radius=self.radius,
                dilation=self.dilation,
                device=values.device,
            )
            network_features = network_features * mask.to(network_features.dtype)
            features = torch.cat(
                [mind_features, self.feature_scale * network_features],
                dim=1,
            )
        prepared = mapping_from_values(features, image, mask)
        if output_coordinate_system is not None:
            prepared = resample_mapping(prepared, output_coordinate_system)
        return prepared

    def initialize_pair(self, fixed, moving):
        _ = fixed, moving

    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        _ = fixed, moving

    def initialize_fixed_cache(self, fixed, cache_key=0):
        _ = fixed, cache_key

    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        _ = direction_index
        return spatial_feature_ssd_cost_volume(
            fixed=fixed,
            moving=moving,
            displacement_mesh=displacement_mesh,
            sampling_spacing=sampling_spacing,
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
            sample_image_pair_and_valid_mask(
                fixed,
                warped_moving,
                self.channel_mode,
            )
        )
        square_error = (moving_values - fixed_values).square() * valid_mask
        loss = square_error.sum() / valid_mask.expand_as(square_error).sum()
        return self.loss_scale * loss

    def loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
        visualization_dir=None,
    ):
        loss = self.loss(
            fixed=fixed,
            warped_moving=warped_moving,
            cache_key=cache_key,
            visualization_dir=visualization_dir,
        )
        (weight * loss).backward(retain_graph=retain_graph)
        return loss.detach()

    def optimizers(self):
        return []
