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


class MINDSSCMetric(RegistrationMetric):
    """extract MIND-SSC features and compare them with SSD."""

    name = "mindssc"
    is_symmetric = True
    channel_mode = "all"

    def __init__(self, metric_cfg):
        self.radius = int(metric_cfg.radius)
        self.dilation = int(metric_cfg.dilation)
        self.loss_scale = float(metric_cfg.loss_scale)
        self.mask_erosion_kernel_size = int(metric_cfg.mask.erosion_kernel_size)
        self.mask_erosion_threshold = float(metric_cfg.mask.erosion_threshold)
        self.mask_downsample_factor = int(metric_cfg.mask.downsample_factor)
        self.preprocess_spatial_multiple = self.mask_downsample_factor
        validate_spatial_feature_ssd_config(metric_cfg.local_cost)

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        """filter the image, then construct MIND-SSC descriptors."""
        _ = role
        image = mapping_filter(image)
        values, mask = mapping_values_and_mask(image)
        assert values.ndim == 5 and values.shape[0] == 1, (
            "MIND-SSC preprocessing expects one 3D registration image"
        )
        values = values[:, :1].float()
        values = fill_masked_image(
            values,
            mask,
            erosion_kernel_size=self.mask_erosion_kernel_size,
            erosion_threshold=self.mask_erosion_threshold,
            downsample_factor=self.mask_downsample_factor,
        )
        features = MINDSSC(
            values,
            radius=self.radius,
            dilation=self.dilation,
            device=values.device,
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
