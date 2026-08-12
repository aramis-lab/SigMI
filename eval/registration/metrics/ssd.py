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
from eval.registration.metrics.utils import (
    metric_channel_mode,
    minmax_normalize_values,
)


class SSDMetric(RegistrationMetric):
    name = "ssd"
    is_symmetric = True

    def __init__(self, metric_cfg):
        self.channel_mode = metric_channel_mode(metric_cfg)
        validate_spatial_feature_ssd_config(metric_cfg.local_cost)

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        """normalize values, then apply the solver's mapping filter."""
        _ = role
        values, mask = mapping_values_and_mask(image)
        prepared = mapping_from_values(minmax_normalize_values(values), image, mask)
        prepared = mapping_filter(prepared)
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
        fixed_values, moving_values, valid_mask = sample_image_pair_and_valid_mask(
            fixed,
            warped_moving,
            self.channel_mode,
        )
        square_error = (moving_values - fixed_values).square() * valid_mask
        return square_error.sum() / valid_mask.expand_as(square_error).sum()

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
