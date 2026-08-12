from eval.registration.metrics.interface import (
    SpatialFeatureSSDMetric,
    metric_channel_mode,
)


class SSDMetric(SpatialFeatureSSDMetric):
    name = "ssd"
    is_symmetric = True

    def __init__(self, metric_cfg):
        self._initialize_sampling_spacing_smoothing(metric_cfg)
        self.channel_mode = metric_channel_mode(metric_cfg)
        self._initialize_local_cost(metric_cfg.local_cost)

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
        return loss, 1
