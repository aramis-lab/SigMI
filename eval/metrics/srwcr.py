from composable_mapping import mappable
import torch

from eval.metrics.intensity import IntensityMetric
from eval.metrics.srwcr_upstream.local_least_squares_error import local_least_squares_error


class SRWCRMetric(IntensityMetric):
    """wrap the SRWCR baseline released with the LoCoR experiments."""

    name = "srwcr"
    is_symmetric = False
    empty_cost = 1.0

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        self.num_bins = int(metric_cfg.num_bins)
        self.window_stride = int(metric_cfg.window_stride)
        assert self.num_bins > 1 and self.window_stride > 0

    def tensor_loss(self, fixed, moving, mask):
        losses = []
        for channel in range(fixed.shape[1]):
            target = fixed[:, channel:channel + 1]
            source = moving[:, channel:channel + 1]
            assert target.amax() > target.amin(), "SRWCR needs non-constant fixed input"
            assert source.amax() > source.amin(), "SRWCR needs non-constant moving input"
            # Upstream differentiates only its first argument, the warped image.
            losses.append(local_least_squares_error(
                mappable(source, mask=mask), mappable(target.detach(), mask=mask),
                stride=self.window_stride, n_bins=self.num_bins,
            ).mean())
        return torch.stack(losses).mean()
