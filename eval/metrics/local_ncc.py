from monai.losses import LocalNormalizedCrossCorrelationLoss
import torch.nn.functional as F

from eval.metrics.intensity import IntensityMetric


class LocalNCCMetric(IntensityMetric):
    """wrap MONAI's squared local ncc, retaining its window and loss scale."""

    name = "local_ncc"
    is_symmetric = True
    empty_cost = 0.0

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        self.kernel_size = int(metric_cfg.kernel_size)
        self.upstream = LocalNormalizedCrossCorrelationLoss(
            spatial_dims=3,
            kernel_size=self.kernel_size,
            kernel_type=metric_cfg.kernel_type,
            smooth_nr=float(metric_cfg.smooth_nr),
            smooth_dr=float(metric_cfg.smooth_dr),
            reduction="none",
        )

    def tensor_loss(self, fixed, moving, mask):
        loss_map = self.upstream(moving, fixed)
        # Only retain windows whose in-image support is entirely valid.
        # Outside-image zero padding remains exactly MONAI's convention.
        valid_windows = F.max_pool3d(
            (~mask).float(), self.kernel_size, stride=1,
            padding=self.kernel_size // 2,
        ) == 0
        valid_windows = valid_windows.expand_as(loss_map)
        if not valid_windows.any():
            return moving.sum() * 0.0
        return loss_map[valid_windows].mean()
