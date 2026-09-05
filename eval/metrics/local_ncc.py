from monai.losses import LocalNormalizedCrossCorrelationLoss
import torch.nn.functional as F

from eval.metrics.intensity import IntensityMetric, pool_local_costs
from eval.registration.mapping_utils import sample_image_pair_and_masks, shift_with_zeros


class LocalNCCMetric(IntensityMetric):
    """wrap MONAI's squared local ncc, retaining its window and loss scale."""

    name = "local_ncc"
    is_symmetric = True
    empty_cost = 0.0

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        self.cost_patch_size = int(metric_cfg.local_cost.patch_size)
        assert self.cost_patch_size > 1 and self.cost_patch_size % 2 == 1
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

    def local_costs(self, direction_index, fixed, moving, displacement, sampling_spacing):
        first, second, first_mask, second_mask, _ = sample_image_pair_and_masks(
            fixed, moving, self.channel_mode
        )
        second = shift_with_zeros(second, displacement)
        mask = first_mask & shift_with_zeros(second_mask, displacement)
        scores = self.upstream(second, first)
        supported = F.max_pool3d(
            (~mask).float(), self.kernel_size, stride=1, padding=self.kernel_size // 2
        ) == 0
        width = self.cost_patch_size
        fraction = F.avg_pool3d(F.pad(supported.to(scores.dtype), (width // 2,) * 6), width, stride=1)
        dense = F.avg_pool3d(F.pad(scores * supported, (width // 2,) * 6), width, stride=1)
        dense = dense / fraction.clamp_min(1 / width ** 3)
        # Constant local support carries no correspondence information.
        informative = None
        for image in (first, second):
            high = F.max_pool3d(image.masked_fill(~mask, -float('inf')),
                                width, stride=1, padding=width // 2)
            low = -F.max_pool3d(-image.masked_fill(~mask, float('inf')),
                                width, stride=1, padding=width // 2)
            varying = high > low
            informative = varying if informative is None else informative & varying
        dense = dense * informative
        return pool_local_costs(dense, fraction > 0, sampling_spacing, self.empty_cost)
