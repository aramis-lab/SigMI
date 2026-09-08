from monai.losses import LocalNormalizedCrossCorrelationLoss
import torch
import torch.nn.functional as F

from eval.metrics.intensity import IntensityMetric
from eval.metrics.union_windows import union_window_sum, union_window_extrema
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
            fixed, moving, self.channel_mode,
        )
        first = first.float()
        second = shift_with_zeros(second.float(), displacement)
        mask = first_mask & shift_with_zeros(second_mask, displacement)
        width = self.cost_patch_size
        count = union_window_sum(mask.float(), width, sampling_spacing)
        denominator = count.clamp_min(1)
        channels = first.shape[1]
        moments = union_window_sum(torch.cat((
            first, second, first.square(), second.square(), first * second,
        ), 1) * mask, width, sampling_spacing)
        a, b, aa, bb, ab = moments.split(channels, 1)
        cross = ab - a * b / denominator
        va = (aa - a.square() / denominator).clamp_min(self.upstream.smooth_dr)
        vb = (bb - b.square() / denominator).clamp_min(self.upstream.smooth_dr)
        scores = -(cross.square() + self.upstream.smooth_nr) / (va * vb)
        amin, amax = union_window_extrema(first, mask, width, sampling_spacing)
        bmin, bmax = union_window_extrema(second, mask, width, sampling_spacing)
        informative = (count > 0) & (amax > amin) & (bmax > bmin)
        return torch.where(informative, scores, self.empty_cost).mean((0, 1))
