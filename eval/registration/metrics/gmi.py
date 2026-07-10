import torch
from monai.losses import GlobalMutualInformationLoss

from eval.registration.metrics.interface import RegistrationMetric

UNIT_RANGE_EPS = 1e-5


def _clamp_unit_range(image):
    """
    grid sample operations can result in some values slightly outside of [0, 1],
    so we clamp to avoid monai's GMI loss throwing an error
    """
    assert image.ndim >= 2, "GMI images must have batch and sample dimensions"
    assert torch.all(image >= -UNIT_RANGE_EPS), "GMI images must be scaled to [0, 1]"
    assert torch.all(image <= 1.0 + UNIT_RANGE_EPS), "GMI images must be scaled to [0, 1]"
    return image.clamp(0.0, 1.0)


class GlobalMutualInformationMetric(RegistrationMetric):
    """wrap monai's global mutual information loss for registration.

    registration inputs are already globally scaled to [0, 1], matching monai's
    expected intensity range without changing each local roi's contrast.
    """

    name = "gmi"
    is_symmetric = True

    def __init__(self, cfg):
        metric_cfg = cfg.eval.registration.metric
        self.loss_fn = GlobalMutualInformationLoss(
            kernel_type=metric_cfg.kernel_type,
            num_bins=int(metric_cfg.num_bins),
            sigma_ratio=float(metric_cfg.sigma_ratio),
            reduction="mean",
            smooth_nr=float(metric_cfg.smooth_nr),
            smooth_dr=float(metric_cfg.smooth_dr),
        )

    def loss(self, fixed, warped_moving):
        fixed = _clamp_unit_range(fixed)
        warped_moving = _clamp_unit_range(warped_moving)
        return self.loss_fn(warped_moving, fixed)

    def _masked_loss(self, fixed, warped_moving, valid_mask):
        assert fixed.shape == warped_moving.shape, "GMI fixed and moving shapes must match"
        assert valid_mask.shape == fixed.shape, "GMI valid mask must match image shape"
        valid_mask = valid_mask.bool()
        assert fixed.shape[0] == 1, "GMI masked registration currently expects one pair"
        assert fixed.shape[1] == 1, "GMI masked registration currently expects one channel"
        assert valid_mask.any(), "GMI masked registration needs at least one valid voxel"
        fixed_valid = fixed[valid_mask].reshape(1, 1, -1)
        warped_valid = warped_moving[valid_mask].reshape(1, 1, -1)
        return self.loss(fixed=fixed_valid, warped_moving=warped_valid)
