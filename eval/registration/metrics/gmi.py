import torch
from monai.losses import GlobalMutualInformationLoss

from eval.registration.metrics.interface import RegistrationMetric, metric_channel_mode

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

    def __init__(self, metric_cfg):
        self.channel_mode = metric_channel_mode(metric_cfg)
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
        return self.loss_fn(warped_moving, fixed), 1

    def _masked_loss(self, fixed, warped_moving, valid_mask):
        assert fixed.shape == warped_moving.shape, "GMI fixed and moving shapes must match"
        assert valid_mask.shape == fixed[:, :1].shape, "GMI valid mask must match image shape"
        valid_mask = valid_mask.bool()
        assert fixed.shape[0] == 1, "GMI masked registration currently expects one pair"
        assert valid_mask.any(), "GMI masked registration needs at least one valid voxel"
        channel_losses = []
        for channel_index in range(fixed.shape[1]):
            fixed_valid = fixed[:, channel_index : channel_index + 1][valid_mask].reshape(
                1, 1, -1
            )
            warped_valid = warped_moving[:, channel_index : channel_index + 1][
                valid_mask
            ].reshape(1, 1, -1)
            if self.channel_mode == "all":
                fixed_valid = (fixed_valid - fixed_valid.amin()) / (
                    fixed_valid.amax() - fixed_valid.amin()
                )
                warped_valid = (warped_valid - warped_valid.amin()) / (
                    warped_valid.amax() - warped_valid.amin()
                )
            channel_loss, _ = self.loss(
                fixed=fixed_valid,
                warped_moving=warped_valid,
            )
            channel_losses.append(channel_loss)
        return torch.stack(channel_losses).mean(), 1
