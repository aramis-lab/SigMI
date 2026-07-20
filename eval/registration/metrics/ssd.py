import torch.nn.functional as F

from eval.registration.metrics.interface import RegistrationMetric, metric_channel_mode


class SSDMetric(RegistrationMetric):
    name = "ssd"
    is_symmetric = True

    def __init__(self, metric_cfg):
        self.channel_mode = metric_channel_mode(metric_cfg)

    def loss(self, fixed, warped_moving):
        return F.mse_loss(warped_moving, fixed), 1

    def _masked_loss(self, fixed, warped_moving, valid_mask):
        square_error = (warped_moving - fixed).square() * valid_mask
        loss = square_error.sum() / valid_mask.expand_as(square_error).sum()
        return loss, 1
