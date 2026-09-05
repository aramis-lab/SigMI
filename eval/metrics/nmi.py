from monai.losses import GlobalMutualInformationLoss
import torch

from eval.metrics.intensity import PatchIntensityMetric


class NMIMetric(PatchIntensityMetric):
    """apply Studholme's entropy ratio to MONAI's gaussian Parzen histogram.

    the histogram estimator is upstream; the normalized reduction is ours.
    """

    name = "nmi"
    is_symmetric = True
    empty_cost = -1.0

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        assert int(metric_cfg.num_bins) > 1
        self.entropy_epsilon = float(metric_cfg.entropy_epsilon)
        assert self.entropy_epsilon > 0
        self.upstream = GlobalMutualInformationLoss(
            kernel_type="gaussian", num_bins=int(metric_cfg.num_bins),
            sigma_ratio=float(metric_cfg.sigma_ratio),
        )

    def tensor_loss(self, fixed, moving, mask):
        valid = mask[0, 0]
        # Treat channels as independent image pairs, not extra histogram samples.
        pred = moving[0, :, valid]
        target = fixed[0, :, valid]
        wa, pa, wb, pb = self.upstream.parzen_windowing(pred, target)
        joint = torch.bmm(wa.transpose(1, 2), wb) / wa.shape[1]
        entropy_a = -(pa * pa.clamp_min(self.entropy_epsilon).log()).sum(dim=(1, 2))
        entropy_b = -(pb * pb.clamp_min(self.entropy_epsilon).log()).sum(dim=(1, 2))
        entropy_joint = -(joint * joint.clamp_min(self.entropy_epsilon).log()).sum(dim=(1, 2))
        assert (entropy_joint > 0).all(), "NMI needs positive joint entropy"
        return -((entropy_a + entropy_b) / entropy_joint).mean()

    def patch_losses(self, fixed, moving):
        wa, pa, wb, pb = self.upstream.parzen_windowing(moving, fixed)
        joint = torch.bmm(wa.transpose(1, 2), wb) / wa.shape[1]
        entropy_a = -(pa * pa.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        entropy_b = -(pb * pb.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        entropy_joint = -(joint * joint.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        assert (entropy_joint > 0).all()
        return -(entropy_a + entropy_b) / entropy_joint
