from monai.losses import GlobalMutualInformationLoss
import torch

from eval.metrics.intensity import PatchIntensityMetric, masked_parzen_histograms


class NMIMetric(PatchIntensityMetric):
    """apply Studholme's NMI normalization to the same histogram as Mattes MI.

    MONAI supplies the cubic-moving, boxcar-fixed histogram estimator.
    """

    name = "nmi"
    is_symmetric = False
    empty_cost = -1.0

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        assert int(metric_cfg.num_bins) > 4
        self.entropy_epsilon = float(metric_cfg.entropy_epsilon)
        assert self.entropy_epsilon > 0
        self.upstream = GlobalMutualInformationLoss(
            kernel_type="b-spline", num_bins=int(metric_cfg.num_bins),
        )

        self.histogram_loss = (
            torch.compile(self._masked_patch_losses, fullgraph=True, dynamic=True,
                          options={"emulate_precision_casts": True})
            if metric_cfg.local_cost.compile else self._masked_patch_losses
        )

    def tensor_loss(self, fixed, moving, mask):
        valid = mask[0, 0]
        losses = []
        for channel in range(fixed.shape[1]):
            target = fixed[0, channel][valid][None]
            pred = moving[0, channel][valid][None]
            assert target.amax() > target.amin(), "NMI needs non-constant fixed support"
            assert pred.amax() > pred.amin(), "NMI needs non-constant moving support"
            losses.append(self._pair_loss(pred, target))
        return torch.stack(losses).mean()

    def _pair_loss(self, pred, target):
        wa, pa, wb, pb = self.upstream.parzen_windowing(pred, target)
        joint = torch.bmm(wa.transpose(1, 2), wb.to(wa)) / wa.shape[1]
        entropy_a = -(pa * pa.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        entropy_b = -(pb * pb.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        entropy_joint = -(joint * joint.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        return -((entropy_a + entropy_b) / entropy_joint).mean()

    def patch_losses(self, fixed, moving):
        # Match Mattes MI: intensity extrema belong to each patch independently.
        return torch.vmap(self._pair_loss)(moving[:, None], fixed[:, None])

    def masked_patch_losses(self, fixed, moving, support):
        if fixed.is_cuda:
            return self.histogram_loss(fixed, moving, support)
        return self._masked_patch_losses(fixed, moving, support)

    def _masked_patch_losses(self, fixed, moving, support):
        pa, pb, joint = masked_parzen_histograms(self.upstream, fixed, moving, support)
        entropy_a = -(pa * pa.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        entropy_b = -(pb * pb.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        entropy_joint = -(joint * joint.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        return -(entropy_a + entropy_b) / entropy_joint.clamp_min(self.entropy_epsilon)
