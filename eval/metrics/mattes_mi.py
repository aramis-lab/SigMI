from monai.losses import GlobalMutualInformationLoss
import torch

from eval.metrics.intensity import PatchIntensityMetric, masked_parzen_histograms


class MattesMIMetric(PatchIntensityMetric):
    """use MONAI's cubic-moving, boxcar-fixed Mattes-style estimator."""

    name = "mattes_mi"
    is_symmetric = False
    empty_cost = 0.0

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        assert int(metric_cfg.num_bins) > 4
        self.upstream = GlobalMutualInformationLoss(
            kernel_type="b-spline", num_bins=int(metric_cfg.num_bins),
            smooth_nr=float(metric_cfg.smooth_nr),
            smooth_dr=float(metric_cfg.smooth_dr), reduction="mean",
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
            assert target.amax() > target.amin(), "Mattes MI needs non-constant fixed support"
            assert pred.amax() > pred.amin(), "Mattes MI needs non-constant moving support"
            losses.append(self.upstream(pred, target))
        return torch.stack(losses).mean()

    def patch_losses(self, fixed, moving):
        # vmap keeps MONAI's intensity extrema separate for every patch.
        return torch.vmap(self.upstream)(moving[:, None], fixed[:, None])

    def masked_patch_losses(self, fixed, moving, support):
        if fixed.is_cuda:
            return self.histogram_loss(fixed, moving, support)
        return self._masked_patch_losses(fixed, moving, support)

    def _masked_patch_losses(self, fixed, moving, support):
        pa, pb, joint = masked_parzen_histograms(self.upstream, fixed, moving, support)
        independent = torch.bmm(pa.transpose(1, 2), pb)
        # MONAI forward's MI reduction, with valid-sample normalization.
        return -(joint * torch.log(
            (joint + self.upstream.smooth_nr) /
            (independent + self.upstream.smooth_dr) + self.upstream.smooth_dr
        )).sum((1, 2))
