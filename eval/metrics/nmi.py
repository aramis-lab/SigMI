from monai.losses import GlobalMutualInformationLoss
import torch

from eval.metrics.exceptions import InvalidMetricSupportError
from eval.metrics.histogram_cost_volume import histogram_cost_volume, histogram_local_costs
from eval.metrics.intensity import IntensityMetric
from eval.metrics.cuda_histogram import cuda_histogram_cost_volume, cuda_histogram_local_costs
from eval.metrics.local_histogram_reference import reference_cost_volume, reference_local_costs


class NMIMetric(IntensityMetric):
    """apply Studholme's NMI normalization to the same histogram as Mattes MI.

    MONAI supplies the cubic-moving, boxcar-fixed histogram estimator.
    """

    name = "nmi"
    is_symmetric = False
    differentiable_in_fixed_image = False
    empty_cost = -1.0

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        self.histogram_backend = str(metric_cfg.local_cost.backend)
        assert self.histogram_backend in ("cuda", "monai", "monai_globalrange")
        self.cost_patch_size = int(metric_cfg.local_cost.patch_size)
        self.bin_pair_batch_size = int(metric_cfg.local_cost.bin_pair_batch_size)
        assert self.cost_patch_size > 1 and self.cost_patch_size % 2 == 1
        assert self.bin_pair_batch_size > 0
        assert int(metric_cfg.num_bins) > 4
        self.entropy_epsilon = float(metric_cfg.entropy_epsilon)
        assert self.entropy_epsilon > 0
        self.upstream = GlobalMutualInformationLoss(
            kernel_type="b-spline", num_bins=int(metric_cfg.num_bins),
        )

    def cost_volume(self, direction_index, fixed, moving, displacement_mesh, sampling_spacing):
        function = {
            "cuda": cuda_histogram_cost_volume,
            "monai": reference_cost_volume,
            "monai_globalrange": histogram_cost_volume,
        }[self.histogram_backend]
        return function(
            self, direction_index, fixed, moving, displacement_mesh, sampling_spacing,
        )

    def local_costs(self, direction_index, fixed, moving, displacement, sampling_spacing):
        function = {
            "cuda": cuda_histogram_local_costs,
            "monai": reference_local_costs,
            "monai_globalrange": histogram_local_costs,
        }[self.histogram_backend]
        return function(
            self, direction_index, fixed, moving, displacement, sampling_spacing,
        )

    def tensor_loss(self, fixed, moving, mask):
        valid = mask[0, 0]
        losses = []
        for channel in range(fixed.shape[1]):
            target = fixed[0, channel][valid][None]
            pred = moving[0, channel][valid][None]
            if not target.amax() > target.amin():
                raise InvalidMetricSupportError(
                    "NMI needs non-constant fixed support"
                )
            if not pred.amax() > pred.amin():
                raise InvalidMetricSupportError(
                    "NMI needs non-constant moving support"
                )
            losses.append(self._pair_loss(pred, target))
        return torch.stack(losses).mean()

    def _pair_loss(self, pred, target):
        wa, pa, wb, pb = self.upstream.parzen_windowing(pred, target)
        joint = torch.bmm(wa.transpose(1, 2), wb.to(wa)) / wa.shape[1]
        entropy_a = -(pa * pa.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        entropy_b = -(pb * pb.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        entropy_joint = -(joint * joint.clamp_min(self.entropy_epsilon).log()).sum((1, 2))
        return -((entropy_a + entropy_b) / entropy_joint).mean()

    def joint_terms(self, joint, independent):
        return -(joint * joint.clamp_min(self.entropy_epsilon).log())

    def histogram_cost(self, accumulated, pa, pb):
        entropy_a = -(pa * pa.clamp_min(self.entropy_epsilon).log()).sum(1, keepdim=True)
        entropy_b = -(pb * pb.clamp_min(self.entropy_epsilon).log()).sum(1, keepdim=True)
        return -(entropy_a + entropy_b) / accumulated.clamp_min(self.entropy_epsilon)
