from monai.losses import GlobalMutualInformationLoss
import torch

from eval.metrics.exceptions import InvalidMetricSupportError
from eval.metrics.histogram_cost_volume import histogram_cost_volume, histogram_local_costs
from eval.metrics.intensity import IntensityMetric
from eval.metrics.cuda_histogram import cuda_histogram_cost_volume, cuda_histogram_local_costs
from eval.metrics.local_histogram_reference import reference_cost_volume, reference_local_costs


class MattesMIMetric(IntensityMetric):
    """use MONAI's cubic-moving, boxcar-fixed Mattes-style estimator."""

    name = "mattes_mi"
    is_symmetric = False
    differentiable_in_fixed_image = False
    empty_cost = 0.0

    def __init__(self, metric_cfg):
        super().__init__(metric_cfg)
        self.histogram_backend = str(metric_cfg.local_cost.backend)
        assert self.histogram_backend in ("cuda", "monai", "monai_globalrange")
        self.cost_patch_size = int(metric_cfg.local_cost.patch_size)
        self.bin_pair_batch_size = int(metric_cfg.local_cost.bin_pair_batch_size)
        assert self.cost_patch_size > 1 and self.cost_patch_size % 2 == 1
        assert self.bin_pair_batch_size > 0
        assert int(metric_cfg.num_bins) > 4
        self.upstream = GlobalMutualInformationLoss(
            kernel_type="b-spline", num_bins=int(metric_cfg.num_bins),
            smooth_nr=float(metric_cfg.smooth_nr),
            smooth_dr=float(metric_cfg.smooth_dr), reduction="mean",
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
                    "Mattes MI needs non-constant fixed support"
                )
            if not pred.amax() > pred.amin():
                raise InvalidMetricSupportError(
                    "Mattes MI needs non-constant moving support"
                )
            losses.append(self.upstream(pred, target))
        return torch.stack(losses).mean()

    def joint_terms(self, joint, independent):
        return joint * torch.log(
            (joint + self.upstream.smooth_nr) /
            (independent + self.upstream.smooth_dr) + self.upstream.smooth_dr
        )

    def histogram_cost(self, accumulated, pa, pb):
        return self.empty_cost - accumulated
