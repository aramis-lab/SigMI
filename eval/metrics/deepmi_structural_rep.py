import torch
import torch.nn.functional as F

from eval.metrics.interface import Metric
from eval.metrics.spatial_feature_ssd import (
    spatial_feature_ssd_cost_volume,
    validate_spatial_feature_ssd_config,
)
from eval.metrics.utils import fill_masked_image, minmax_normalize_values
from eval.registration.convex_adam_upstream.convex_adam_utils import MINDSSC
from eval.registration.mapping_utils import (
    mapping_from_values,
    mapping_values_and_mask,
    resample_mapping,
    sample_image_pair_and_valid_mask,
)


def _pair_rms_feature_norm(fixed_features, fixed_mask, moving_features, moving_mask):
    """compute one descriptor RMS norm over both initial images."""
    fixed_squared_norms = fixed_features.float().square().sum(dim=1, keepdim=True)
    moving_squared_norms = moving_features.float().square().sum(dim=1, keepdim=True)
    valid_count = fixed_mask.sum() + moving_mask.sum()
    assert valid_count > 0, "feature norm scaling requires valid image support"
    mean_squared_norm = (
        fixed_squared_norms[fixed_mask].sum()
        + moving_squared_norms[moving_mask].sum()
    ) / valid_count
    return mean_squared_norm.sqrt()


class DeepMIStructuralRepMetric(Metric):
    """replace each initial image with dense normalized DeepMI features.

    DeepMI descriptors start at unit norm. Squared L2 therefore preserves the
    ordering induced by dot products, cosine similarity, and DeepMI PMI. When
    MIND-SSC is included, one shared RMS-norm ratio rescales both DeepMI
    representations.
    """

    name = "deepmi_structural_rep"
    is_symmetric = True
    channel_mode = "all"

    def __init__(self, metric_cfg, model):
        assert model is not None, (
            "deepmi structural representation requires a checkpoint model"
        )
        assert str(metric_cfg.inference_dtype) in ("float32", "bfloat16"), (
            "deepmi structural representation inference_dtype must be "
            "float32 or bfloat16"
        )
        self.model = model.eval()
        self.inference_dtype = str(metric_cfg.inference_dtype)
        self.loss_scale = float(metric_cfg.loss_scale)
        self.include_mind = bool(metric_cfg.mind.enabled)
        self.mind_radius = int(metric_cfg.mind.radius)
        self.mind_dilation = int(metric_cfg.mind.dilation)
        self.mask_erosion_kernel_size = int(
            metric_cfg.mind.mask.erosion_kernel_size
        )
        self.mask_erosion_threshold = float(
            metric_cfg.mind.mask.erosion_threshold
        )
        self.mask_downsample_factor = int(metric_cfg.mind.mask.downsample_factor)
        self.preprocess_spatial_multiple = (
            self.mask_downsample_factor if self.include_mind else 1
        )
        self.n_mind_features = None
        self.feature_scale = None
        validate_spatial_feature_ssd_config(metric_cfg.local_cost)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _encode(self, values):
        """extract one normalized descriptor at every input voxel using padding."""
        self.model.to(values.device)
        if self.inference_dtype == "bfloat16":
            with torch.autocast(
                device_type=values.device.type,
                dtype=torch.bfloat16,
            ):
                features = self.model.encode(values.float(), stride=1, pad=True)
        else:
            features = self.model.encode(values.float(), stride=1, pad=True)
        assert features.shape[0] == values.shape[0]
        assert features.shape[2:] == values.shape[2:]
        return F.normalize(features.float(), dim=1)

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        """filter once, then replace the image with its structural descriptors."""
        assert role in ("fixed", "moving")
        if role == "fixed":
            self.feature_scale = None
        image = mapping_filter(image)
        values, mask = mapping_values_and_mask(image)
        assert values.ndim == 5 and values.shape[0] == 1, (
            "DeepMI structural preprocessing expects one 3D registration image"
        )
        values = values[:, :1].float()
        with torch.no_grad():
            deepmi_features = self._encode(minmax_normalize_values(values))
            if self.include_mind:
                mind_input = fill_masked_image(
                    values,
                    mask,
                    erosion_kernel_size=self.mask_erosion_kernel_size,
                    erosion_threshold=self.mask_erosion_threshold,
                    downsample_factor=self.mask_downsample_factor,
                )
                mind_features = MINDSSC(
                    mind_input,
                    radius=self.mind_radius,
                    dilation=self.mind_dilation,
                    device=values.device,
                )
                self.n_mind_features = mind_features.shape[1]
                features = torch.cat([mind_features, deepmi_features], dim=1)
            else:
                features = deepmi_features
            features = features * mask.to(features.dtype)
        prepared = mapping_from_values(features, image, mask)
        if output_coordinate_system is not None:
            prepared = resample_mapping(prepared, output_coordinate_system)
        return prepared

    def initialize_pair(self, fixed, moving):
        if not self.include_mind or self.feature_scale is not None:
            return
        fixed_values, fixed_mask = mapping_values_and_mask(fixed)
        moving_values, moving_mask = mapping_values_and_mask(moving)
        fixed_mind = fixed_values[:, : self.n_mind_features]
        moving_mind = moving_values[:, : self.n_mind_features]
        fixed_deepmi = fixed_values[:, self.n_mind_features :]
        moving_deepmi = moving_values[:, self.n_mind_features :]
        self.feature_scale = _pair_rms_feature_norm(
            fixed_mind,
            fixed_mask,
            moving_mind,
            moving_mask,
        ) / _pair_rms_feature_norm(
            fixed_deepmi,
            fixed_mask,
            moving_deepmi,
            moving_mask,
        )

    def _scale_feature_values(self, values):
        """apply the one pair-level scalar to every DeepMI descriptor."""
        if not self.include_mind:
            return values
        assert self.feature_scale is not None, (
            "initialize the structural representation pair before scoring"
        )
        return torch.cat(
            [
                values[:, : self.n_mind_features],
                self.feature_scale.to(values) * values[:, self.n_mind_features :],
            ],
            dim=1,
        )

    def _scale_mapping(self, image):
        """apply pair-level feature scaling while retaining mapping geometry."""
        values, mask = mapping_values_and_mask(image)
        return mapping_from_values(self._scale_feature_values(values), image, mask)

    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        _ = fixed, moving

    def initialize_fixed_cache(self, fixed, cache_key=0):
        _ = fixed, cache_key

    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        _ = direction_index
        return spatial_feature_ssd_cost_volume(
            fixed=self._scale_mapping(fixed),
            moving=self._scale_mapping(moving),
            displacement_mesh=displacement_mesh,
            sampling_spacing=sampling_spacing,
        )

    def loss(
        self,
        fixed,
        warped_moving,
        cache_key=None,
        visualization_dir=None,
    ):
        _ = cache_key, visualization_dir
        fixed_values, moving_values, valid_mask = (
            sample_image_pair_and_valid_mask(
                fixed,
                warped_moving,
                self.channel_mode,
            )
        )
        fixed_values = self._scale_feature_values(fixed_values)
        moving_values = self._scale_feature_values(moving_values)
        square_error = (moving_values - fixed_values).square() * valid_mask
        loss = square_error.sum() / valid_mask.expand_as(square_error).sum()
        return self.loss_scale * loss

    def optimizers(self):
        return []
