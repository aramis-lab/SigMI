import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from eval.registration.mapping_utils import (
    mapping_from_values,
    mapping_values_and_mask,
    resample_mapping,
    sample_image_pair_and_valid_mask,
    shift_with_zeros,
)
from eval.metrics.exceptions import EmptyMetricOverlapError
from eval.metrics.cost_volume import enumerate_cost_volume
from eval.metrics.interface import EncodedMetric
from eval.metrics.utils import minmax_normalize_values
from utils.checkpoint import load_discriminator_from_snapshot


logger = logging.getLogger(__name__)


def _load_checkpoint(metric_cfg):
    """load the frozen discriminator selected by this metric."""
    checkpoint_root = Path(metric_cfg.checkpoint_dir)
    checkpoint_paths = sorted(checkpoint_root.glob(metric_cfg.checkpoint_glob))
    assert len(checkpoint_paths) == 1, (
        f"checkpoint glob should result in one match; "
        f"checkpoint_dir={checkpoint_root}, "
        f"checkpoint_glob={metric_cfg.checkpoint_glob}, "
        f"matches={checkpoint_paths}"
    )
    checkpoint_path = checkpoint_paths[0]
    logger.info(f"Using {metric_cfg.name} checkpoint: {checkpoint_path}")
    return load_discriminator_from_snapshot(
        snapshot_path=Path(metric_cfg.snapshot_dir),
        checkpoint_path=checkpoint_path,
        config_path=Path(metric_cfg.config_path),
    )


def _valid_encoding_geometry(spatial_shape, receptive_field, stride):
    """pad only undersized axes and align valid feature centers to the input."""
    assert receptive_field % 2 == 1
    assert stride >= 1
    radius = receptive_field // 2
    axis_padding = []
    output_shape = []
    input_start = []
    for size in spatial_shape:
        missing = max(0, receptive_field - size)
        left = missing // 2
        right = missing - left
        axis_padding.append((left, right))
        dense_size = max(1, size - 2 * radius)
        output_shape.append((dense_size - 1) // stride + 1)
        input_start.append(radius - left)
    torch_padding = tuple(
        padding
        for axis in reversed(axis_padding)
        for padding in axis
    )
    return torch_padding, tuple(output_shape), tuple(input_start)


class _SequentialImageGradients(torch.autograd.Function):
    """backpropagate the two encoder branches sequentially at unchanged inputs."""

    @staticmethod
    def forward(ctx, fixed_values, moving_values, fixed, moving, metric):
        fixed_mask = mapping_values_and_mask(fixed)[1]
        moving_mask = mapping_values_and_mask(moving)[1]
        fixed_input = mapping_from_values(fixed_values.detach(), fixed, fixed_mask)
        fixed_features = metric._encode_mapping(fixed_input, metric.memory_efficient_stride)[0]
        feature_values, feature_mask = mapping_values_and_mask(fixed_features)
        with torch.enable_grad():
            fixed_feature_leaf = feature_values.detach().requires_grad_()
            fixed_features = mapping_from_values(
                fixed_feature_leaf, fixed_features, feature_mask,
            )
            moving_leaf = moving_values.detach().requires_grad_()
            moving_input = mapping_from_values(moving_leaf, moving, moving_mask)
            moving_features = metric._encode_mapping(moving_input, metric.memory_efficient_stride)[0]
            loss = metric._feature_loss(fixed_features, moving_features)
        ctx.metric = metric
        ctx.save_for_backward(
            moving_leaf, loss, fixed_values.detach(), fixed_feature_leaf, feature_mask,
        )
        return loss.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        moving_leaf, loss, fixed_values, fixed_feature_leaf, feature_mask = ctx.saved_tensors
        moving_gradient, feature_gradient = torch.autograd.grad(
            loss, (moving_leaf, fixed_feature_leaf), grad_outputs=gradient,
        )
        # The moving encoder graph is released before constructing the fixed one.
        # Keep this tensor-only: mapping samplers use main-thread-local state.
        with torch.enable_grad():
            fixed_leaf = fixed_values.detach().requires_grad_()
            features = ctx.metric._encode_values(fixed_leaf, ctx.metric.memory_efficient_stride)
            features = features * feature_mask.to(features.dtype)
            fixed_gradient = torch.autograd.grad(
                features, fixed_leaf, grad_outputs=feature_gradient,
            )[0]
        return fixed_gradient, moving_gradient, None, None, None


class SigMIMetric(EncodedMetric):
    """compare independently encoded local volumes using mean PMI."""

    name = "sigmi"
    is_symmetric = True
    channel_mode = "all"
    cost_volume_kinds = ("negative_pmi", "negative_softmax_pmi")

    def __init__(self, metric_cfg, model):
        if model is None:
            model = _load_checkpoint(metric_cfg)
        assert int(metric_cfg.stride) >= 1, "sigmi stride must be positive"
        assert int(metric_cfg.memory_efficient_stride) >= 1, (
            "sigmi memory-efficient stride must be positive"
        )
        assert str(metric_cfg.cost_volume) in self.cost_volume_kinds, (
            f"{self.name} cost_volume must be one of {self.cost_volume_kinds}"
        )
        assert str(metric_cfg.inference_dtype) in ("float32", "bfloat16"), (
            "sigmi inference_dtype must be float32 or bfloat16"
        )
        # A late TRUSTED encoder convolution exceeds 2**31 elements. On H100,
        # native NCDHW took ~28 s per RF17 encode versus ~0.13 s with this layout;
        # see https://github.com/pytorch/pytorch/issues/155218.
        self.model = model.eval().to(memory_format=torch.channels_last_3d)
        self.stride = int(metric_cfg.stride)
        self.memory_efficient_stride = int(metric_cfg.memory_efficient_stride)
        self.cost_volume_kind = str(metric_cfg.cost_volume)
        self.inference_dtype = str(metric_cfg.inference_dtype)
        self.fixed_cache = {}
        self.cost_feature_pairs = {}
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        """normalize an unmasked image while retaining its separate validity mask."""
        assert role in ("fixed", "moving")
        values, mask = mapping_values_and_mask(image)
        values = values[:, :1]
        full_support = torch.ones_like(mask)
        normalized = mapping_from_values(
            minmax_normalize_values(values),
            image,
            full_support,
        )
        prepared = mapping_filter(normalized)
        prepared_mask = mapping_from_values(
            mask.float(),
            image,
            full_support,
        )
        prepared_mask = resample_mapping(
            prepared_mask,
            prepared.coordinate_system,
        )
        if output_coordinate_system is not None:
            prepared = resample_mapping(prepared, output_coordinate_system)
            prepared_mask = resample_mapping(
                prepared_mask,
                output_coordinate_system,
            )
        prepared_values, _ = mapping_values_and_mask(prepared)
        mask_values, mask_support = mapping_values_and_mask(prepared_mask)
        prepared_mask_values = (mask_values > 0.5) & mask_support
        return mapping_from_values(
            prepared_values,
            prepared,
            prepared_mask_values,
        )

    def _encode_values(self, volumes, stride):
        """encode raw tensors and pad only axes smaller than one receptive field."""
        volumes = volumes.float()
        padding, feature_shape, _ = _valid_encoding_geometry(
            volumes.shape[2:],
            self.model.receptive_field,
            stride,
        )
        if any(padding):
            volumes = F.pad(volumes, padding, value=0.0)
        # A late TRUSTED encoder convolution exceeds 2**31 elements. On H100,
        # native NCDHW took ~28 s per RF17 encode versus ~0.13 s with this layout;
        # see https://github.com/pytorch/pytorch/issues/155218.
        volumes = volumes.to(memory_format=torch.channels_last_3d)
        self.model.to(volumes.device)
        if self.inference_dtype == "bfloat16":
            with torch.autocast(
                device_type=volumes.device.type,
                dtype=torch.bfloat16,
            ):
                encodings = self.model.encode(volumes, stride=stride)
        else:
            encodings = self.model.encode(volumes, stride=stride)
        assert tuple(encodings.shape[2:]) == feature_shape
        return encodings

    def encode(self, volumes):
        """encode one volume batch on the configured local descriptor lattice."""
        return self._encode_values(volumes, stride=self.stride)

    def compare(self, first_encodings, second_encodings):
        """return mean similarity for every aligned pair in two encoding batches."""
        assert first_encodings.shape == second_encodings.shape
        similarity = self._similarity(first_encodings, second_encodings)
        return similarity.flatten(start_dim=1).mean(dim=1)

    def _encode_mapping(self, image, stride):
        """encode unmasked values, then apply the mask at feature centers."""
        values, image_mask = mapping_values_and_mask(image)
        padding, feature_shape, input_start = _valid_encoding_geometry(
            values.shape[2:],
            self.model.receptive_field,
            stride,
        )
        if any(padding):
            values = F.pad(values, padding, value=0.0)
        feature_coordinate_system = image.coordinate_system.reformat(
            downsampling_factor=[stride] * 3,
            spatial_shape=feature_shape,
            reference=input_start,
            target_reference=0,
        )
        mask_mapping = mapping_from_values(
            image_mask.float(),
            image,
            torch.ones_like(image_mask),
        )
        feature_mask_mapping = resample_mapping(
            mask_mapping,
            feature_coordinate_system,
        )
        mask_values, mask_support = mapping_values_and_mask(feature_mask_mapping)
        mask = (mask_values > 0.5) & mask_support
        cost_padding = (
            tuple(
                (start, size - start - feature_size)
                for start, size, feature_size in zip(
                    input_start,
                    image.coordinate_system.spatial_shape,
                    feature_shape,
                )
            )
            if stride == 1
            else None
        )
        features = self._encode_values(values, stride=stride)
        features = features * mask.to(features.dtype)
        return (
            mapping_from_values(features, feature_mask_mapping, mask),
            cost_padding,
        )

    def initialize_pair(self, fixed, moving):
        _ = fixed, moving
        self.fixed_cache = {}
        self.cost_feature_pairs = {}

    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        _ = fixed, moving

    def initialize_fixed_cache(self, fixed, cache_key=0):
        with torch.no_grad():
            self.fixed_cache[cache_key] = self._encode_mapping(
                fixed,
                stride=self.stride,
            )[0]

    def optimizers(self):
        return []

    def _similarity(self, fixed_features, moving_features):
        logits = self.model.logit(fixed_features, moving_features)
        return self.model.pmi(logits.float())

    def _mean_similarity(self, fixed_features, moving_features, valid_mask):
        similarity = self._similarity(fixed_features, moving_features)
        valid_mask = valid_mask.to(similarity.dtype)
        if not bool(valid_mask.any()):
            raise EmptyMetricOverlapError(
                f"{self.name} requires nonempty feature overlap"
            )
        return (similarity * valid_mask).sum() / valid_mask.sum()

    def loss(
        self,
        fixed,
        warped_moving,
        cache_key=None,
        visualization_dir=None,
    ):
        _ = visualization_dir
        if self.memory_efficient_backward and cache_key is None and torch.is_grad_enabled():
            fixed_values, _ = mapping_values_and_mask(fixed)
            moving_values, _ = mapping_values_and_mask(warped_moving)
            if fixed_values.requires_grad and moving_values.requires_grad:
                return _SequentialImageGradients.apply(
                    fixed_values, moving_values, fixed, warped_moving, self,
                )
        if cache_key is None:
            fixed_features, _ = self._encode_mapping(fixed, stride=self.stride)
        else:
            fixed_features = self.fixed_cache[cache_key]
        moving_features, _ = self._encode_mapping(
            warped_moving,
            stride=self.stride,
        )
        return self._feature_loss(fixed_features, moving_features)

    def _feature_loss(self, fixed_features, moving_features):
        """compare feature mappings over their valid overlap."""
        fixed_features, moving_features, valid_mask = (
            sample_image_pair_and_valid_mask(
                fixed_features,
                moving_features,
                self.channel_mode,
            )
        )
        return -self._mean_similarity(
            fixed_features,
            moving_features,
            valid_mask,
        )

    def local_costs(
        self,
        direction_index,
        fixed,
        moving,
        displacement,
        sampling_spacing,
    ):
        """average dense similarity inside each convex-stage control-grid cell."""
        _ = fixed, moving
        fixed_features_mapping, moving_features_mapping, cost_padding = (
            self.cost_feature_pairs[direction_index]
        )
        fixed_features, fixed_mask = mapping_values_and_mask(
            fixed_features_mapping
        )
        moving_features, moving_mask = mapping_values_and_mask(
            moving_features_mapping
        )
        assert fixed_features.shape == moving_features.shape
        shifted_moving = shift_with_zeros(moving_features, displacement)
        shifted_mask = shift_with_zeros(moving_mask, displacement)
        valid_mask = fixed_mask & shifted_mask
        similarity = self._similarity(fixed_features, shifted_moving)
        valid_similarity = similarity * valid_mask.to(similarity.dtype)
        cost_padding = tuple(
            value
            for padding in reversed(cost_padding)
            for value in padding
        )
        valid_similarity = F.pad(valid_similarity, cost_padding, value=0.0)
        valid_mask = F.pad(valid_mask, cost_padding, value=False)
        assert all(
            size % sampling_spacing == 0 for size in valid_similarity.shape[2:]
        )
        similarity_sum = F.avg_pool3d(
            valid_similarity,
            kernel_size=sampling_spacing,
            stride=sampling_spacing,
        )
        valid_fraction = F.avg_pool3d(
            valid_mask.float(),
            kernel_size=sampling_spacing,
            stride=sampling_spacing,
        )
        safe_fraction = torch.where(
            valid_fraction > 0,
            valid_fraction,
            torch.ones_like(valid_fraction),
        )
        mean_similarity = torch.where(
            valid_fraction > 0,
            similarity_sum / safe_fraction,
            torch.zeros_like(similarity_sum),
        )
        return -mean_similarity[0, 0]

    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        if direction_index not in self.cost_feature_pairs:
            if direction_index == 1 and 0 in self.cost_feature_pairs:
                fixed_features, moving_features, cost_padding = (
                    self.cost_feature_pairs[0]
                )
                self.cost_feature_pairs[1] = (
                    moving_features,
                    fixed_features,
                    cost_padding,
                )
            else:
                with torch.no_grad():
                    fixed_features, fixed_padding = self._encode_mapping(
                        fixed,
                        stride=1,
                    )
                    moving_features, moving_padding = self._encode_mapping(
                        moving,
                        stride=1,
                    )
                assert fixed_padding == moving_padding
                self.cost_feature_pairs[direction_index] = (
                    fixed_features,
                    moving_features,
                    fixed_padding,
                )
        negative_similarity = enumerate_cost_volume(
            local_costs=self.local_costs,
            direction_index=direction_index,
            fixed=fixed,
            moving=moving,
            displacement_mesh=displacement_mesh,
            sampling_spacing=sampling_spacing,
        )
        if self.cost_volume_kind == self.cost_volume_kinds[0]:
            return negative_similarity
        return -F.softmax(-negative_similarity, dim=0)
