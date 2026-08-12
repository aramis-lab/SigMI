from math import prod

from composable_mapping import Center, OriginalFOV, no_sampling_cache, samplable_volume
import torch
from torch.optim import Adam

from eval.registration.metrics.interface import RegistrationMetric
from eval.registration.metrics.cost_volume import (
    enumerate_cost_volume,
)
from eval.registration.metrics.utils import (
    metric_channel_mode,
    minmax_normalize_values,
)
from eval.registration.mapping_utils import (
    downsample_mapping,
    inner_grid_coordinate_system,
    mapping_from_values,
    mapping_values_and_mask,
    resample_with_derivative_magnitude,
    select_mapping_channels,
    shift_with_zeros,
)
from eval.registration.locor_upstream.feature_extractor import FeatureExtractor
from eval.registration.locor_upstream.gaussian_sampler import GaussianSampler
from eval.registration.locor_upstream.local_least_squares_error import (
    local_least_squares_error,
)
from utils.offline_logging import write_json


def _window_mean(stride, jitter):
    """sample the upstream gaussian-window offset for one objective call."""
    if not jitter:
        return [0.0, 0.0, 0.0]
    return [
        (2 * torch.rand((), device="cpu").item() - 1) / 2 * stride
        for _ in range(3)
    ]


class LocorMetric(RegistrationMetric):
    """run LoCoR's upstream local regression over mapping inputs."""

    name = "locor"
    is_symmetric = False

    def __init__(self, metric_cfg):
        self.channel_mode = metric_channel_mode(metric_cfg)
        self.n_features = int(metric_cfg.feature_extractor.n_features)
        self.n_hidden_features = [
            int(value) for value in metric_cfg.feature_extractor.n_hidden_features
        ]
        self.feature_learning_rate = float(
            metric_cfg.feature_extractor.learning_rate
        )
        self.static_fit_cfg = metric_cfg.static_feature_extractor_fit
        self.window_std = float(metric_cfg.local_least_squares.window_std)
        self.window_stride = int(metric_cfg.local_least_squares.window_stride)
        self.window_truncate = float(metric_cfg.local_least_squares.window_truncate)
        self.matrix_solve_epsilon = float(
            metric_cfg.local_least_squares.matrix_solve_epsilon
        )
        self.logarithm_epsilon = float(
            metric_cfg.local_least_squares.logarithm_epsilon
        )
        self.feature_extractors: list[FeatureExtractor] = []
        self.local_cost_feature_cache = {}

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        """normalize, apply the solver filter, and add edge channels."""
        _ = role
        values, mask = mapping_values_and_mask(image)
        normalized = mapping_from_values(
            minmax_normalize_values(values),
            image,
            mask,
        )
        prepared = mapping_filter(normalized)
        if output_coordinate_system is not None:
            return resample_with_derivative_magnitude(
                prepared,
                output_coordinate_system,
            )
        prepared = resample_with_derivative_magnitude(
            prepared,
            inner_grid_coordinate_system(prepared),
        )
        values, mask = prepared.sample_to(normalized.coordinate_system).generate(
            generate_missing_mask=True,
            cast_mask=False,
        )
        assert mask is not None
        values = select_mapping_channels(values, self.channel_mode)
        return mapping_from_values(values, normalized, mask[:, :1])

    def _upstream_loss_map(
        self,
        moving_features,
        moving_mask,
        fixed,
        stride,
        jitter,
    ):
        fixed_values, fixed_mask = mapping_values_and_mask(fixed)
        moving_feature_mapping = samplable_volume(
            moving_features,
            mask=moving_mask,
            coordinate_system=fixed.coordinate_system,
        )
        fixed_mapping = samplable_volume(
            fixed_values,
            mask=fixed_mask,
            coordinate_system=fixed.coordinate_system,
        )
        coordinate_system = fixed.coordinate_system.reformat(
            downsampling_factor=[stride] * 3,
            reference=Center(),
            spatial_shape=OriginalFOV(fitting_method="ceil"),
        )
        std = [self.window_std] * 3
        sampler = GaussianSampler(
            truncate_at=[
                stride / 2 + self.window_truncate * value for value in std
            ],
            mean=_window_mean(stride, jitter),
            std=std,
        )
        with no_sampling_cache():
            return local_least_squares_error(
                moving_feature_mapping,
                fixed_mapping,
                sampler=sampler,
                coordinates=coordinate_system,
                regularization=self.matrix_solve_epsilon,
                eps=self.logarithm_epsilon,
            )

    def _loss_map(self, direction_index, fixed, moving, stride, jitter):
        moving_values, moving_mask = moving.sample_to(fixed.coordinate_system).generate(
            generate_missing_mask=True,
            cast_mask=False,
        )
        assert moving_mask is not None
        moving_features = self.feature_extractors[direction_index](moving_values)
        return self._upstream_loss_map(
            moving_features=moving_features,
            moving_mask=moving_mask[:, :1],
            fixed=fixed,
            stride=stride,
            jitter=jitter,
        )

    def initialize_pair(self, fixed, moving):
        self.local_cost_feature_cache = {}
        moving_values, _ = mapping_values_and_mask(moving)
        self.feature_extractors = [
            FeatureExtractor(
                n_dims=3,
                n_input_channels=moving_values.shape[1],
                n_hidden_features=self.n_hidden_features,
                n_output_channels=self.n_features,
            ).to(device=moving_values.device, dtype=moving_values.dtype)
            for _ in range(2)
        ]

    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        """fit directional bases before optimizing a discrete deformation."""
        if self.static_fit_cfg.enabled:
            fixed_fit = downsample_mapping(
                fixed,
                int(self.static_fit_cfg.downsample_factor),
            )
            moving_fit = downsample_mapping(
                moving,
                int(self.static_fit_cfg.downsample_factor),
            )
            optimizers = [
                Adam(
                    feature_extractor.parameters(),
                    lr=float(self.static_fit_cfg.learning_rate),
                )
                for feature_extractor in self.feature_extractors
            ]
            for _ in range(int(self.static_fit_cfg.n_iterations)):
                for optimizer in optimizers:
                    optimizer.zero_grad()
                forward = self._loss_map(
                    direction_index=0,
                    fixed=fixed_fit,
                    moving=moving_fit,
                    stride=int(self.static_fit_cfg.window_stride),
                    jitter=True,
                ).mean()
                reverse = self._loss_map(
                    direction_index=1,
                    fixed=moving_fit,
                    moving=fixed_fit,
                    stride=int(self.static_fit_cfg.window_stride),
                    jitter=True,
                ).mean()
                ((forward + reverse) / 2).backward()
                for optimizer in optimizers:
                    optimizer.step()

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
        return enumerate_cost_volume(
            local_costs=self.local_costs,
            direction_index=direction_index,
            fixed=fixed,
            moving=moving,
            displacement_mesh=displacement_mesh,
            sampling_spacing=sampling_spacing,
        )

    def local_costs(
        self,
        direction_index,
        fixed,
        moving,
        displacement,
        sampling_spacing,
    ):
        with torch.no_grad():
            if direction_index not in self.local_cost_feature_cache:
                moving_values, moving_mask = mapping_values_and_mask(moving)
                self.local_cost_feature_cache[direction_index] = (
                    self.feature_extractors[direction_index](moving_values.float()),
                    moving_mask,
                )
            moving_features, moving_mask = self.local_cost_feature_cache[direction_index]
            shifted_features = shift_with_zeros(moving_features, displacement)
            shifted_mask = shift_with_zeros(moving_mask, displacement)
            fixed_values, fixed_mask = mapping_values_and_mask(fixed)
            fixed_mapping = mapping_from_values(
                fixed_values.float(),
                fixed,
                fixed_mask,
            )
            return self._upstream_loss_map(
                moving_features=shifted_features,
                moving_mask=shifted_mask,
                fixed=fixed_mapping,
                stride=sampling_spacing,
                jitter=False,
            )[0, 0]

    def loss(
        self,
        fixed,
        warped_moving,
        cache_key=0,
        visualization_dir=None,
    ):
        _ = visualization_dir
        loss_map = self._loss_map(
            direction_index=int(cache_key),
            fixed=fixed,
            moving=warped_moving,
            stride=self.window_stride,
            jitter=True,
        )
        if visualization_dir is not None:
            write_json(
                visualization_dir / "sampling.json",
                {"window_count": prod(loss_map.shape[2:])},
            )
        return loss_map.mean()

    def optimizers(self):
        return [
            Adam(
                feature_extractor.parameters(),
                lr=self.feature_learning_rate,
            )
            for feature_extractor in self.feature_extractors
        ]

    def loss_and_backward(
        self,
        fixed,
        warped_moving,
        weight=1.0,
        cache_key=0,
        retain_graph=False,
        visualization_dir=None,
    ):
        loss = self.loss(
            fixed=fixed,
            warped_moving=warped_moving,
            cache_key=cache_key,
            visualization_dir=visualization_dir,
        )
        (weight * loss).backward(retain_graph=retain_graph)
        return loss.detach()
