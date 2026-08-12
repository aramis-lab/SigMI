from math import prod

from composable_mapping import Center, OriginalFOV, no_sampling_cache, samplable_volume
import torch
from torch.optim import Adam

from eval.registration.metrics.interface import (
    RegistrationMetric,
    metric_channel_mode,
)
from eval.registration.mapping_utils import (
    downsample_mapping,
    inner_grid_coordinates,
    mapping_from_values,
    mapping_values_and_mask,
    resample_with_derivative_magnitude,
    shift_with_zeros,
    smooth_mapping,
)
from eval.registration.locor_upstream.feature_extractor import FeatureExtractor
from eval.registration.locor_upstream.gaussian_sampler import GaussianSampler
from eval.registration.locor_upstream.local_least_squares_error import (
    local_least_squares_error,
)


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
        self._initialize_sampling_spacing_smoothing(metric_cfg)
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
        self.smoothing_std = float(metric_cfg.preprocessing.smoothing_std)
        self.smoothing_truncate = float(metric_cfg.preprocessing.smoothing_truncate)
        self.feature_extractors: list[FeatureExtractor] = []
        self.local_cost_feature_cache = {}

    def preprocess(self, image, role):
        """normalize and add upstream smoothed intensity and edge channels."""
        normalized = super().preprocess(image, role=role)
        sampling_spacing = (
            3.0
            * self.smoothing_std
            * normalized.coordinate_system.grid_spacing_cpu()
        )
        prepared = smooth_mapping(
            normalized,
            sampling_spacing=sampling_spacing,
            truncate_at_n_stds=self.smoothing_truncate,
        )
        prepared = resample_with_derivative_magnitude(
            prepared,
            inner_grid_coordinates(prepared),
        )
        values, mask = prepared.sample_to(normalized.coordinate_system).generate(
            generate_missing_mask=True,
            cast_mask=False,
        )
        assert mask is not None
        values = self._selected_mapping_channels(values)
        return mapping_from_values(values, normalized, mask[:, :1])

    def prepare_for_sampling_spacing(
        self,
        image,
        role,
        sampling_spacing,
        output_coordinates,
    ):
        """smooth intensities and add gradients for a requested spacing."""
        prepared = super().preprocess(image, role=role)
        if self.sampling_spacing_smoothing_enabled:
            prepared = smooth_mapping(
                prepared,
                sampling_spacing=sampling_spacing,
                truncate_at_n_stds=self.sampling_spacing_smoothing_truncate,
            )
        return resample_with_derivative_magnitude(prepared, output_coordinates)

    def _initialize_feature_extractors(self, channels, device, dtype):
        self.feature_extractors = [
            FeatureExtractor(
                n_dims=3,
                n_input_channels=channels,
                n_hidden_features=self.n_hidden_features,
                n_output_channels=self.n_features,
            ).to(device=device, dtype=dtype)
            for _ in range(2)
        ]

    def _upstream_loss_map(
        self,
        source_features,
        source_mask,
        fixed,
        stride,
        jitter,
    ):
        fixed_values, fixed_mask = mapping_values_and_mask(fixed)
        source = samplable_volume(
            source_features,
            mask=source_mask,
            coordinate_system=fixed.coordinate_system,
        )
        target = samplable_volume(
            fixed_values,
            mask=fixed_mask,
            coordinate_system=fixed.coordinate_system,
        )
        coordinates = fixed.coordinate_system.reformat(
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
                source,
                target,
                sampler=sampler,
                coordinates=coordinates,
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
            source_features=moving_features,
            source_mask=moving_mask[:, :1],
            fixed=fixed,
            stride=stride,
            jitter=jitter,
        )

    def static_feature_extractor_fit(
        self,
        fixed,
        moving,
        n_iterations,
        learning_rate,
        downsample_factor,
        window_stride,
    ):
        """fit both directional LoCoR bases with a fixed identity deformation."""
        fixed_fit = downsample_mapping(fixed, downsample_factor)
        moving_fit = downsample_mapping(moving, downsample_factor)
        optimizers = [
            Adam(feature_extractor.parameters(), lr=learning_rate)
            for feature_extractor in self.feature_extractors
        ]
        for _ in range(n_iterations):
            for optimizer in optimizers:
                optimizer.zero_grad()
            forward = self._loss_map(
                direction_index=0,
                fixed=fixed_fit,
                moving=moving_fit,
                stride=window_stride,
                jitter=True,
            ).mean()
            reverse = self._loss_map(
                direction_index=1,
                fixed=moving_fit,
                moving=fixed_fit,
                stride=window_stride,
                jitter=True,
            ).mean()
            ((forward + reverse) / 2).backward()
            for optimizer in optimizers:
                optimizer.step()

    def initialize(self, fixed, moving, trainable):
        self.local_cost_feature_cache = {}
        moving_values, _ = mapping_values_and_mask(moving)
        self._initialize_feature_extractors(
            channels=moving_values.shape[1],
            device=moving_values.device,
            dtype=moving_values.dtype,
        )
        if not trainable and self.static_fit_cfg.enabled:
            self.static_feature_extractor_fit(
                fixed=fixed,
                moving=moving,
                n_iterations=int(self.static_fit_cfg.n_iterations),
                learning_rate=float(self.static_fit_cfg.learning_rate),
                downsample_factor=int(self.static_fit_cfg.downsample_factor),
                window_stride=int(self.static_fit_cfg.window_stride),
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
            target = mapping_from_values(fixed_values.float(), fixed, fixed_mask)
            return self._upstream_loss_map(
                source_features=shifted_features,
                source_mask=shifted_mask,
                fixed=target,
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
        return loss_map.mean(), prod(loss_map.shape[2:])

    def optimizers(self):
        return [
            Adam(
                feature_extractor.parameters(),
                lr=self.feature_learning_rate,
            )
            for feature_extractor in self.feature_extractors
        ]
