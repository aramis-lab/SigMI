# source: https://hub.docker.com/r/honkamj/locor_remind2reg25 (2025-08-31), locor/feature_extractor.py
# Changed submission definitions retained verbatim; identical definitions imported from parent.
"""Learned regression feature extraction model"""

from typing import Sequence

import torch.nn
from composable_mapping import (
    CoordinateSystem,
    LimitDirection,
    LinearInterpolator,
    MappableTensor,
    SamplableVolume,
    mappable,
    stack_mappable_tensors,
)
from torch import cat
from torch.nn import Module, ModuleList


class FeatureExtractor(Module):
    """Learned regression feature extraction model"""

    def __init__(
        self,
        n_dims: int,
        n_input_channels: int,
        n_hidden_features: Sequence[int],
        n_output_channels: int,
        use_derivative_magnitude: bool,
        n_groups: int,
    ) -> None:
        super().__init__()
        self._initial_conv = self._conv_nd(n_dims)(
            (
                n_input_channels
                if not use_derivative_magnitude
                else 2 * n_input_channels
            ),
            n_hidden_features[0],
            kernel_size=1,
            groups=n_groups,
        )
        self._hidden_layers = ModuleList(
            [
                self._conv_nd(n_dims)(
                    n_hidden_features[i], n_hidden_features[i + 1], kernel_size=1, groups=n_groups
                )
                for i in range(len(n_hidden_features) - 1)
            ]
        )
        # self._scanning_direction = Parameter(torch.ones((n_dims,) + (1,) * (n_dims + 1)))
        self._final_conv = self._conv_nd(n_dims)(
            n_hidden_features[-1],
            n_output_channels,
            kernel_size=1,
            groups=n_groups,
        )
        self._n_dims = n_dims
        self._use_derivative_magnitude = use_derivative_magnitude

    def forward(self, volume: MappableTensor) -> MappableTensor:
        """Forward pass through the feature extraction model"""
        if self._use_derivative_magnitude:
            coordinates = CoordinateSystem.voxel(
                spatial_shape=volume.shape[2:], device=volume.device, dtype=volume.dtype
            )
            mapping = SamplableVolume(
                volume,
                coordinate_system=coordinates,
            )
            values = volume.generate_values()
            derivatives = stack_mappable_tensors(
                *(
                    mapping.modify_sampler(
                        sampler=LinearInterpolator(
                            limit_direction=LimitDirection.average()
                        ).derivative(spatial_dim=spatial_dim)
                    ).sample_to(coordinates)
                    for spatial_dim in range(self._n_dims)
                ),
                channel_index=0,
            )
            derivative_values, mask = derivatives.generate()
            derivative_magnitude = derivative_values.norm(dim=1, keepdim=False)
            values = cat(
                (
                    values,
                    derivative_magnitude,
                ),
                dim=1,
            )
            mask = mask[:, 0]
        else:
            values, mask = volume.generate()
        batch_size = values.size(0)
        values = values.view(1, -1, *values.shape[2:])
        features = self._initial_conv(values).relu()
        for layer in self._hidden_layers:
            features = layer(features).relu()
        features = self._final_conv(features).sigmoid()
        features = features.view(batch_size, -1, *features.shape[2:])
        return mappable(features, mask=mask)

    @staticmethod
    def _conv_nd(n_dims: int):
        if not isinstance(n_dims, int):
            raise ValueError("n_dims must be an integer")
        return getattr(torch.nn, f"Conv{n_dims}d")
