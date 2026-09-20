# source: https://hub.docker.com/r/honkamj/locor_remind2reg25 (2025-08-31), diffusion.py
"""Diffusion regularizer"""

from composable_mapping import (
    GridComposableMapping,
    LimitDirection,
    LinearInterpolator,
    OriginalShape,
    estimate_coordinate_mapping_spatial_derivatives,
)
from torch import Tensor, zeros


class Diffusion:
    """Diffusion regularizer"""

    def __call__(
        self,
        mapping: GridComposableMapping,
    ) -> Tensor:
        """Calculate gradient loss

        Args:
            mapping: Mapping for which to calculate the gradient loss
            coordinate_system: Defines sampling locations for calculating
                the loss
        """
        n_dims = len(mapping.coordinate_system.spatial_shape)
        loss: Tensor = zeros(
            1, device=mapping.coordinate_system.device, dtype=mapping.coordinate_system.dtype
        )
        for spatial_dim in range(n_dims):
            dim_gradients = estimate_coordinate_mapping_spatial_derivatives(
                mapping,
                spatial_dim=spatial_dim,
                target=mapping.coordinate_system.reformat(
                    spatial_shape=[
                        OriginalShape() - 1 if dim == spatial_dim else OriginalShape()
                        for dim in range(n_dims)
                    ]
                ),
                sampler=LinearInterpolator(
                    limit_direction=LimitDirection.left(),
                    mask_extrapolated_regions=False,
                ),
            ).generate_values()
            constant_dim_substraction = zeros(
                n_dims, dtype=dim_gradients.dtype, device=dim_gradients.device
            )
            constant_dim_substraction[spatial_dim] = 1.0
            constant_dim_substraction = constant_dim_substraction.view(-1, *(1,) * n_dims)
            dim_gradients = dim_gradients - constant_dim_substraction
            loss = loss + dim_gradients.square().mean()
        return (loss / n_dims).mean()
