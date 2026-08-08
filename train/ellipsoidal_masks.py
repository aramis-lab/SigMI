from dataclasses import dataclass

import numpy as np
import torch
from monai.transforms import RandomizableTransform
from torch import Tensor


@dataclass(frozen=True)
class EllipsoidParameters:
    """parameters of a batch of ellipsoids in normalized patch coordinates.

    rotation columns are the ellipsoid principal axes in patch coordinates.
    """

    anchor: Tensor
    center: Tensor
    rotation: Tensor
    radii: Tensor
    deformation_weights: Tensor


def normalized_patch_grid(spatial_shape, device, dtype):
    """build a channel-last grid spanning [-1, 1] along every patch axis."""
    axes = [
        torch.linspace(-1.0, 1.0, steps=int(size), device=device, dtype=dtype)
        for size in spatial_shape
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


def cubic_deformation_basis(grid):
    """build a smooth degree-two-and-three coordinate basis once per grid."""
    x_0, x_1, x_2 = grid.unbind(dim=-1)
    return torch.stack(
        [
            x_0.square(),
            x_1.square(),
            x_2.square(),
            x_0 * x_1,
            x_0 * x_2,
            x_1 * x_2,
            x_0.pow(3),
            x_1.pow(3),
            x_2.pow(3),
            x_0.square() * x_1,
            x_0.square() * x_2,
            x_1.square() * x_0,
            x_1.square() * x_2,
            x_2.square() * x_0,
            x_2.square() * x_1,
            x_0 * x_1 * x_2,
        ],
        dim=-1,
    )


def _sample_power_uniform(
    n_values,
    minimum,
    maximum,
    power,
    generator,
    device,
    dtype,
):
    values = torch.rand(
        n_values,
        generator=generator,
        device=device,
        dtype=dtype,
    ).pow(float(power))
    return float(minimum) + (float(maximum) - float(minimum)) * values


def _orthonormal_frames(directions, generator):
    n_masks = directions.shape[0]
    reference = torch.zeros_like(directions)
    use_y_axis = directions[:, 2].abs() > 0.9
    reference[:, 2] = (~use_y_axis).to(directions.dtype)
    reference[:, 1] = use_y_axis.to(directions.dtype)
    tangent_1 = torch.linalg.cross(directions, reference, dim=1)
    tangent_1 = torch.nn.functional.normalize(tangent_1, dim=1)
    tangent_2 = torch.linalg.cross(directions, tangent_1, dim=1)

    angle = 2.0 * torch.pi * torch.rand(
        n_masks,
        generator=generator,
        device=directions.device,
        dtype=directions.dtype,
    )
    cos_angle = angle.cos()[:, None]
    sin_angle = angle.sin()[:, None]
    rotated_tangent_1 = cos_angle * tangent_1 + sin_angle * tangent_2
    rotated_tangent_2 = -sin_angle * tangent_1 + cos_angle * tangent_2
    return torch.stack(
        [directions, rotated_tangent_1, rotated_tangent_2],
        dim=2,
    )


def sample_ellipsoid_parameters(
    n_masks,
    normal_radius_min,
    normal_radius_max,
    tangent_radius_min,
    tangent_radius_max,
    radius_power,
    anchor_scale_min,
    anchor_scale_max,
    anchor_scale_power,
    anchor_radius_coupling,
    deformation_amplitude_min,
    deformation_amplitude_max,
    deformation_amplitude_power,
    generator,
    device,
    dtype,
):
    """sample ellipsoids whose convex boundary passes through the patch.

    the sampling is patch-relative and deliberately independent of image spacing.
    """
    assert n_masks >= 1
    directions = torch.randn(
        (n_masks, 3),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    directions = torch.nn.functional.normalize(directions, dim=1)
    rotation = _orthonormal_frames(directions, generator)

    normal_radius = _sample_power_uniform(
        n_values=n_masks,
        minimum=normal_radius_min,
        maximum=normal_radius_max,
        power=radius_power,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    tangent_radii = _sample_power_uniform(
        n_values=(n_masks, 2),
        minimum=tangent_radius_min,
        maximum=tangent_radius_max,
        power=radius_power,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    radii = torch.cat([normal_radius[:, None], tangent_radii], dim=1)
    normalized_normal_radius = (
        (normal_radius - normal_radius_min)
        / (normal_radius_max - normal_radius_min)
    )
    normalized_tangent_radii = (
        (tangent_radii - tangent_radius_min)
        / (tangent_radius_max - tangent_radius_min)
    )
    normalized_radius = torch.cat(
        [normalized_normal_radius[:, None], normalized_tangent_radii],
        dim=1,
    ).mean(dim=1)
    random_anchor_fraction = _sample_power_uniform(
        n_values=n_masks,
        minimum=0.0,
        maximum=1.0,
        power=anchor_scale_power,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    anchor_fraction = (
        anchor_radius_coupling * normalized_radius
        + (1.0 - anchor_radius_coupling) * random_anchor_fraction
    )
    anchor_scale = (
        anchor_scale_min
        + (anchor_scale_max - anchor_scale_min) * anchor_fraction
    )
    distance_to_cube = directions.abs().amax(dim=1).reciprocal()
    anchor = directions * (anchor_scale * distance_to_cube)[:, None]
    deformation_amplitude = _sample_power_uniform(
        n_values=n_masks,
        minimum=deformation_amplitude_min,
        maximum=deformation_amplitude_max,
        power=deformation_amplitude_power,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    deformation_weights = torch.randn(
        (n_masks, 16, 3),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    weight_norm = torch.linalg.vector_norm(
        deformation_weights,
        dim=(1, 2),
        keepdim=True,
    )
    deformation_weights = (
        deformation_amplitude[:, None, None]
        * deformation_weights
        / weight_norm
    )
    anchor_basis = cubic_deformation_basis(anchor)
    anchor_displacement = torch.einsum(
        "tf,tfc->tc",
        anchor_basis,
        deformation_weights,
    )
    center = (
        anchor
        + anchor_displacement
        - normal_radius[:, None] * directions
    )
    return EllipsoidParameters(
        anchor=anchor,
        center=center,
        rotation=rotation,
        radii=radii,
        deformation_weights=deformation_weights,
    )


def ellipsoid_level_sets(grid, deformation_basis, parameters):
    """evaluate smoothly deformed ellipsoid fields on a normalized patch grid."""
    flat_grid = grid.reshape(-1, 3)
    flat_basis = deformation_basis.reshape(-1, 16)
    displacement = torch.einsum(
        "nf,tfc->tnc",
        flat_basis,
        parameters.deformation_weights,
    )
    shifted = flat_grid[None] + displacement - parameters.center[:, None]
    local = torch.einsum("tnc,tcd->tnd", shifted, parameters.rotation)
    values = (local / parameters.radii[:, None]).square().sum(dim=2)
    return values.reshape(parameters.center.shape[0], *grid.shape[:-1])


def ellipsoid_masks(grid, deformation_basis, parameters):
    """rasterize smoothly deformed ellipsoid interiors as boolean masks."""
    return ellipsoid_level_sets(grid, deformation_basis, parameters) <= 1.0


class RandomEllipsoidalMaskingd(RandomizableTransform):
    """apply fresh patch-relative masks to one paired training sample.

    masking runs last and remains independent of voxel spacing.
    """

    def __init__(
        self,
        keys,
        spatial_shape,
        prob,
        same_mask_probability,
        one_sided_mask_probability,
        different_masks_probability,
        fill_value,
        minimum_intersection_fraction,
        max_resample_attempts,
        anchor_scale_min,
        anchor_scale_max,
        anchor_scale_power,
        anchor_radius_coupling,
        normal_radius_min,
        normal_radius_max,
        tangent_radius_min,
        tangent_radius_max,
        radius_power,
        deformation_amplitude_min,
        deformation_amplitude_max,
        deformation_amplitude_power,
    ):
        super().__init__(prob=1.0)
        self.keys = tuple(keys)
        self.spatial_shape = tuple(int(size) for size in spatial_shape)
        self.scenario_probabilities = np.asarray(
            [
                same_mask_probability,
                one_sided_mask_probability,
                different_masks_probability,
            ],
            dtype=np.float64,
        )
        self.mask_prob = float(prob)
        self.fill_value = float(fill_value)
        self.minimum_intersection_fraction = float(minimum_intersection_fraction)
        self.max_resample_attempts = int(max_resample_attempts)
        self.parameter_kwargs = {
            "anchor_scale_min": float(anchor_scale_min),
            "anchor_scale_max": float(anchor_scale_max),
            "anchor_scale_power": float(anchor_scale_power),
            "anchor_radius_coupling": float(anchor_radius_coupling),
            "normal_radius_min": float(normal_radius_min),
            "normal_radius_max": float(normal_radius_max),
            "tangent_radius_min": float(tangent_radius_min),
            "tangent_radius_max": float(tangent_radius_max),
            "radius_power": float(radius_power),
            "deformation_amplitude_min": float(deformation_amplitude_min),
            "deformation_amplitude_max": float(deformation_amplitude_max),
            "deformation_amplitude_power": float(deformation_amplitude_power),
        }
        assert self.keys == ("c1", "c2")
        assert len(self.spatial_shape) == 3
        assert 0.0 <= self.mask_prob <= 1.0
        assert np.all(self.scenario_probabilities >= 0.0)
        assert np.isclose(self.scenario_probabilities.sum(), 1.0)
        assert 0.0 <= self.minimum_intersection_fraction <= 1.0
        assert self.max_resample_attempts >= 1
        assert (
            0.0
            <= deformation_amplitude_min
            <= deformation_amplitude_max
        )
        assert deformation_amplitude_power > 0.0

        self.grid = normalized_patch_grid(
            spatial_shape=self.spatial_shape,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.deformation_basis = cubic_deformation_basis(self.grid)

    def _sample_masks(self, n_masks, generator):
        parameters = sample_ellipsoid_parameters(
            n_masks=n_masks,
            **self.parameter_kwargs,
            generator=generator,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        return ellipsoid_masks(
            self.grid,
            self.deformation_basis,
            parameters,
        )

    def _assign_masks(self, scenario, one_side, masks):
        c1_mask = torch.ones(self.spatial_shape, dtype=torch.bool)
        c2_mask = torch.ones_like(c1_mask)
        if scenario == 0:
            c1_mask = masks[0]
            c2_mask = masks[0]
        elif scenario == 1:
            if one_side == 0:
                c1_mask = masks[0]
            else:
                c2_mask = masks[0]
        elif scenario == 2:
            c1_mask = masks[0]
            c2_mask = masks[1]
        else:
            raise ValueError(f"unsupported masking scenario {scenario}")
        assert len(masks) == self._mask_count(scenario)
        return c1_mask, c2_mask

    def _mask_count(self, scenario):
        return 2 if scenario == 2 else 1

    def __call__(self, data):
        d = dict(data)
        c1 = d[self.keys[0]]
        c2 = d[self.keys[1]]
        assert isinstance(c1, torch.Tensor) and isinstance(c2, torch.Tensor)
        assert c1.shape == c2.shape == (1, *self.spatial_shape)
        assert c1.device.type == c2.device.type == "cpu"
        assert c1.dtype == c2.dtype == torch.float32

        if self.R.random_sample() >= self.mask_prob:
            scenario = -1
            c1_mask = torch.ones(self.spatial_shape, dtype=torch.bool)
            c2_mask = torch.ones_like(c1_mask)
        else:
            scenario = int(self.R.choice(3, p=self.scenario_probabilities))
            one_side = int(self.R.randint(2))
            generator = torch.Generator().manual_seed(
                int(self.R.randint(0, np.iinfo(np.int64).max))
            )
            for _ in range(self.max_resample_attempts):
                masks = self._sample_masks(
                    self._mask_count(scenario),
                    generator,
                )
                c1_mask, c2_mask = self._assign_masks(
                    scenario,
                    one_side,
                    masks,
                )
                intersection_fraction = (c1_mask & c2_mask).float().mean()
                if intersection_fraction >= self.minimum_intersection_fraction:
                    break
            assert intersection_fraction >= self.minimum_intersection_fraction, (
                "failed to sample masks with sufficient common support"
            )

        valid_fraction_c1 = c1_mask.float().mean()
        valid_fraction_c2 = c2_mask.float().mean()
        intersection_fraction = (c1_mask & c2_mask).float().mean()
        d[self.keys[0]] = c1.masked_fill(~c1_mask[None], self.fill_value)
        d[self.keys[1]] = c2.masked_fill(~c2_mask[None], self.fill_value)
        d["mask_scenario"] = torch.as_tensor(scenario)
        d["mask_applied_to"] = torch.as_tensor(
            int((~c1_mask).any().item())
            + 2 * int((~c2_mask).any().item())
        )
        d["mask_valid_fraction_c1"] = valid_fraction_c1
        d["mask_valid_fraction_c2"] = valid_fraction_c2
        d["mask_intersection_fraction"] = intersection_fraction
        return d
