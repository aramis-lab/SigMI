from composable_mapping import (
    Center,
    CoordinateSystem,
    GridComposableMapping,
    LimitDirection,
    LinearInterpolator,
    OriginalFOV,
    OriginalShape,
    samplable_volume,
    stack_mappable_tensors,
)
from composable_mapping.util import combine_optional_masks
import torch
from torch import cat
import torch.nn.functional as F

from eval.registration.locor_upstream.gaussian_sampler import GaussianSampler


def tensor_to_mapping(image, mask, spacing_xyz):
    """wrap one project-format tensor in the canonical registration mapping."""
    assert image.ndim == 5 and image.shape[0] == 1
    assert len(spacing_xyz) == 3
    if mask is None:
        mask = torch.ones(
            (1, 1, *image.shape[2:]),
            device=image.device,
            dtype=torch.bool,
        )
    assert mask.shape == (image.shape[0], 1, *image.shape[2:])
    coordinates = CoordinateSystem.voxel(
        spatial_shape=tuple(int(value) for value in image.shape[2:]),
        voxel_size=[float(value) for value in spacing_xyz],
        dtype=image.dtype,
        device=image.device,
    )
    return samplable_volume(
        image,
        mask=mask.bool(),
        coordinate_system=coordinates,
    )


def mapping_from_values(values, reference, mask):
    """wrap values on an existing mapping's coordinate system."""
    assert isinstance(reference, GridComposableMapping)
    assert values.ndim == 5 and values.shape[0] == 1
    assert tuple(values.shape[2:]) == tuple(reference.coordinate_system.spatial_shape)
    assert mask.shape == (values.shape[0], 1, *values.shape[2:])
    return samplable_volume(
        values,
        mask=mask.bool(),
        coordinate_system=reference.coordinate_system,
    )


def mapping_values_and_mask(image):
    """materialize one mapping together with its required validity mask."""
    assert isinstance(image, GridComposableMapping)
    values, mask = image.sample().generate(
        generate_missing_mask=True,
        cast_mask=False,
    )
    assert mask is not None, "registration mappings must carry validity masks"
    return values, mask[:, :1].bool()


def mapping_values(image):
    """materialize one mapping's values on its own grid."""
    return mapping_values_and_mask(image)[0]


def cast_mapping(image, dtype):
    """cast mapping values while retaining its grid and validity mask."""
    values, mask = mapping_values_and_mask(image)
    return mapping_from_values(values.to(dtype), image, mask)


def downsample_mapping(image, factor):
    """average-pool one mapping onto a centered coarser grid."""
    assert factor > 0
    values, mask = mapping_values_and_mask(image)
    assert all(size % factor == 0 for size in values.shape[2:])
    pooled_values = F.avg_pool3d(values, factor, stride=factor)
    pooled_mask = F.avg_pool3d(mask.float(), factor, stride=factor) == 1.0
    coordinates = image.coordinate_system.reformat(
        downsampling_factor=[factor] * 3,
        reference=Center(),
        spatial_shape=OriginalFOV(fitting_method="ceil"),
    )
    assert tuple(coordinates.spatial_shape) == tuple(pooled_values.shape[2:])
    return samplable_volume(
        pooled_values,
        mask=pooled_mask,
        coordinate_system=coordinates,
    )


def shift_with_zeros(image, displacement):
    """translate a tensor in spatial-axis order without wrapping boundaries."""
    assert image.ndim == 5
    assert len(displacement) == 3
    output = torch.zeros_like(image)
    source_slices = [slice(None), slice(None)]
    target_slices = [slice(None), slice(None)]
    for size, shift in zip(image.shape[2:], displacement):
        assert abs(shift) < size
        if shift >= 0:
            source_slices.append(slice(0, size - shift))
            target_slices.append(slice(shift, size))
        else:
            source_slices.append(slice(-shift, size))
            target_slices.append(slice(0, size + shift))
    output[tuple(target_slices)] = image[tuple(source_slices)]
    return output


def smooth_mapping(image, sampling_spacing, truncate_at_n_stds):
    """apply mask-normalized Gaussian smoothing on a mapping's native grid."""
    voxel_size = image.coordinate_system.grid_spacing_cpu()
    smoothing_stds = 2.0 * sampling_spacing / voxel_size / 6.0
    smoothing_stds[sampling_spacing / voxel_size <= 1.0 + 1e-3] = 1e-6
    smoothing_sampler = GaussianSampler(
        truncate_at=[truncate_at_n_stds * std for std in smoothing_stds],
        std=smoothing_stds.tolist(),
    )
    values, mask = mapping_values_and_mask(image)
    smoothed_values = (
        samplable_volume(
            values * mask,
            coordinate_system=image.coordinate_system,
            sampler=smoothing_sampler,
        )
        .sample()
        .generate_values()
    )
    smoothed_support = (
        samplable_volume(
            mask.to(image.dtype),
            coordinate_system=image.coordinate_system,
            sampler=smoothing_sampler,
        )
        .sample()
        .generate_values()
    )
    return samplable_volume(
        smoothed_values / (smoothed_support + 1e-6),
        coordinate_system=image.coordinate_system,
        mask=mask,
        sampler=LinearInterpolator(limit_direction=LimitDirection.average()),
    )


def inner_grid_coordinates(image):
    """return centered coordinates with one boundary voxel removed per side."""
    return image.coordinate_system.reformat(
        reference=Center(),
        spatial_shape=OriginalShape() - 2,
    )


def resample_mapping(image, coordinates):
    """linearly resample a mapping and its validity mask to coordinates."""
    values, mask = mapping_values_and_mask(image)
    image = samplable_volume(
        values,
        coordinate_system=image.coordinate_system,
        mask=mask,
        sampler=LinearInterpolator(limit_direction=LimitDirection.average()),
    )
    values, mask = image.sample_to(coordinates).generate()
    return samplable_volume(
        values,
        mask=mask,
        coordinate_system=coordinates,
    )


def resample_with_derivative_magnitude(image, coordinates):
    """resample values and their spatial derivative magnitude to coordinates."""
    derivatives = stack_mappable_tensors(
        *(
            image.modify_sampler(
                sampler=LinearInterpolator().derivative(spatial_dim=spatial_dim)
            ).sample_to(coordinates)
            for spatial_dim in range(3)
        ),
        channel_index=0,
    )
    derivative_magnitude = derivatives.generate_values().square().sum(dim=1).sqrt()
    values, mask = image.sample_to(coordinates).generate()
    return samplable_volume(
        cat([values, derivative_magnitude], dim=1),
        coordinate_system=coordinates,
        mask=combine_optional_masks(mask, derivatives.generate_mask()[:, 0]),
    )
