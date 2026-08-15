from composable_mapping import (
    Center,
    CoordinateSystem,
    DataFormat,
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


def axis_aligned_nifti_affine(spacing_xyz):
    """make an origin-zero axis-aligned voxel-to-world affine."""
    assert len(spacing_xyz) == 3
    affine = torch.eye(4, dtype=torch.float64)
    affine[:3, :3] = torch.diag(
        torch.tensor([float(value) for value in spacing_xyz], dtype=torch.float64)
    )
    return affine


def tensor_to_mapping(image, mask, nifti_affine):
    """wrap one project-format tensor in the canonical registration mapping."""
    assert image.ndim == 5 and image.shape[0] == 1
    assert isinstance(nifti_affine, torch.Tensor)
    assert nifti_affine.shape == (4, 4)
    assert nifti_affine.device.type == "cpu"
    if mask is None:
        mask = torch.ones(
            (1, 1, *image.shape[2:]),
            device=image.device,
            dtype=torch.bool,
        )
    assert mask.shape == (image.shape[0], 1, *image.shape[2:])
    coordinate_system = CoordinateSystem.from_affine_matrix(
        spatial_shape=tuple(int(value) for value in image.shape[2:]),
        affine_matrix=nifti_affine.to(dtype=image.dtype),
        device=image.device,
    )
    return samplable_volume(
        image,
        mask=mask.bool(),
        coordinate_system=coordinate_system,
    )


def registration_sample_mapping(sample, role, device, use_masks):
    """wrap one raw registration sample image as the canonical mapping."""
    assert role in ("fixed", "moving")
    device = torch.device(device)
    image = sample[role].to(device=device, dtype=torch.float32)
    mask = sample[f"{role}_mask"] if use_masks else None
    if mask is not None:
        mask = mask.to(device=device, dtype=torch.bool)
    return tensor_to_mapping(
        image=image,
        mask=mask,
        nifti_affine=sample[f"{role}_nifti_affine"],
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


def moving_voxel_displacement(deformation_to_moving, moving):
    """express a world deformation as fixed-to-moving voxel offsets."""
    moving_voxel_coordinates = (
        moving.coordinate_system.to_voxel_coordinates @ deformation_to_moving
    )
    absolute_moving_voxels = moving_voxel_coordinates.sample(
        data_format=DataFormat.world_coordinates()
    ).generate_values()
    fixed_voxels = deformation_to_moving.coordinate_system.voxel_grid.generate_values()
    return absolute_moving_voxels - fixed_voxels


def select_mapping_channels(values, channel_mode):
    """select mapping channels using an explicit metric policy."""
    if channel_mode == "first":
        return values[:, :1]
    assert channel_mode == "all", "metric channel_mode must be 'first' or 'all'"
    return values


def sample_image_pair_and_masks(fixed, warped_moving, channel_mode):
    """sample a pair and retain both masks plus their intersection."""
    fixed_values, fixed_mask = mapping_values_and_mask(fixed)
    moving_values, moving_mask = warped_moving.sample_to(
        fixed.coordinate_system
    ).generate(
        generate_missing_mask=True,
        cast_mask=False,
    )
    assert moving_mask is not None
    fixed_mask = fixed_mask[:, :1].bool()
    moving_mask = moving_mask[:, :1].bool()
    valid_mask = fixed_mask & moving_mask
    return (
        select_mapping_channels(fixed_values, channel_mode),
        select_mapping_channels(moving_values, channel_mode),
        fixed_mask,
        moving_mask,
        valid_mask,
    )


def sample_image_pair_and_valid_mask(fixed, warped_moving, channel_mode):
    """sample selected image channels and their valid intersection."""
    fixed_values, moving_values, _, _, valid_mask = sample_image_pair_and_masks(
        fixed,
        warped_moving,
        channel_mode,
    )
    return fixed_values, moving_values, valid_mask.to(fixed_values.dtype)


def identity_mapping_filter(image):
    """return a mapping unchanged when a solver requests no filtering."""
    return image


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
    coordinate_system = image.coordinate_system.reformat(
        downsampling_factor=[factor] * 3,
        reference=Center(),
        spatial_shape=OriginalFOV(fitting_method="ceil"),
    )
    assert tuple(coordinate_system.spatial_shape) == tuple(pooled_values.shape[2:])
    return samplable_volume(
        pooled_values,
        mask=pooled_mask,
        coordinate_system=coordinate_system,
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


def inner_grid_coordinate_system(image):
    """return a centered grid with one boundary voxel removed per side."""
    return image.coordinate_system.reformat(
        reference=Center(),
        spatial_shape=OriginalShape() - 2,
    )


def resample_mapping(image, coordinate_system):
    """linearly resample a mapping and mask to a coordinate system."""
    values, mask = mapping_values_and_mask(image)
    image = samplable_volume(
        values,
        coordinate_system=image.coordinate_system,
        mask=mask,
        sampler=LinearInterpolator(limit_direction=LimitDirection.average()),
    )
    values, mask = image.sample_to(coordinate_system).generate()
    return samplable_volume(
        values,
        mask=mask,
        coordinate_system=coordinate_system,
    )


def resample_with_derivative_magnitude(image, coordinate_system):
    """resample values and derivative magnitude to a coordinate system."""
    derivatives = stack_mappable_tensors(
        *(
            image.modify_sampler(
                sampler=LinearInterpolator().derivative(spatial_dim=spatial_dim)
            ).sample_to(coordinate_system)
            for spatial_dim in range(3)
        ),
        channel_index=0,
    )
    derivative_magnitude = derivatives.generate_values().square().sum(dim=1).sqrt()
    values, mask = image.sample_to(coordinate_system).generate()
    return samplable_volume(
        cat([values, derivative_magnitude], dim=1),
        coordinate_system=coordinate_system,
        mask=combine_optional_masks(mask, derivatives.generate_mask()[:, 0]),
    )
