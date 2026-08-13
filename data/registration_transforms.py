from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F


def _load_native_nifti(path):
    image = nib.load(Path(path))
    array = image.get_fdata(dtype=np.float32)
    tensor = torch.from_numpy(array)[None, None]
    spacing = image.header.get_zooms()[:3]
    spacing_xyz = torch.tensor(
        [float(spacing[0]), float(spacing[1]), float(spacing[2])],
        dtype=torch.float32,
    )
    nifti_affine = torch.from_numpy(np.asarray(image.affine, dtype=np.float64))
    return tensor, spacing_xyz, nifti_affine


def load_native_nifti_tensor(path):
    """load one 3d nifti at native voxel shape with training-style intensity scale."""
    tensor, spacing_xyz, nifti_affine = _load_native_nifti(path)
    return _scale_to_unit_range(tensor).float(), spacing_xyz, nifti_affine


def load_native_nifti_tensor_raw(path):
    """load one 3d nifti without metric-specific intensity preprocessing."""
    tensor, spacing_xyz, nifti_affine = _load_native_nifti(path)
    return tensor.float(), spacing_xyz, nifti_affine


def load_native_label_map(path):
    """load one native label map without changing its integer labels."""
    tensor, _, _ = _load_native_nifti(path)
    assert torch.equal(tensor, tensor.round()), (
        f"label map contains non-integer values: {path}"
    )
    return tensor.to(torch.int16)


def load_foreground_mask(path):
    """load one canonical foreground-mask nifti at native voxel shape."""
    tensor, _, _ = _load_native_nifti(path)
    return tensor.bool()


def _scale_to_unit_range(tensor):
    tensor = tensor.float()
    image_min = tensor.amin()
    image_max = tensor.amax()
    assert image_max > image_min, "registration images must have non-constant intensity"
    return (tensor - image_min) / (image_max - image_min)


def identity_affine(device=None, dtype=torch.float32):
    affine = torch.eye(4, device=device, dtype=dtype)
    return affine


def base_grid(spatial_size, device, dtype):
    """make a normalized xyz grid on an xyz tensor lattice."""
    x_size, y_size, z_size = (int(v) for v in spatial_size)
    x = torch.linspace(-1.0, 1.0, x_size, device=device, dtype=dtype)
    y = torch.linspace(-1.0, 1.0, y_size, device=device, dtype=dtype)
    z = torch.linspace(-1.0, 1.0, z_size, device=device, dtype=dtype)
    xx, yy, zz = torch.meshgrid(x, y, z, indexing="ij")
    return torch.stack([xx, yy, zz], dim=-1)


def _xyz_to_grid_sample_coordinates(grid_xyz):
    """order xyz coordinates as width, height, depth for grid_sample."""
    return grid_xyz.flip(-1)


def affine_grid_from_matrix(affine, spatial_size):
    grid = base_grid(spatial_size, device=affine.device, dtype=affine.dtype)
    flat_xyz = grid.reshape(-1, 3)
    flat = torch.cat([flat_xyz, torch.ones_like(flat_xyz[:, :1])], dim=1)
    warped = flat @ affine.t()
    return warped[:, :3].reshape(*grid.shape)


def affine_to_voxel_displacement(affine, spatial_size):
    """convert a normalized sampling affine to fixed-grid xyz voxel offsets."""
    affine_grid = affine_grid_from_matrix(affine, spatial_size)
    identity_grid = base_grid(
        spatial_size,
        device=affine.device,
        dtype=affine.dtype,
    )
    normalized_displacement = affine_grid - identity_grid
    x_size, y_size, z_size = (int(value) for value in spatial_size)
    half_fov_xyz = normalized_displacement.new_tensor(
        [
            (x_size - 1.0) / 2.0,
            (y_size - 1.0) / 2.0,
            (z_size - 1.0) / 2.0,
        ]
    )
    displacement_xyz = normalized_displacement * half_fov_xyz
    return displacement_xyz.permute(3, 0, 1, 2).contiguous()


def transform_points_with_voxel_displacement(points, displacement):
    """apply a fixed-grid voxel displacement field to normalized xyz points."""
    assert displacement.ndim == 4 and displacement.shape[0] == 3, (
        "registration displacement must be shaped (3,x,y,z)"
    )
    points = torch.as_tensor(points, dtype=displacement.dtype)
    point_grid = _xyz_to_grid_sample_coordinates(points).view(1, -1, 1, 1, 3)
    sampled_voxel_displacement = F.grid_sample(
        displacement[None],
        point_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, :, :, 0, 0].t()
    spatial_xyz = displacement.new_tensor(displacement.shape[1:])
    half_fov_xyz = (spatial_xyz - 1.0) / 2.0
    return points + sampled_voxel_displacement / half_fov_xyz


def upsample_displacement(control_displacement, spatial_size):
    """upsample a coarse xyz displacement field to the image grid."""
    if control_displacement is None:
        return None
    disp = torch.as_tensor(control_displacement, dtype=torch.float32)
    assert disp.ndim == 4 and disp.shape[-1] == 3, "displacement must be (x,y,z,3)"
    disp = disp.permute(3, 0, 1, 2)[None]
    disp = F.interpolate(
        disp,
        size=tuple(int(v) for v in spatial_size),
        mode="trilinear",
        align_corners=True,
    )
    return disp[0].permute(1, 2, 3, 0)


def compose_grid(affine, spatial_size, displacement=None):
    grid = affine_grid_from_matrix(affine, spatial_size)
    if displacement is not None:
        grid = grid + displacement.to(device=grid.device, dtype=grid.dtype)
    return grid.clamp(-1.25, 1.25)


def warp_image(image, affine, displacement=None):
    spatial_size = image.shape[2:]
    grid = compose_grid(
        affine=affine.to(device=image.device, dtype=image.dtype),
        spatial_size=spatial_size,
        displacement=displacement,
    )
    return F.grid_sample(
        image,
        _xyz_to_grid_sample_coordinates(grid)[None],
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def warp_label_map_with_voxel_displacement(label_map, displacement):
    """warp an integer label map with an evaluator-style xyz voxel field."""
    assert label_map.ndim == 5 and label_map.shape[:2] == (1, 1), (
        "registration label maps must be shaped (1,1,x,y,z)"
    )
    assert displacement.ndim == 4 and displacement.shape[0] == 3, (
        "registration displacement must be shaped (3,x,y,z)"
    )
    expected_shape = tuple(int(value) for value in label_map.shape[2:])
    assert tuple(displacement.shape[1:]) == expected_shape, (
        "registration displacement must match the label-map grid"
    )
    spatial_size = label_map.shape[2:]
    grid = base_grid(
        spatial_size,
        device=displacement.device,
        dtype=displacement.dtype,
    )
    half_fov_xyz = displacement.new_tensor(
        [
            (spatial_size[0] - 1.0) / 2.0,
            (spatial_size[1] - 1.0) / 2.0,
            (spatial_size[2] - 1.0) / 2.0,
        ]
    )
    assert torch.all(half_fov_xyz > 0), (
        "registration label-map dimensions must all exceed one voxel"
    )
    displacement_xyz = displacement.permute(1, 2, 3, 0)
    grid = grid + displacement_xyz / half_fov_xyz
    warped = F.grid_sample(
        label_map.to(device=grid.device, dtype=grid.dtype),
        _xyz_to_grid_sample_coordinates(grid)[None],
        mode="nearest",
        padding_mode="zeros",
        align_corners=True,
    )
    return warped.to(dtype=label_map.dtype)


def compose_voxel_displacement_with_header_affines(
    displacement,
    fixed_nifti_affine,
    moving_nifti_affine,
):
    """compose a fixed-grid warp with fixed and moving header geometry."""
    assert displacement.ndim == 4 and displacement.shape[0] == 3
    fixed_nifti_affine = fixed_nifti_affine.to(
        device=displacement.device,
        dtype=displacement.dtype,
    )
    moving_nifti_affine = moving_nifti_affine.to(
        device=displacement.device,
        dtype=displacement.dtype,
    )
    voxel_axes = [
        torch.arange(size, device=displacement.device, dtype=displacement.dtype)
        for size in displacement.shape[1:]
    ]
    identity_voxels = torch.stack(
        torch.meshgrid(*voxel_axes, indexing="ij"),
        dim=-1,
    )
    deformed_fixed_voxels = identity_voxels + displacement.permute(1, 2, 3, 0)
    homogeneous = torch.cat(
        [
            deformed_fixed_voxels,
            torch.ones_like(deformed_fixed_voxels[..., :1]),
        ],
        dim=-1,
    )
    fixed_world = homogeneous @ fixed_nifti_affine.T
    moving_voxels = fixed_world @ torch.linalg.inv(moving_nifti_affine).T
    return (
        moving_voxels[..., :3] - identity_voxels
    ).permute(3, 0, 1, 2).contiguous()


def transform_points(points, affine):
    points = torch.as_tensor(points, dtype=affine.dtype, device=affine.device)
    flat = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    transformed = flat @ affine.t()
    return transformed[:, :3]


def tre_mm(estimated_points, target_points, spacing_xyz, spatial_size):
    estimated_points = torch.as_tensor(estimated_points, dtype=torch.float32)
    target_points = torch.as_tensor(target_points, dtype=torch.float32)
    spacing_xyz = torch.as_tensor(spacing_xyz, dtype=torch.float32)
    x_size, y_size, z_size = (float(v) for v in spatial_size)
    half_fov_xyz = torch.tensor(
        [
            (x_size - 1.0) / 2.0,
            (y_size - 1.0) / 2.0,
            (z_size - 1.0) / 2.0,
        ],
        dtype=torch.float32,
    )
    delta_vox = (estimated_points - target_points) * half_fov_xyz
    return torch.linalg.vector_norm(delta_vox * spacing_xyz, dim=1)
