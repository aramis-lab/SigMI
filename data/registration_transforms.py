from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F


def _load_native_nifti(path):
    image = nib.load(Path(path))
    array = image.get_fdata(dtype=np.float32)
    tensor = torch.from_numpy(array).permute(2, 1, 0)[None, None]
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


def load_native_nifti_mask(path, mask_format):
    """load one native nifti as the configured binary foreground mask."""
    tensor, _, _ = _load_native_nifti(path)
    if mask_format == "nonzero_labelmap":
        return tensor != 0
    if mask_format == "nonzero_intensity":
        return tensor > 0
    raise ValueError(f"Unsupported registration mask format: {mask_format}")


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
    """make a normalized xyz grid for torch grid_sample."""
    d, h, w = (int(v) for v in spatial_size)
    z = torch.linspace(-1.0, 1.0, d, device=device, dtype=dtype)
    y = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
    x = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return torch.stack([xx, yy, zz], dim=-1)


def affine_grid_from_matrix(affine, spatial_size):
    grid = base_grid(spatial_size, device=affine.device, dtype=affine.dtype)
    flat_xyz = grid.reshape(-1, 3)
    flat = torch.cat([flat_xyz, torch.ones_like(flat_xyz[:, :1])], dim=1)
    warped = flat @ affine.t()
    return warped[:, :3].reshape(*grid.shape)


def upsample_displacement(control_displacement, spatial_size):
    """upsample a coarse xyz displacement field to the image grid."""
    if control_displacement is None:
        return None
    disp = torch.as_tensor(control_displacement, dtype=torch.float32)
    assert disp.ndim == 4 and disp.shape[-1] == 3, "displacement must be (d,h,w,3)"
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
        grid[None],
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def transform_points(points, affine):
    points = torch.as_tensor(points, dtype=affine.dtype, device=affine.device)
    flat = torch.cat([points, torch.ones_like(points[:, :1])], dim=1)
    transformed = flat @ affine.t()
    return transformed[:, :3]


def tre_mm(estimated_points, target_points, spacing_xyz, spatial_size):
    estimated_points = torch.as_tensor(estimated_points, dtype=torch.float32)
    target_points = torch.as_tensor(target_points, dtype=torch.float32)
    spacing_xyz = torch.as_tensor(spacing_xyz, dtype=torch.float32)
    d, h, w = (float(v) for v in spatial_size)
    half_fov_xyz = torch.tensor(
        [(w - 1.0) / 2.0, (h - 1.0) / 2.0, (d - 1.0) / 2.0],
        dtype=torch.float32,
    )
    delta_vox = (estimated_points - target_points) * half_fov_xyz
    return torch.linalg.vector_norm(delta_vox * spacing_xyz, dim=1)
