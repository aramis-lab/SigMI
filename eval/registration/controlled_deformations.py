import numpy as np
import torch
import monai.transforms.lazy.functional as lazy_functional
from composable_mapping import CoordinateSystem, DataFormat, samplable_volume
from monai.transforms import Affined, SpatialCropd

from eval.registration.locor_upstream.regularization import BendingEnergy
from monai_npy.nonlinear import (
    BSplineFreeFormDeformationd,
    evaluate_bspline_displacement,
)

SINGLE_CONTROL_GRID_SHAPE = (5, 5, 5)


AXIS_NAMES = ("x", "y", "z")


def axis_index(axis_name, rng):
    """resolve one configured anatomical tensor axis for a whole curve."""
    assert axis_name in (*AXIS_NAMES, "random"), (
        "deformation axis must be x, y, z, or random"
    )
    if axis_name == "random":
        return int(rng.integers(0, 3))
    return AXIS_NAMES.index(axis_name)


def direction_sign(direction, rng):
    """resolve one fixed sign for a whole deformation curve."""
    assert direction in ("positive", "negative", "random"), (
        "deformation direction must be positive, negative, or random"
    )
    if direction == "positive":
        return 1.0
    if direction == "negative":
        return -1.0
    return 1.0 if int(rng.integers(0, 2)) == 1 else -1.0


def sample_control_point_directions(control_grid_shape, rng):
    """sample a zero-translation direction field with unit rms magnitude."""
    directions = rng.normal(size=(3, *control_grid_shape)).astype(np.float32)
    directions -= directions.mean(axis=(1, 2, 3), keepdims=True)
    vector_magnitudes = np.sqrt(np.square(directions).sum(axis=0))
    rms_magnitude = float(np.sqrt(np.square(vector_magnitudes).mean()))
    directions /= rms_magnitude
    return directions


def sample_single_control_point_directions(rng):
    """sample one active midpoint vector on the fixed 5x5x5 grid."""
    direction = rng.normal(size=3).astype(np.float32)
    direction /= np.linalg.norm(direction)
    directions = np.zeros((3, *SINGLE_CONTROL_GRID_SHAPE), dtype=np.float32)
    directions[:, 2, 2, 2] = direction
    return directions


def dense_bspline_displacement(control_points, spatial_shape, device):
    """interpolate coarse control-point displacements onto the patch grid."""
    coordinates = np.meshgrid(
        *[np.arange(size, dtype=np.float32) for size in spatial_shape],
        indexing="ij",
    )
    coordinates = np.stack(coordinates, axis=0)
    displacement = evaluate_bspline_displacement(
        control_points=control_points,
        spatial_shape=spatial_shape,
        coords=coordinates,
    )
    return torch.from_numpy(displacement).to(device=device)


def _lazy_crop(volume, crop_start, patch_size):
    crop_end = [
        int(start) + int(size)
        for start, size in zip(crop_start, patch_size)
    ]
    return SpatialCropd(
        keys=["image"],
        roi_start=[int(v) for v in crop_start],
        roi_end=crop_end,
        lazy=True,
    )({"image": volume})


def materialize_lazy_patch(
    volume,
    crop_start,
    patch_size,
    deformation_type,
    deformation_parameters,
    interpolation_mode,
    padding_mode,
):
    """compose crop and deformation lazily, then sample once from the volume."""
    sample = _lazy_crop(
        volume=volume,
        crop_start=crop_start,
        patch_size=patch_size,
    )
    if deformation_type == "identity":
        pass
    elif deformation_type == "translation":
        sample = Affined(
            keys=["image"],
            translate_params=deformation_parameters,
            mode=interpolation_mode,
            padding_mode=padding_mode,
            lazy=True,
        )(sample)
    elif deformation_type == "rotation":
        sample = Affined(
            keys=["image"],
            rotate_params=deformation_parameters,
            mode=interpolation_mode,
            padding_mode=padding_mode,
            lazy=True,
        )(sample)
    elif deformation_type in ("nonlinear", "nonlinear_single"):
        sample = BSplineFreeFormDeformationd(
            keys=["image"],
            control_points=deformation_parameters,
            mode=interpolation_mode,
            padding_mode=padding_mode,
            lazy=True,
        )(sample)
    else:
        raise ValueError(f"Unsupported controlled deformation: {deformation_type}")
    patch, _ = lazy_functional.apply_pending(sample["image"])
    patch = patch.as_tensor().float().contiguous()
    assert tuple(int(v) for v in patch.shape[1:]) == tuple(
        int(v) for v in patch_size
    ), "lazy controlled deformation must materialize the configured patch size"
    return patch


def locor_bending_energy(displacement, spacing_xyz):
    """compute LoCoR's bending-energy regularizer on a dense deformation."""
    assert displacement.ndim == 4 and displacement.shape[0] == 3, (
        "bending energy expects displacement shaped (3,x,y,z)"
    )
    assert len(spacing_xyz) == 3, "bending energy spacing must be xyz"
    with torch.inference_mode(False):
        values = displacement.detach().clone().unsqueeze(0).contiguous()
        coordinate_system = CoordinateSystem.voxel(
            spatial_shape=tuple(int(v) for v in values.shape[2:]),
            voxel_size=[float(v) for v in spacing_xyz],
            dtype=values.dtype,
            device=values.device,
        )
        deformation = samplable_volume(
            values,
            coordinate_system=coordinate_system,
            data_format=DataFormat.voxel_displacements(),
        )
        return BendingEnergy()(deformation)
