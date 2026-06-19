from __future__ import annotations

import copy
from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import scipy.ndimage
import torch
from monai.data import MetaTensor
from monai.transforms import LazyTransform, MapTransform
from monai.utils import LazyAttr, TraceKeys, ensure_tuple_rep

NONLINEAR_KIND_KEY = "monai_npy_nonlinear_kind"
BSPLINE_FFD_KIND = "bspline_ffd"


def _as_control_points(control_points) -> np.ndarray:
    control_points = np.asarray(control_points, dtype=np.float32)
    assert control_points.ndim == 4, (
        "B-spline control points must have shape (3, D, H, W)"
    )
    assert control_points.shape[0] == 3, (
        f"B-spline control points must have three displacement channels, got "
        f"{control_points.shape[0]}"
    )
    assert all(size >= 4 for size in control_points.shape[1:]), (
        "cubic B-spline interpolation requires at least four control points per axis"
    )
    return control_points


def _copy_metatensor(value: MetaTensor) -> MetaTensor:
    copied = MetaTensor(value.as_tensor(), affine=value.affine)
    copied.meta = copy.copy(value.meta)
    copied.applied_operations = list(value.applied_operations)
    for operation in value.pending_operations:
        copied.push_pending_operation(copy.copy(operation))
    return copied


def _identity_affine(spatial_rank: int) -> torch.Tensor:
    return torch.eye(spatial_rank + 1, dtype=torch.float64)


def pending_bspline_operation(
    spatial_shape: Sequence[int],
    control_points: np.ndarray,
    mode: str | int,
    padding_mode: str,
) -> dict:
    spatial_shape = tuple(int(v) for v in spatial_shape)
    control_points = _as_control_points(control_points)
    return {
        TraceKeys.CLASS_NAME: "BSplineFreeFormDeformationd",
        TraceKeys.TRACING: True,
        TraceKeys.LAZY: True,
        TraceKeys.ORIG_SIZE: spatial_shape,
        LazyAttr.SHAPE: spatial_shape,
        LazyAttr.AFFINE: _identity_affine(len(spatial_shape)),
        LazyAttr.INTERP_MODE: mode,
        LazyAttr.PADDING_MODE: padding_mode,
        TraceKeys.EXTRA_INFO: {
            NONLINEAR_KIND_KEY: BSPLINE_FFD_KIND,
            "control_points": control_points,
            "spatial_shape": spatial_shape,
            "mode": mode,
            "padding_mode": padding_mode,
        },
    }


def has_pending_nonlinear(pending: list | None) -> bool:
    if pending is None:
        return False
    return any(pending_operation_info(operation) is not None for operation in pending)


def pending_operation_info(operation: dict | object) -> dict | None:
    if not isinstance(operation, dict):
        return None
    extra_info = operation.get(TraceKeys.EXTRA_INFO, None)
    if not isinstance(extra_info, dict):
        return None
    if extra_info.get(NONLINEAR_KIND_KEY, None) != BSPLINE_FFD_KIND:
        return None
    return extra_info


def evaluate_bspline_displacement(
    control_points: np.ndarray,
    spatial_shape: Sequence[int],
    coords: np.ndarray,
) -> np.ndarray:
    """
    interpolate coarse control-point displacements at voxel coordinates.
    coords are in the output voxel space where the FFD is defined.
    """
    control_points = _as_control_points(control_points)
    spatial_shape = tuple(int(v) for v in spatial_shape)
    assert coords.shape[0] == 3, f"expected coords with leading size 3, got {coords.shape}"
    assert len(spatial_shape) == 3, f"B-spline FFD expects 3D shapes, got {spatial_shape}"

    control_coords = []
    for axis, axis_size in enumerate(spatial_shape):
        denom = max(axis_size - 1, 1)
        scale = (control_points.shape[axis + 1] - 1) / denom
        control_coords.append(coords[axis] * scale)

    return np.stack(
        [
            scipy.ndimage.map_coordinates(
                control_points[axis],
                control_coords,
                order=3,
                mode="nearest",
                prefilter=True,
            )
            for axis in range(3)
        ],
        axis=0,
    ).astype(np.float32)


def resample_with_bspline(
    img: torch.Tensor,
    control_points: np.ndarray,
    spatial_shape: Sequence[int] | None = None,
    mode: str | int = "bilinear",
    padding_mode: str = "border",
) -> torch.Tensor:
    """
    eager reference path for one B-spline FFD.
    the lazy backend uses the same coordinate convention before adding affine fusion.
    """
    spatial_shape = (
        tuple(int(v) for v in img.shape[1:])
        if spatial_shape is None
        else tuple(int(v) for v in spatial_shape)
    )
    coords = np.meshgrid(
        *[np.arange(size, dtype=np.float32) for size in spatial_shape],
        indexing="ij",
    )
    coords = np.stack(coords, axis=0)
    coords = coords + evaluate_bspline_displacement(
        control_points=control_points,
        spatial_shape=spatial_shape,
        coords=coords,
    )

    arr = img.as_tensor() if isinstance(img, MetaTensor) else img
    arr = arr.detach().cpu().numpy()
    order = 0 if str(mode) == "nearest" else 1 if not isinstance(mode, int) else mode
    scipy_mode = {
        "zeros": "constant",
        "border": "nearest",
        "reflection": "reflect",
    }.get(str(padding_mode), "nearest")
    cval = 0.0
    out = np.stack(
        [
            scipy.ndimage.map_coordinates(
                arr[channel],
                coords,
                order=order,
                mode=scipy_mode,
                cval=cval,
                prefilter=(order > 1),
            )
            for channel in range(arr.shape[0])
        ],
        axis=0,
    ).astype(np.float32)
    out_tensor = torch.from_numpy(out.copy())
    if isinstance(img, MetaTensor):
        return MetaTensor(out_tensor, affine=img.affine)
    return out_tensor


class BSplineFreeFormDeformationd(MapTransform, LazyTransform):
    def __init__(
        self,
        keys,
        control_points,
        mode: str | int = "bilinear",
        padding_mode: str = "border",
        allow_missing_keys: bool = False,
        lazy: bool = False,
    ):
        """
        apply one cubic B-spline free-form deformation to dictionary images.
        control points are voxel displacements with shape (3, D, H, W).
        """
        MapTransform.__init__(self, keys, allow_missing_keys)
        LazyTransform.__init__(self, lazy=lazy)
        self.control_points = _as_control_points(control_points)
        self.mode = ensure_tuple_rep(mode, len(self.keys))
        self.padding_mode = ensure_tuple_rep(padding_mode, len(self.keys))

    def _apply_one(self, value, control_points, mode, padding_mode, lazy):
        assert isinstance(value, MetaTensor), "B-spline FFD expects MetaTensor inputs"
        spatial_shape = tuple(int(v) for v in value.peek_pending_shape())
        assert len(spatial_shape) == 3, f"B-spline FFD expects 3D inputs, got {spatial_shape}"
        if lazy:
            out = _copy_metatensor(value)
            out.push_pending_operation(
                pending_bspline_operation(
                    spatial_shape=spatial_shape,
                    control_points=control_points,
                    mode=mode,
                    padding_mode=padding_mode,
                )
            )
            return out
        return resample_with_bspline(
            value,
            control_points=control_points,
            spatial_shape=spatial_shape,
            mode=mode,
            padding_mode=padding_mode,
        )

    def __call__(self, data: Mapping[Hashable, torch.Tensor], lazy=None):
        d = dict(data)
        lazy_ = self.lazy if lazy is None else lazy
        for key, mode, padding_mode in self.key_iterator(
            d, self.mode, self.padding_mode
        ):
            d[key] = self._apply_one(
                d[key],
                control_points=self.control_points,
                mode=mode,
                padding_mode=padding_mode,
                lazy=lazy_,
            )
        return d
