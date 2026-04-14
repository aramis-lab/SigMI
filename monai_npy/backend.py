"""
ScipyLazyBackend: context manager that replaces MONAI's ``resample()`` (the
function called at the end of ``apply_pending``) with a scipy-based version.

The scipy version calls ``scipy.ndimage.affine_transform`` directly on the
underlying numpy array of the input MetaTensor.  When that tensor is backed by
a numpy memmap (as produced by NpyPersistentDataset), the OS page-fault
mechanism ensures that only the voxels actually needed for the output patch are
read from disk.

Key design choices:
  - order=1 (linear interpolation) with prefilter=False: avoids scipy's
    spline-prefilter step that would read the entire input volume.
  - mode="nearest" border handling: matches MONAI's "border" padding default.
  - Falls back to MONAI's original resample() for non-affine inputs
    (e.g. displacement fields) and for the simple crop/pad fast path.
  - The math: MONAI's cumulative_xform (passed into resample()) is already the
    pull mapping from output-voxel indices to input-voxel indices, i.e. exactly
    what scipy expects.  Concretely, for output voxel o:
        input_coord = xform[:ndim, :ndim] @ o + xform[:ndim, -1]
    This is derived in spatial_resample as xform = solve(src_affine, dst_affine),
    which equals inv(src) @ dst — the pull map.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Callable

import monai.transforms.lazy.functional as _lazy_functional
import numpy as np
import scipy.ndimage
import torch
from monai.data import MetaTensor
from monai.data.utils import AFFINE_TOL
from monai.utils import LazyAttr, convert_to_numpy

from monai_npy._affine import matrix_to_scipy

__all__ = ["ScipyLazyBackend", "scipy_resample"]

# maps MONAI string interp modes to scipy order
_MODE_TO_ORDER: dict[str, int] = {
    "bilinear": 1,
    "trilinear": 1,
    "nearest": 0,
    "area": 1,   # best approximation
    "bicubic": 3,
}

# maps MONAI padding modes to scipy modes (for affine_transform, not map_coordinates)
_PAD_TO_SCIPY: dict[str, str] = {
    "zeros": "constant",
    "border": "nearest",
    "reflection": "reflect",
}


def _to_numpy_array(data: torch.Tensor) -> np.ndarray:
    """
    Return a numpy view of data's underlying storage (zero-copy on CPU).

    For memmap-backed tensors (created via torch.from_numpy(memmap)) this
    returns the original memmap array, so scipy only pages in the needed voxels.
    """
    if isinstance(data, MetaTensor):
        t = data.as_tensor()
    else:
        t = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return t.detach().cpu().numpy()


def scipy_resample(
    data: torch.Tensor,
    matrix: torch.Tensor,
    kwargs: dict | None = None,
    *,
    _fallback_order: int = 1,
) -> torch.Tensor:
    """
    scipy-based replacement for ``monai.transforms.lazy.utils.resample``.

    Applies the composed affine transform (spacing + crop + flip + ...) in a
    single ``scipy.ndimage.affine_transform`` call per channel, operating
    directly on the numpy array underlying the input tensor (memmap-friendly).

    Falls back to the original MONAI resample for:
      - non-affine (DDF) transforms
      - simple flip/permute/crop cases that don't need interpolation (handled
        via the original fast path to stay consistent with MONAI numerics)

    Args:
        data: input MetaTensor (channel-first, any spatial rank).
        matrix: (ndim+1, ndim+1) cumulative affine transform as produced by
            ``apply_pending``.  This is the *pull* map: output voxel → input voxel.
        kwargs: same as ``monai.transforms.lazy.utils.resample``.

    Returns:
        float32 MetaTensor with the resampled data and updated affine.
    """
    from monai.transforms.lazy.utils import (
        Affine,
        requires_interp,
        resample as _original_resample,
    )

    kwargs = kwargs or {}

    # fall back for non-affine (DDF) transforms
    if not Affine.is_affine_shaped(matrix):
        return _original_resample(data, matrix, kwargs)

    matrix_np = convert_to_numpy(matrix, wrap_sequence=True).astype(np.float64)
    ndim = len(matrix_np) - 1

    # for simple flip/permute/crop (no interpolation), keep MONAI's fast path:
    # it is numerically exact and doesn't need the full volume either.
    if requires_interp(matrix_np, atol=kwargs.get("atol", AFFINE_TOL)) is not None:
        mode = kwargs.get(LazyAttr.RESAMPLE_MODE, "auto")
        align_corners = kwargs.get(LazyAttr.ALIGN_CORNERS, False)
        if mode == "auto" and not align_corners:
            return _original_resample(data, matrix, kwargs)

    # resolve output shape (spatial dims only, without channel)
    output_shape = kwargs.get(LazyAttr.SHAPE, None)
    if output_shape is None:
        if isinstance(data, MetaTensor):
            output_shape = data.peek_pending_shape()
        if output_shape is None:
            raise ValueError("scipy_resample: output shape not found in kwargs or pending ops")
    # infer actual spatial rank from the data tensor (may be 2D or 3D)
    spatial_rank = len(data.shape) - 1  # data is channel-first
    output_shape = tuple(int(s) for s in output_shape)[:spatial_rank]

    # resolve scipy interpolation order and padding mode
    interp_mode = kwargs.get(LazyAttr.INTERP_MODE, "bilinear")
    padding_mode = kwargs.get(LazyAttr.PADDING_MODE, "border")

    if isinstance(interp_mode, int):
        order = interp_mode
    else:
        order = _MODE_TO_ORDER.get(str(interp_mode), _fallback_order)

    scipy_pad = _PAD_TO_SCIPY.get(str(padding_mode), "nearest")
    cval = 0.0 if scipy_pad == "constant" else 0.0

    # scipy affine components: output_voxel → input_voxel
    # matrix_np is always (ndim+1)x(ndim+1) where ndim=3 (MONAI convention),
    # but the actual spatial rank of the data may be 2.  Slice to spatial_rank.
    scipy_matrix_np = matrix_np[:spatial_rank + 1, :spatial_rank + 1]
    scipy_mat, scipy_off = matrix_to_scipy(scipy_matrix_np)

    # get underlying numpy array (memmap if available)
    arr = _to_numpy_array(data)  # shape: (C, *spatial)
    n_channels = arr.shape[0]

    result_channels = []
    for c in range(n_channels):
        out_c = scipy.ndimage.affine_transform(
            arr[c],
            matrix=scipy_mat,
            offset=scipy_off,
            output_shape=output_shape,
            order=order,
            mode=scipy_pad,
            cval=cval,
            prefilter=(order > 1),  # prefilter=True needed for order>=2 accuracy,
                                    # but loads full volume; order=1 doesn't need it
        )
        result_channels.append(out_c)

    result_arr = np.stack(result_channels, axis=0).astype(np.float32)
    result_tensor = torch.from_numpy(result_arr.copy())  # copy: output is a fresh tensor, not memmap

    # compute updated affine: dst_affine = src_affine @ matrix (pull convention)
    # Use to_affine_nd to normalise dimensions (src_affine may be 3x3 for 2D data
    # while matrix is always 4x4 in MONAI's convention).
    if isinstance(data, MetaTensor):
        from monai.data import to_affine_nd
        init_affine_np = convert_to_numpy(
            to_affine_nd(ndim, data.affine), wrap_sequence=True
        ).astype(np.float64)
        dst_affine_np = init_affine_np @ matrix_np
        dst_affine = torch.tensor(dst_affine_np, dtype=torch.float64)
        out = MetaTensor(result_tensor, affine=dst_affine)
        out.applied_operations = list(data.applied_operations)
        return out

    return result_tensor


class ScipyLazyBackend:
    """
    Context manager that installs ``scipy_resample`` as the backend for all
    MONAI lazy transform materialization within the ``with`` block.

    Usage::

        dataset = NpyPersistentDataset(...)
        with ScipyLazyBackend(interp_order=0):
            batch = collate_fn([dataset[i] for i in batch_indices])

    Args:
        interp_order: scipy interpolation order used as fallback when the
            transform's own interp mode is not found in ``_MODE_TO_ORDER``.
            0 = nearest-neighbour (faster, no prefilter); 1 = linear (default).

    Thread safety: modifies a module-level function in
    ``monai.transforms.lazy.functional``; do not use concurrently from multiple
    threads with different backends.
    """

    def __init__(self, interp_order: int = 1) -> None:
        self.interp_order = interp_order
        _order = interp_order

        def _bound(data, matrix, kwargs=None):
            return scipy_resample(data, matrix, kwargs, _fallback_order=_order)

        self._bound_resample = _bound

    def __enter__(self) -> "ScipyLazyBackend":
        self._original = _lazy_functional.resample
        _lazy_functional.resample = self._bound_resample
        return self

    def __exit__(self, *_) -> None:
        _lazy_functional.resample = self._original


@contextmanager
def scipy_lazy_backend(interp_order: int = 1):
    """Functional alias for ``ScipyLazyBackend`` as a context manager."""
    with ScipyLazyBackend(interp_order=interp_order):
        yield
