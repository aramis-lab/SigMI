"""
ScipyLazyBackend: context manager that replaces MONAI's ``resample()`` (the
function called at the end of ``apply_pending``) with a scipy-based version.

The scipy version calls ``scipy.ndimage.affine_transform`` directly on the
underlying numpy array of the input MetaTensor.

Partial-read optimisation (Lustre / network FS)
------------------------------------------------
Full medical volumes are 150–300 MB but each training step only uses a 32³
patch.  Reading the whole file just to extract that patch wastes 50–150× the
needed I/O.  On Lustre, mmap page-faults are especially costly: each 4 KB OS
page triggers a separate network RPC, turning one potential large sequential
read into tens of thousands of tiny ones.

The fix: at the moment of interpolation the pull affine and output shape are
both known, so we can compute the *exact bounding box* in source space that
the output patch requires.  For a C-contiguous [1, D, H, W] array the slab
[z₀:z₁, :, :] is a single contiguous byte range in the file — one ``read()``
call, one Lustre RPC.  We then sub-slice y and x in memory and pass the small
sub-array to scipy, adjusting the affine offset accordingly.

If ``mt.meta['_npy_path']`` is present (set by NpyPersistentDataset._load_sample
for eligible tensors), the partial-read path is taken.  For all other tensors
the original MONAI fallback is used.

Key design choices:
  - interpolation order is taken from MONAI's interp mode (e.g. bilinear,
      nearest) passed via LazyAttr.INTERP_MODE.
  - mode="nearest" border handling: matches MONAI's "border" padding default.
  - Falls back to MONAI's original resample() for non-affine inputs
    (e.g. displacement fields). For memmapped integer transforms, it first
    extracts the exact source box and then applies MONAI's exact flip/permute
    path to that patch-sized tensor, without interpolation.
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

import monai.transforms.lazy.functional as _lazy_functional
import numpy as np
import scipy.ndimage
import torch
from monai.data import MetaTensor, to_affine_nd
from monai.data.utils import AFFINE_TOL
from monai.transforms.lazy.utils import (
    Affine,
    affine_from_pending,
    requires_interp,
    resample as _monai_resample,
)
from monai.utils import LazyAttr, TraceKeys, convert_to_numpy

from monai_npy._affine import matrix_to_scipy
from monai_npy.nonlinear import (
    evaluate_bspline_displacement,
    has_pending_nonlinear,
    pending_operation_info,
)

__all__ = ["ScipyLazyBackend", "scipy_resample"]

# maps MONAI string interp modes to scipy order
_MODE_TO_ORDER: dict[str, int] = {
    "bilinear": 1,
    "trilinear": 1,
    "nearest": 0,
    "area": 1,  # best approximation
    "bicubic": 3,
}

# maps MONAI padding modes to scipy modes (for affine_transform, not map_coordinates)
_PAD_TO_SCIPY: dict[str, str] = {
    "zeros": "constant",
    "border": "nearest",
    "reflection": "reflect",
}


def _get_by_key_name(d: dict, key_name: str):
    for k, v in d.items():
        if k == key_name or str(k) == key_name:
            return v
    return None


def _infer_mode_from_pending(pending: list | None):
    if pending is None:
        return None
    for p in pending:
        if not isinstance(p, dict):
            continue
        extra = _get_by_key_name(p, "extra_info")
        if isinstance(extra, dict) and "mode" in extra:
            return extra["mode"]
    return None


def _compute_source_bbox(
    mat: np.ndarray,
    off: np.ndarray,
    output_shape: tuple,
    source_spatial_shape: tuple,
    padding: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the tight AABB in source voxel space covering every output voxel.

    Maps the 2ⁿ corners of the output box through the pull affine
    (source = mat @ output + off), takes the axis-aligned bounding box of
    the resulting parallelotope, pads by ``padding`` voxels for the
    interpolation kernel, and clamps to ``[0, source_spatial_shape]``.

    Args:
        mat: (ndim, ndim) linear part of the pull affine.
        off: (ndim,) translation part of the pull affine.
        output_shape: spatial output shape, e.g. (32, 32, 32).
        source_spatial_shape: spatial source shape (without channel), e.g. (D, H, W).
        padding: extra voxels added on each side for interpolation support.

    Returns:
        lo, hi — each a (ndim,) int array, lo inclusive, hi exclusive,
        clamped to [0, source_spatial_shape].
    """
    ndim = len(output_shape)
    # 2^ndim corners of the output box
    corners = np.array(list(np.ndindex(*(2,) * ndim)), dtype=np.float64)
    corners *= np.array([max(s - 1, 0) for s in output_shape], dtype=np.float64)
    # pull map: source = mat @ output_corner + off
    src_corners = corners @ mat.T + off  # (2^ndim, ndim)

    lo = np.floor(src_corners.min(axis=0)).astype(int) - padding
    hi = np.ceil(src_corners.max(axis=0)).astype(int) + padding + 1  # exclusive

    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array(source_spatial_shape, dtype=int))
    return lo, hi


def _compute_coords_bbox(
    coords: np.ndarray,
    source_spatial_shape: tuple,
    padding: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    return a source-space AABB around an arbitrary dense pull-coordinate map.
    nonlinear lazy chains use this for the same slab read path as affines.
    """
    flat = coords.reshape(coords.shape[0], -1)
    lo = np.floor(flat.min(axis=1)).astype(int) - padding
    hi = np.ceil(flat.max(axis=1)).astype(int) + padding + 1
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array(source_spatial_shape, dtype=int))
    assert np.all(lo < hi), f"empty nonlinear source bbox: lo={lo}, hi={hi}"
    return lo, hi


def _read_npy_slab(
    npy_path: str,
    header_size: int,
    source_shape: tuple,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Read a sub-volume from a C-contiguous [1, D, H, W] float32 .npy file using
    a single contiguous ``read()`` call covering the slab, then sub-slice y
    and x in memory.

    The slab [lo[0]:hi[0], :, :] is a contiguous byte range in the file
    (C-order, single channel), so it maps to exactly one Lustre RPC.
    The y and x sub-slices are applied in memory at negligible cost.

    Args:
        npy_path: path to the .npy file.
        header_size: byte offset where the raw array data begins
            (= file_size − array_nbytes, stored by _load_sample).
        source_shape: full array shape including channel, (1, D, H, W).
        lo: (3,) int array [z0, y0, x0], inclusive lower bound of the bbox.
        hi: (3,) int array [z1, y1, x1], exclusive upper bound of the bbox.

    Returns:
        sub   — float32 ndarray of shape [1, z1-z0, y1-y0, x1-x0], C-contiguous.
        origin — float64 array [z0, y0, x0], the bbox origin in source coordinates,
                 used to adjust the scipy affine offset.
    """
    _, _, H, W = source_shape
    z0, y0, x0 = int(lo[0]), int(lo[1]), int(lo[2])
    z1, y1, x1 = int(hi[0]), int(hi[1]), int(hi[2])

    bytes_per_z = H * W * np.dtype(np.float32).itemsize
    with open(npy_path, "rb") as f:
        f.seek(header_size + z0 * bytes_per_z)
        raw = f.read((z1 - z0) * bytes_per_z)

    slab = np.frombuffer(raw, dtype=np.float32).reshape(z1 - z0, H, W)
    # sub-slice y and x in memory; copy to make writable for scipy
    sub = slab[:, y0:y1, x0:x1].copy()
    return sub[np.newaxis], np.array([z0, y0, x0], dtype=np.float64)


def _read_npy_slab_cached(
    cache: dict[str, list[dict]],
    npy_path: str,
    header_size: int,
    source_shape: tuple,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    read a slab with per-context reuse for repeated patches.

    cache entries keep full z ranges for one file, so later requests contained
    in an existing range avoid another filesystem read and only slice in memory.
    """
    _, _, H, W = source_shape
    z0, y0, x0 = int(lo[0]), int(lo[1]), int(lo[2])
    z1, y1, x1 = int(hi[0]), int(hi[1]), int(hi[2])

    entries = cache.setdefault(npy_path, [])
    bytes_per_z = H * W * np.dtype(np.float32).itemsize

    def read_missing(missing_z0: int, missing_z1: int) -> np.ndarray:
        with open(npy_path, "rb") as f:
            f.seek(header_size + missing_z0 * bytes_per_z)
            raw = f.read((missing_z1 - missing_z0) * bytes_per_z)
        slab = np.frombuffer(raw, dtype=np.float32).reshape(
            missing_z1 - missing_z0, H, W
        )
        entries.append({"z0": missing_z0, "z1": missing_z1, "slab": slab})
        return slab

    parts = []
    cursor = z0
    while cursor < z1:
        containing = next(
            (
                entry
                for entry in entries
                if entry["z0"] <= cursor < entry["z1"]
            ),
            None,
        )
        if containing is not None:
            take_z1 = min(z1, containing["z1"])
            local_z0 = cursor - containing["z0"]
            local_z1 = take_z1 - containing["z0"]
            parts.append(containing["slab"][local_z0:local_z1])
            cursor = take_z1
        else:
            next_cached_z0 = min(
                [entry["z0"] for entry in entries if cursor < entry["z0"]] + [z1]
            )
            parts.append(read_missing(cursor, next_cached_z0))
            cursor = next_cached_z0

    slab = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
    sub = slab[:, y0:y1, x0:x1].copy()
    return sub[np.newaxis], np.array([z0, y0, x0], dtype=np.float64)


def _read_npy_full_cached(
    cache: dict[str, np.ndarray],
    npy_path: str,
    header_size: int,
    source_shape: tuple,
) -> np.ndarray:
    """read a whole cached npy tensor once in the current backend context."""
    cached = cache.get(npy_path)
    if cached is not None:
        return cached

    nbytes = int(np.prod(source_shape)) * np.dtype(np.float32).itemsize
    with open(npy_path, "rb") as f:
        f.seek(header_size)
        raw = f.read(nbytes)
    array = np.frombuffer(raw, dtype=np.float32).reshape(source_shape)
    cache[npy_path] = array
    return array


def _read_npy_bbox(
    data,
    npy_path,
    header_size,
    lo,
    hi,
    resolve_io,
    source_cache,
):
    """read one exact source box for an integer lazy transform chain."""
    assert np.all(lo < hi), f"empty integer-transform source bbox: lo={lo}, hi={hi}"
    cached_path = None
    if resolve_io == "slab":
        if source_cache is None:
            array, origin = _read_npy_slab(
                npy_path, int(header_size), data.shape, lo, hi
            )
        else:
            cached_path = npy_path
            array, origin = _read_npy_slab_cached(
                source_cache,
                npy_path,
                int(header_size),
                data.shape,
                lo,
                hi,
            )
    else:
        if resolve_io == "full":
            if source_cache is None:
                source = np.load(npy_path)
            else:
                cached_path = npy_path
                source = _read_npy_full_cached(
                    source_cache,
                    npy_path,
                    int(header_size),
                    data.shape,
                )
        else:
            source = _to_numpy_array(data)
        slices = tuple(slice(int(start), int(end)) for start, end in zip(lo, hi))
        array = source[(slice(None), *slices)].copy()
        origin = lo.astype(np.float64)
    return array, origin, cached_path


def _release_cached_source(source_cache, cache_counts, cached_path):
    """release a worker-local source array after its final planned patch."""
    if cached_path is None or cache_counts is None:
        return
    assert cached_path in cache_counts, f"missing cache count for {cached_path}"
    assert cache_counts[cached_path] > 0, f"cache count exhausted for {cached_path}"
    cache_counts[cached_path] -= 1
    if cache_counts[cached_path] == 0:
        del cache_counts[cached_path]
        del source_cache[cached_path]


def scipy_resample(
    data: torch.Tensor,
    matrix: torch.Tensor,
    kwargs: dict | None = None,
    resolve_io: str = "slab",
    slab_cache: dict[str, list[dict]] | None = None,
    cache_counts: dict[str, int] | None = None,
) -> torch.Tensor:
    """
    scipy-based replacement for ``monai.transforms.lazy.utils.resample``.

    Applies the composed affine transform (spacing + crop + flip + ...) in a
    single ``scipy.ndimage.affine_transform`` call per channel.

    When the input MetaTensor carries ``_npy_path`` / ``_npy_header_size`` in
    its meta, resolve_io controls whether we read the needed slab, the full
    tensor once per context, or fall back to mmap-backed tensor access.

    Non-affine transforms fall back to MONAI. Cache-backed integer crop, flip,
    and permutation chains read only their exact source box before using
    MONAI's no-interpolation path on that patch-sized tensor.

    Args:
        data: input MetaTensor (channel-first, any spatial rank).
        matrix: (ndim+1, ndim+1) cumulative affine transform as produced by
            ``apply_pending``.  This is the *pull* map: output voxel → input voxel.
        kwargs: same as ``monai.transforms.lazy.utils.resample``.

    Returns:
        float32 MetaTensor with the resampled data and updated affine.
    """
    kwargs = kwargs or {}
    assert resolve_io in {
        "mmap",
        "slab",
        "full",
    }, f"Unsupported resolve_io: {resolve_io}"

    # fall back for non-affine (DDF) transforms
    if not Affine.is_affine_shaped(matrix):
        return _monai_resample(data, matrix, kwargs)

    matrix_np = convert_to_numpy(matrix, wrap_sequence=True).astype(np.float64)
    ndim = len(matrix_np) - 1

    # resolve output shape (spatial dims only, without channel)
    output_shape = kwargs.get(LazyAttr.SHAPE, None)
    if output_shape is None:
        if isinstance(data, MetaTensor):
            output_shape = data.peek_pending_shape()
        if output_shape is None:
            raise ValueError(
                "scipy_resample: output shape not found in kwargs or pending ops"
            )
    # infer actual spatial rank from the data tensor (may be 2D or 3D)
    spatial_rank = len(data.shape) - 1  # data is channel-first
    output_shape = tuple(int(s) for s in output_shape)[:spatial_rank]

    # resolve scipy interpolation order and padding mode
    interp_mode = kwargs.get(LazyAttr.INTERP_MODE, None)
    if interp_mode is None:
        interp_mode = kwargs.get(LazyAttr.RESAMPLE_MODE, None)
    if interp_mode is None or interp_mode == "auto":
        interp_mode = "bilinear"
    padding_mode = kwargs.get(LazyAttr.PADDING_MODE, "border")
    if padding_mode is None:
        padding_mode = "border"
    if hasattr(padding_mode, "value"):
        padding_mode = padding_mode.value
    if str(padding_mode).endswith(".BORDER"):
        padding_mode = "border"
    if str(padding_mode).endswith(".ZEROS"):
        padding_mode = "zeros"
    if str(padding_mode).endswith(".REFLECTION"):
        padding_mode = "reflection"

    if isinstance(interp_mode, int):
        order = interp_mode
    else:
        order = _MODE_TO_ORDER.get(str(interp_mode))
        if order is None:
            raise ValueError(
                f"Unsupported interpolation mode for scipy_resample: {interp_mode}"
            )

    scipy_pad = _PAD_TO_SCIPY.get(str(padding_mode), "nearest")
    cval = 0.0 if scipy_pad == "constant" else 0.0

    # scipy affine components: output_voxel → input_voxel
    # matrix_np is always (ndim+1)x(ndim+1) where ndim=3 (MONAI convention),
    # but the actual spatial rank of the data may be 2.  Slice to spatial_rank.
    scipy_matrix_np = matrix_np[: spatial_rank + 1, : spatial_rank + 1]
    scipy_mat, scipy_off = matrix_to_scipy(scipy_matrix_np)

    npy_path = data.meta.get("_npy_path") if isinstance(data, MetaTensor) else None
    header_size = (
        data.meta.get("_npy_header_size")
        if isinstance(data, MetaTensor)
        else None
    )
    simple_axes = requires_interp(
        matrix_np,
        atol=kwargs.get("atol", AFFINE_TOL),
    )
    if simple_axes is not None:
        mode = kwargs.get(LazyAttr.RESAMPLE_MODE, "auto")
        align_corners = kwargs.get(LazyAttr.ALIGN_CORNERS, False)
        if mode == "auto" and not align_corners:
            if npy_path is None:
                return _monai_resample(data, matrix, kwargs)

            lo, hi = _compute_source_bbox(
                scipy_mat,
                scipy_off,
                output_shape,
                tuple(int(size) for size in data.shape[1:]),
                padding=0,
            )
            source_box, origin, cached_path = _read_npy_bbox(
                data=data,
                npy_path=npy_path,
                header_size=header_size,
                lo=lo,
                hi=hi,
                resolve_io=resolve_io,
                source_cache=slab_cache,
            )
            origin_affine = np.eye(spatial_rank + 1, dtype=np.float64)
            origin_affine[:spatial_rank, -1] = origin
            source_affine = convert_to_numpy(
                to_affine_nd(spatial_rank, data.affine),
                wrap_sequence=True,
            ).astype(np.float64)
            local_matrix = scipy_matrix_np.copy()
            local_matrix[:spatial_rank, -1] -= origin
            source_box_tensor = MetaTensor(
                torch.from_numpy(source_box),
                affine=torch.tensor(
                    source_affine @ origin_affine,
                    dtype=torch.float64,
                ),
            )
            source_box_tensor.applied_operations = list(data.applied_operations)
            result = _monai_resample(source_box_tensor, local_matrix, kwargs)
            _release_cached_source(slab_cache, cache_counts, cached_path)
            return result

    # ── Partial-read path ────────────────────────────────────────────────────
    # If the MetaTensor was loaded by NpyPersistentDataset with a [1,D,H,W]
    # C-contiguous layout, compute the source bounding box and read just the
    # needed slab (one contiguous Lustre RPC) instead of paging the full vol.
    cached_path = None
    if resolve_io == "slab" and npy_path is not None and spatial_rank == 3:
        src_spatial = tuple(int(s) for s in data.shape[1:])  # (D, H, W)
        lo, hi = _compute_source_bbox(scipy_mat, scipy_off, output_shape, src_spatial)
        if slab_cache is None:
            arr, origin = _read_npy_slab(npy_path, int(header_size), data.shape, lo, hi)
        else:
            cached_path = npy_path
            arr, origin = _read_npy_slab_cached(
                slab_cache,
                npy_path,
                int(header_size),
                data.shape,
                lo,
                hi,
            )
        adjusted_off = scipy_off - origin
    elif resolve_io == "full" and npy_path is not None and spatial_rank == 3:
        if slab_cache is None:
            arr = np.load(npy_path)
        else:
            cached_path = npy_path
            arr = _read_npy_full_cached(
                slab_cache,
                npy_path,
                int(header_size),
                data.shape,
            )
        adjusted_off = scipy_off
    else:
        # fallback: access the full tensor (page-faults on Lustre for mmap'd data)
        arr = _to_numpy_array(data)
        adjusted_off = scipy_off

    n_channels = arr.shape[0]
    result_channels = []
    for c in range(n_channels):
        out_c = scipy.ndimage.affine_transform(
            arr[c],
            matrix=scipy_mat,
            offset=adjusted_off,
            output_shape=output_shape,
            order=order,
            mode=scipy_pad,
            cval=cval,
            prefilter=(order > 1),
        )
        result_channels.append(out_c)

    result_arr = np.stack(result_channels, axis=0).astype(np.float32)
    result_tensor = torch.from_numpy(result_arr.copy())

    _release_cached_source(slab_cache, cache_counts, cached_path)

    # compute updated affine: dst_affine = src_affine @ matrix (pull convention)
    if isinstance(data, MetaTensor):
        init_affine_np = convert_to_numpy(
            to_affine_nd(ndim, data.affine), wrap_sequence=True
        ).astype(np.float64)
        dst_affine_np = init_affine_np @ matrix_np
        dst_affine = torch.tensor(dst_affine_np, dtype=torch.float64)
        out = MetaTensor(result_tensor, affine=dst_affine)
        out.applied_operations = list(data.applied_operations)
        return out

    return result_tensor


def _normalise_interp_order(interp_mode) -> int:
    if isinstance(interp_mode, int):
        return interp_mode
    if interp_mode is None or interp_mode == "auto":
        interp_mode = "bilinear"
    order = _MODE_TO_ORDER.get(str(interp_mode))
    assert order is not None, (
        f"Unsupported interpolation mode for scipy nonlinear resample: {interp_mode}"
    )
    return order


def _normalise_padding_mode(padding_mode) -> str:
    if padding_mode is None:
        padding_mode = "border"
    if hasattr(padding_mode, "value"):
        padding_mode = padding_mode.value
    if str(padding_mode).endswith(".BORDER"):
        padding_mode = "border"
    if str(padding_mode).endswith(".ZEROS"):
        padding_mode = "zeros"
    if str(padding_mode).endswith(".REFLECTION"):
        padding_mode = "reflection"
    return _PAD_TO_SCIPY.get(str(padding_mode), "nearest")


def _pending_shape(operation: dict, fallback: tuple[int, ...]) -> tuple[int, ...]:
    shape = operation.get(LazyAttr.SHAPE, fallback)
    return tuple(int(v) for v in shape)


def _apply_affine_to_coords(matrix, coords: np.ndarray) -> np.ndarray:
    matrix_np = convert_to_numpy(matrix, wrap_sequence=True).astype(np.float64)
    spatial_rank = coords.shape[0]
    matrix_np = matrix_np[: spatial_rank + 1, : spatial_rank + 1]
    mat, off = matrix_to_scipy(matrix_np)
    flat = coords.reshape(spatial_rank, -1)
    mapped = mat @ flat + off[:, None]
    return mapped.reshape(coords.shape).astype(np.float32)


def _identity_coords(output_shape: tuple[int, ...]) -> np.ndarray:
    return np.stack(
        np.meshgrid(
            *[np.arange(size, dtype=np.float32) for size in output_shape],
            indexing="ij",
        ),
        axis=0,
    )


def _affine_product_from_pending(
    pending: list,
    spatial_rank: int,
) -> np.ndarray:
    cumulative = np.eye(spatial_rank + 1, dtype=np.float64)
    for operation in pending:
        matrix = affine_from_pending(operation)
        matrix_np = convert_to_numpy(matrix, wrap_sequence=True).astype(np.float64)
        matrix_np = matrix_np[: spatial_rank + 1, : spatial_rank + 1]
        cumulative = cumulative @ matrix_np
    return cumulative


def scipy_resample_nonlinear(
    data: torch.Tensor,
    pending: list,
    kwargs: dict | None = None,
    resolve_io: str = "slab",
    slab_cache: dict[str, list[dict]] | None = None,
    cache_counts: dict[str, int] | None = None,
) -> torch.Tensor:
    """
    resolve a lazy chain containing B-spline FFDs as one pull-coordinate map.
    affine pending ops and nonlinear pending ops are composed in reverse order.
    """
    kwargs = kwargs or {}
    assert resolve_io in {
        "mmap",
        "slab",
        "full",
    }, f"Unsupported resolve_io: {resolve_io}"
    assert pending, "nonlinear resampling requires pending operations"

    spatial_rank = len(data.shape) - 1
    assert spatial_rank == 3, f"B-spline FFD lazy resolution expects 3D data, got {spatial_rank}D"
    output_shape = _pending_shape(pending[-1], tuple(int(v) for v in data.shape[1:]))

    interp_mode = kwargs.get(LazyAttr.INTERP_MODE, None)
    padding_mode = kwargs.get(LazyAttr.PADDING_MODE, None)
    for operation in pending:
        interp_mode = operation.get(LazyAttr.INTERP_MODE, interp_mode)
        padding_mode = operation.get(LazyAttr.PADDING_MODE, padding_mode)

    order = _normalise_interp_order(interp_mode)
    scipy_pad = _normalise_padding_mode(padding_mode)
    cval = 0.0

    coords = _identity_coords(output_shape)
    current_shape = output_shape
    for operation in reversed(pending):
        nonlinear_info = pending_operation_info(operation)
        if nonlinear_info is None:
            coords = _apply_affine_to_coords(affine_from_pending(operation), coords)
        else:
            spatial_shape = tuple(int(v) for v in nonlinear_info["spatial_shape"])
            assert current_shape == spatial_shape, (
                f"nonlinear op shape mismatch: coords are in {current_shape}, "
                f"but FFD is defined on {spatial_shape}"
            )
            displacement = evaluate_bspline_displacement(
                control_points=nonlinear_info["control_points"],
                spatial_shape=spatial_shape,
                coords=coords,
            )
            coords = coords + displacement
        current_shape = tuple(int(v) for v in operation.get(TraceKeys.ORIG_SIZE, data.shape[1:]))

    npy_path = None
    if isinstance(data, MetaTensor):
        npy_path = data.meta.get("_npy_path", None)
        header_size = data.meta.get("_npy_header_size", None)

    cached_path = None
    if resolve_io == "slab" and npy_path is not None:
        src_spatial = tuple(int(s) for s in data.shape[1:])
        lo, hi = _compute_coords_bbox(coords, src_spatial, padding=max(order + 1, 2))
        if slab_cache is None:
            arr, origin = _read_npy_slab(npy_path, int(header_size), data.shape, lo, hi)
        else:
            cached_path = npy_path
            arr, origin = _read_npy_slab_cached(
                slab_cache,
                npy_path,
                int(header_size),
                data.shape,
                lo,
                hi,
            )
        sample_coords = coords - origin.reshape(3, 1, 1, 1)
    elif resolve_io == "full" and npy_path is not None:
        if slab_cache is None:
            arr = np.load(npy_path)
        else:
            cached_path = npy_path
            arr = _read_npy_full_cached(
                slab_cache,
                npy_path,
                int(header_size),
                data.shape,
            )
        sample_coords = coords
    else:
        arr = _to_numpy_array(data)
        sample_coords = coords

    result_arr = np.stack(
        [
            scipy.ndimage.map_coordinates(
                arr[channel],
                sample_coords,
                order=order,
                mode=scipy_pad,
                cval=cval,
                prefilter=(order > 1),
            )
            for channel in range(arr.shape[0])
        ],
        axis=0,
    ).astype(np.float32)
    result_tensor = torch.from_numpy(result_arr.copy())

    if cached_path is not None and cache_counts is not None:
        assert cached_path in cache_counts, f"missing cache count for {cached_path}"
        assert cache_counts[cached_path] > 0, f"cache count exhausted for {cached_path}"
        cache_counts[cached_path] -= 1
        if cache_counts[cached_path] == 0:
            del cache_counts[cached_path]
            del slab_cache[cached_path]

    if isinstance(data, MetaTensor):
        init_affine_np = convert_to_numpy(
            to_affine_nd(spatial_rank, data.affine), wrap_sequence=True
        ).astype(np.float64)
        dst_affine_np = init_affine_np @ _affine_product_from_pending(
            pending, spatial_rank
        )
        out = MetaTensor(
            result_tensor,
            affine=torch.tensor(dst_affine_np, dtype=torch.float64),
        )
        out.applied_operations = list(data.applied_operations)
        return out

    return result_tensor


def _to_numpy_array(data: torch.Tensor) -> np.ndarray:
    """
    Return a numpy view of data's underlying storage (zero-copy on CPU).
    Triggers page faults for mmap-backed tensors — use only as a fallback
    when the partial-read path is unavailable.
    """
    if isinstance(data, MetaTensor):
        t = data.as_tensor()
    else:
        t = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return t.detach().cpu().numpy()


class ScipyLazyBackend:
    """
    Context manager that installs ``scipy_resample`` as the backend for all
    MONAI lazy transform materialisation within the ``with`` block.

    Usage::

        dataset = NpyPersistentDataset(...)
        with ScipyLazyBackend():
            batch = collate_fn([dataset[i] for i in batch_indices])

    Thread safety: modifies a module-level function in
    ``monai.transforms.lazy.functional``; do not use concurrently from multiple
    threads with different backends.
    """

    def __init__(
        self, resolve_io: str = "slab", cache_counts: dict[str, int] | None = None
    ) -> None:
        assert resolve_io in {
            "mmap",
            "slab",
            "full",
        }, f"Unsupported resolve_io: {resolve_io}"
        self.resolve_io = resolve_io
        self.cache_counts = dict(cache_counts) if cache_counts is not None else None
        self._slab_cache: dict[str, list[dict] | np.ndarray] = {}

        def _bound(data, matrix, kwargs=None):
            return scipy_resample(
                data,
                matrix,
                kwargs,
                resolve_io=self.resolve_io,
                slab_cache=self._slab_cache,
                cache_counts=self.cache_counts,
            )

        self._bound_resample = _bound

    def __enter__(self) -> "ScipyLazyBackend":
        self._original = _lazy_functional.resample
        self._original_kwargs_from_pending = _lazy_functional.kwargs_from_pending
        self._original_apply_pending = _lazy_functional.apply_pending

        def _kwargs_from_pending_with_extra_info(pending_item):
            ret = self._original_kwargs_from_pending(pending_item)
            if not isinstance(pending_item, dict):
                return ret
            extra = _get_by_key_name(pending_item, "extra_info")
            if ret.get(LazyAttr.INTERP_MODE) is None:
                if isinstance(extra, dict) and "mode" in extra:
                    ret[LazyAttr.INTERP_MODE] = extra["mode"]
            if ret.get(LazyAttr.PADDING_MODE) is None:
                if isinstance(extra, dict) and "padding_mode" in extra:
                    ret[LazyAttr.PADDING_MODE] = extra["padding_mode"]
            return ret

        _lazy_functional.kwargs_from_pending = _kwargs_from_pending_with_extra_info

        def _apply_pending_with_mode_inference(data, pending=None, overrides=None):
            pending_for_check = (
                pending
                if pending is not None
                else getattr(data, "pending_operations", None)
            )
            if has_pending_nonlinear(pending_for_check):
                overrides_ = {} if overrides is None else overrides.copy()
                if isinstance(data, MetaTensor) and pending is None:
                    pending_ = data.pending_operations.copy()
                    data.clear_pending_operations()
                else:
                    pending_ = [] if pending is None else pending

                kwargs = {}
                if "mode" in overrides_:
                    kwargs[LazyAttr.INTERP_MODE] = overrides_["mode"]
                if "padding_mode" in overrides_:
                    kwargs[LazyAttr.PADDING_MODE] = overrides_["padding_mode"]
                result = scipy_resample_nonlinear(
                    data,
                    pending_,
                    kwargs,
                    resolve_io=self.resolve_io,
                    slab_cache=self._slab_cache,
                    cache_counts=self.cache_counts,
                )
                if isinstance(result, MetaTensor):
                    for operation in pending_:
                        result.push_applied_operation(operation)
                return result, pending_

            inferred_mode = _infer_mode_from_pending(
                pending if pending is not None else getattr(data, "pending_operations", None)
            )
            if inferred_mode is None:
                return self._original_apply_pending(data, pending=pending, overrides=overrides)

            overrides_ = {} if overrides is None else overrides.copy()
            if "mode" not in overrides_ or overrides_["mode"] is None:
                overrides_["mode"] = inferred_mode
            return self._original_apply_pending(data, pending=pending, overrides=overrides_)

        _lazy_functional.apply_pending = _apply_pending_with_mode_inference
        _lazy_functional.resample = self._bound_resample
        return self

    def __exit__(self, *_) -> None:
        _lazy_functional.apply_pending = self._original_apply_pending
        _lazy_functional.kwargs_from_pending = self._original_kwargs_from_pending
        _lazy_functional.resample = self._original

@contextmanager
def scipy_lazy_backend(resolve_io: str = "slab"):
    """Functional alias for ``ScipyLazyBackend`` as a context manager."""
    with ScipyLazyBackend(resolve_io=resolve_io):
        yield
