"""
Coordinate-system conversion between MONAI's lazy pending-op affines and scipy.

MONAI's cumulative_xform passed into resample() is:
    xform = inv(src_affine) @ dst_affine
which represents the *pull* mapping from output-voxel indices to input-voxel
indices:
    input_coord = xform @ [o0, o1, o2, 1]^T

scipy.ndimage.affine_transform implements exactly this convention:
    output[o] = input[matrix @ o + offset]

So the conversion is simply splitting xform into its linear and translation parts:
    scipy_matrix = xform[:ndim, :ndim]
    scipy_offset = xform[:ndim, -1]
"""

from __future__ import annotations

import numpy as np


def matrix_to_scipy(xform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Split a homogeneous (ndim+1, ndim+1) pull-map affine into the components
    expected by ``scipy.ndimage.affine_transform``.

    Args:
        xform: float64 array of shape (ndim+1, ndim+1).  Represents the pull
            map from output voxel indices to input voxel indices, in homogeneous
            coordinates.

    Returns:
        (matrix, offset): matrix is (ndim, ndim), offset is (ndim,).
    """
    ndim = xform.shape[0] - 1
    matrix = xform[:ndim, :ndim].copy()
    offset = xform[:ndim, -1].copy()
    return matrix, offset


def scipy_to_matrix(matrix: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """
    Inverse of ``matrix_to_scipy``: reconstruct a homogeneous affine from
    scipy components.

    Args:
        matrix: (ndim, ndim) linear part.
        offset: (ndim,) translation.

    Returns:
        (ndim+1, ndim+1) float64 homogeneous matrix.
    """
    ndim = matrix.shape[0]
    xform = np.eye(ndim + 1, dtype=np.float64)
    xform[:ndim, :ndim] = matrix
    xform[:ndim, -1] = offset
    return xform
