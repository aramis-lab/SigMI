import ast
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from eval.registration.remind2reg_2025_upstream.utils import (
    compute_tre,
    jacobian_determinant,
)


REQUIRED_SAMPLE_KEYS = (
    "fixed_mask",
    "metadata",
    "reference_landmarks",
    "target_landmarks",
)
CURVE_METRIC = "remind2reg_2025_tre_mean_mm"
_RIGID_GRID_SPACING = 6
_RIGID_MASK_THRESHOLD = 0.5
_RIGID_FIT_ITERATIONS = 15


def _load_upstream_least_trimmed_rigid():
    """load only the rigid-fit functions from the byte-identical script."""
    source_path = (
        Path(__file__).parents[1]
        / "remind2reg_2025_upstream"
        / "run_convexadam.py"
    )
    tree = ast.parse(source_path.read_text(), filename=str(source_path))
    function_names = ("find_rigid_3d", "least_trimmed_rigid")
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in function_names
    ]
    assert tuple(node.name for node in functions) == function_names
    namespace = {"torch": torch}
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, filename=str(source_path), mode="exec"), namespace)
    return namespace["least_trimmed_rigid"]


_UPSTREAM_LEAST_TRIMMED_RIGID = _load_upstream_least_trimmed_rigid()


def _landmarks_xyz(landmarks):
    values = np.asarray(landmarks, dtype=np.float64)
    assert values.ndim == 2 and values.shape[1] == 3, (
        "ReMIND2Reg landmarks must be shaped (n,3)"
    )
    return values


def _displacement_xyzc(displacement):
    assert displacement.ndim == 4 and displacement.shape[0] == 3, (
        "ReMIND2Reg displacement must be shaped (3,x,y,z)"
    )
    return displacement.detach().cpu().double().permute(1, 2, 3, 0).numpy()


def _spacing_xyz(path):
    return nib.load(path).header.get_zooms()[:3]


def _rigid_displacement(sample, displacement):
    """fit the publisher's robust rigid transform to one dense field."""
    spatial_shape = tuple(int(value) for value in displacement.shape[1:])
    fixed_mask = sample["fixed_mask"].float()
    pooled_mask = F.avg_pool3d(
        fixed_mask,
        _RIGID_GRID_SPACING,
        stride=_RIGID_GRID_SPACING,
    ) > _RIGID_MASK_THRESHOLD
    pooled_shape = tuple(int(value) for value in pooled_mask.shape[2:])
    identity_matrix = torch.eye(3, 4, dtype=displacement.dtype).unsqueeze(0)
    identity = F.affine_grid(
        identity_matrix,
        (1, 1, *spatial_shape),
        align_corners=False,
    )
    scale = displacement.new_tensor(
        [(value - 1) / 2 for value in spatial_shape]
    ).view(1, 1, 1, 1, 3)
    normalized_displacement = (
        displacement.unsqueeze(0).permute(0, 2, 3, 4, 1) / scale
    ).flip(-1)
    deformed = identity + normalized_displacement
    sampled_grid = F.affine_grid(
        identity_matrix,
        (1, 1, *pooled_shape),
        align_corners=False,
    ).reshape(-1, 3)[pooled_mask.reshape(-1)]
    fixed_points = F.grid_sample(
        identity.permute(0, 4, 1, 2, 3),
        sampled_grid.reshape(1, -1, 1, 1, 3),
        align_corners=False,
    ).reshape(3, -1).t()
    moving_points = F.grid_sample(
        deformed.permute(0, 4, 1, 2, 3),
        sampled_grid.reshape(1, -1, 1, 1, 3),
        align_corners=False,
    ).reshape(3, -1).t()
    ones = torch.ones((len(fixed_points), 1), dtype=displacement.dtype)
    rigid = _UPSTREAM_LEAST_TRIMMED_RIGID(
        torch.cat((fixed_points, ones), dim=1),
        torch.cat((moving_points, ones), dim=1),
        iter=_RIGID_FIT_ITERATIONS,
    )
    rigid_grid = F.affine_grid(
        rigid[:3].unsqueeze(0),
        (1, 1, *spatial_shape),
        align_corners=False,
    )
    return (
        (rigid_grid - identity).flip(-1) * scale
    ).permute(0, 4, 1, 2, 3)[0].contiguous()


def evaluate(sample, displacement):
    """evaluate one field and its upstream robust rigid fit."""
    displacement_xyzc = _displacement_xyzc(displacement)
    metadata = sample["metadata"]
    tre = compute_tre(
        _landmarks_xyz(metadata["reference_landmarks"]),
        _landmarks_xyz(metadata["target_landmarks"]),
        displacement_xyzc,
        _spacing_xyz(sample["fixed_path"]),
        _spacing_xyz(sample["moving_path"]),
    )
    rigid_tre = compute_tre(
        _landmarks_xyz(metadata["reference_landmarks"]),
        _landmarks_xyz(metadata["target_landmarks"]),
        _displacement_xyzc(_rigid_displacement(sample, displacement)),
        _spacing_xyz(sample["fixed_path"]),
        _spacing_xyz(sample["moving_path"]),
    )
    jac_det = (
        jacobian_determinant(
            displacement_xyzc[np.newaxis].transpose((0, 4, 1, 2, 3))
        )
        + 3
    ).clip(0.000000001, 1000000000)
    log_jac_det = np.log(jac_det)
    num_foldings = (jac_det <= 0).astype(float).sum()
    return {
        "remind2reg_2025_tre_mean_mm": float(tre.mean()),
        "remind2reg_2025_tre_detailed_mm": tre.tolist(),
        "remind2reg_2025_tre_rigid_mean_mm": float(rigid_tre.mean()),
        "remind2reg_2025_tre_rigid_detailed_mm": rigid_tre.tolist(),
        "remind2reg_2025_n_landmarks": int(len(tre)),
        "remind2reg_2025_log_jac_det_std": float(log_jac_det.std()),
        "remind2reg_2025_num_foldings": float(num_foldings),
    }


def aggregate(rows):
    """aggregate dense-field and rigid-fit case metrics."""
    assert len(rows) > 0, "ReMIND2Reg evaluation needs at least one sample"
    metric_names = (
        "remind2reg_2025_tre_mean_mm",
        "remind2reg_2025_tre_rigid_mean_mm",
        "remind2reg_2025_log_jac_det_std",
        "remind2reg_2025_num_foldings",
    )
    results = {}
    for metric_name in metric_names:
        values = np.asarray([row[metric_name] for row in rows])
        results[f"{metric_name}_mean"] = float(values.mean())
        results[f"{metric_name}_std"] = float(values.std())
        results[f"{metric_name}_quantile_30"] = float(
            np.quantile(values, 0.3)
        )
    return results
