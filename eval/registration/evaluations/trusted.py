"""
evaluate TRUSTED voxel masks on the CT grid and landmark 1 in US millimetres.
this does NOT follow the official TRUSTED protocol, which computes DICE based on meshes and TRE in CT space
(they only eval affine registration, so all their deformations are easily invertible)
"""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates

from eval.registration.evaluations.learn2reg_abdomen_mrct_2021 import (
    _label_map_xyz,
    _warp_label_map,
)


REQUIRED_SAMPLE_KEYS = ("metadata", "fixed_label_map", "moving_label_map", "reference_landmarks", "target_landmarks")
CURVE_METRIC = "trusted_dice"
METRICS = ("tre_mm", "dice", "mean_surface_distance_mm", "hd95_mm")


def mask_metrics(fixed, moving, spacing):
    """use voxel-boundary distances; no meshing or morphological mask repair."""
    fixed, moving = fixed.astype(bool), moving.astype(bool)
    assert fixed.shape == moving.shape and fixed.ndim == 3
    assert fixed.any(), "fixed kidney annotation is empty"
    dice = 2.0 * np.count_nonzero(fixed & moving) / (fixed.sum() + moving.sum())
    if not moving.any():
        # An empty prediction is a failed registration, not a missing annotation.
        # Keep Dice=0 and undefined distances explicit; aggregation must not hide it.
        return {"dice": float(dice), "mean_surface_distance_mm": None, "hd95_mm": None}
    fixed_surface = fixed & ~binary_erosion(fixed, border_value=0)
    moving_surface = moving & ~binary_erosion(moving, border_value=0)
    fixed_to_moving = distance_transform_edt(~moving_surface, sampling=spacing)[fixed_surface]
    moving_to_fixed = distance_transform_edt(~fixed_surface, sampling=spacing)[moving_surface]
    return {
        "dice": float(dice),
        "mean_surface_distance_mm": float((fixed_to_moving.mean() + moving_to_fixed.mean()) / 2),
        "hd95_mm": float(max(np.percentile(fixed_to_moving, 95), np.percentile(moving_to_fixed, 95))),
    }


def landmark_tre(metadata, grid_affine, displacement):
    """apply the pull map to the CT target, then undo only US initialization."""
    ct_point = np.asarray(metadata["ct_landmarks_world"], dtype=np.float64)[0]
    us_point = np.asarray(metadata["us_landmarks_world"], dtype=np.float64)[0]
    initial = np.asarray(metadata["initial_us_to_ct_world"], dtype=np.float64)
    voxel = (np.linalg.inv(grid_affine) @ np.r_[ct_point, 1])[:3]
    assert np.all(voxel >= 0) and np.all(voxel <= np.asarray(displacement.shape[1:]) - 1)
    offset = np.asarray([map_coordinates(channel, voxel[:, None], order=1, mode="nearest", prefilter=False)[0] for channel in displacement])
    initialized_us_world = grid_affine @ np.r_[voxel + offset, 1]
    # This is inversion of a supplied 4x4 similarity matrix, not field inversion.
    predicted_us_world = (np.linalg.inv(initial) @ initialized_us_world)[:3]
    return float(np.linalg.norm(predicted_us_world - us_point))


def evaluate(sample, displacement):
    metadata = sample["metadata"]
    assert metadata["preprocessing_format"] == "trusted_voxel_v6"
    fixed_affine = sample["fixed_nifti_affine"].detach().cpu().numpy()
    moving_affine = sample["moving_nifti_affine"].detach().cpu().numpy()
    assert np.allclose(fixed_affine, moving_affine), "TRUSTED images must share one grid"
    field = displacement.detach().cpu().numpy()
    fixed = _label_map_xyz(sample["fixed_label_map"]) > 0
    moving = _label_map_xyz(sample["moving_label_map"]) > 0
    assert field.shape == (3, *fixed.shape) and np.isfinite(field).all()
    warped = _warp_label_map(moving.astype(np.uint8), field) > 0
    initial = mask_metrics(fixed, moving, sample["spacing_xyz"])
    final = mask_metrics(fixed, warped, sample["spacing_xyz"])
    affine = fixed_affine
    initial["tre_mm"] = landmark_tre(metadata, affine, np.zeros_like(field))
    final["tre_mm"] = landmark_tre(metadata, affine, field)
    result = {
        key: metadata[key]
        for key in (
            "kidney_id", "official_fold", "noise_std_mm", "repetition",
            "initialization_sha256", "preprocessing_format", "us_preview_slices_removed",
        )
    }
    result.update({"tre_space": "native_us_world_mm", "mask_metrics_grid": "prepared_ct_2mm", "trusted_empty_warped_mask": not bool(warped.any())})
    for key in METRICS:
        result[f"trusted_{key}"] = final[key]
        result[f"trusted_initial_{key}"] = initial[key]
        result[f"trusted_{key}_improvement"] = (
            None if final[key] is None or initial[key] is None
            else float((final[key] - initial[key]) * (1 if key == "dice" else -1))
        )
    return result


def aggregate(rows):
    """summarize this invocation only, preserving failures and repetition counts."""
    assert rows
    result = {
        "trusted_num_sample_evaluations": len(rows),
        "trusted_num_unique_kidneys": len({r["kidney_id"] for r in rows}),
        "trusted_num_unique_patients": len({r["orig_id"] for r in rows}),
        "trusted_num_empty_warped_masks": sum(r["trusted_empty_warped_mask"] for r in rows),
    }
    for key in METRICS:
        for name in (f"trusted_{key}", f"trusted_initial_{key}", f"trusted_{key}_improvement"):
            values = [r[name] for r in rows]
            complete = all(value is not None for value in values)
            result[name] = float(np.mean(values)) if complete else None
            result[f"{name}_std"] = float(np.std(values)) if complete else None
    return result
