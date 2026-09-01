import numpy as np
import torch

from data.registration_transforms import (
    transform_points_with_voxel_displacement,
)


REQUIRED_SAMPLE_KEYS = (
    "metadata",
    "reference_landmarks",
    "target_landmarks",
)
CURVE_METRIC = "curious2018_tre_mean_mm"


def _world_points(metadata, key, displacement):
    points = torch.as_tensor(
        metadata[key],
        dtype=torch.float64,
        device=displacement.device,
    )
    assert points.ndim == 2 and points.shape[1] == 3, (
        f"CuRIOUS 2018 {key} must be shaped (n,3)"
    )
    return points


def _world_to_normalized(points_world, nifti_affine, spatial_size):
    inverse_affine = torch.linalg.inv(nifti_affine)
    homogeneous = torch.cat(
        [points_world, torch.ones_like(points_world[:, :1])],
        dim=1,
    )
    points_voxel = (homogeneous @ inverse_affine.T)[:, :3]
    half_fov = points_world.new_tensor(
        [(int(size) - 1.0) / 2.0 for size in spatial_size]
    )
    return points_voxel / half_fov - 1.0


def _normalized_to_world(points, nifti_affine, spatial_size):
    half_fov = points.new_tensor(
        [(int(size) - 1.0) / 2.0 for size in spatial_size]
    )
    points_voxel = (points + 1.0) * half_fov
    homogeneous = torch.cat(
        [points_voxel, torch.ones_like(points_voxel[:, :1])],
        dim=1,
    )
    return (homogeneous @ nifti_affine.T)[:, :3]


def _registered_tre(sample, displacement):
    metadata = sample["metadata"]
    assert metadata["moving_resampled_to_fixed_grid"] is True
    spatial_size = tuple(int(value) for value in displacement.shape[1:])
    nifti_affine = sample["fixed_nifti_affine"].to(
        device=displacement.device,
        dtype=torch.float64,
    )
    reference_world = _world_points(
        metadata,
        "reference_landmarks_world",
        displacement,
    )
    target_world = _world_points(
        metadata,
        "target_landmarks_world",
        displacement,
    )
    reference_normalized = _world_to_normalized(
        reference_world,
        nifti_affine,
        spatial_size,
    ).to(dtype=displacement.dtype)
    estimated_normalized = transform_points_with_voxel_displacement(
        reference_normalized,
        displacement,
    ).to(dtype=torch.float64)
    estimated_world = _normalized_to_world(
        estimated_normalized,
        nifti_affine,
        spatial_size,
    )
    return torch.linalg.vector_norm(estimated_world - target_world, dim=1)


def evaluate(sample, displacement):
    """compute the public CuRIOUS 2018 landmark metric in world millimetres."""
    metadata = sample["metadata"]
    reference_world = _world_points(
        metadata,
        "reference_landmarks_world",
        displacement,
    )
    target_world = _world_points(
        metadata,
        "target_landmarks_world",
        displacement,
    )
    initial_tre = torch.linalg.vector_norm(
        reference_world - target_world,
        dim=1,
    )
    registered_tre = _registered_tre(sample, displacement)
    initial_mean = float(initial_tre.mean().item())
    registered_mean = float(registered_tre.mean().item())
    return {
        "curious2018_initial_tre_mean_mm": initial_mean,
        "curious2018_initial_tre_detailed_mm": initial_tre.tolist(),
        "curious2018_tre_mean_mm": registered_mean,
        "curious2018_tre_detailed_mm": registered_tre.tolist(),
        "curious2018_tre_mean_improvement_mm": initial_mean - registered_mean,
        "curious2018_n_landmarks": int(registered_tre.numel()),
    }


def aggregate(rows):
    """aggregate case mTREs using the challenge's unweighted case summary."""
    assert len(rows) > 1, (
        "CuRIOUS 2018 sample standard deviation needs at least two cases"
    )
    metric_names = (
        "curious2018_initial_tre_mean_mm",
        "curious2018_tre_mean_mm",
        "curious2018_tre_mean_improvement_mm",
    )
    results = {}
    for metric_name in metric_names:
        values = np.asarray(
            [row[metric_name] for row in rows],
            dtype=np.float64,
        )
        results[metric_name] = float(values.mean())
        results[f"{metric_name}_std"] = float(values.std(ddof=1))
    results["curious2018_num_cases"] = len(rows)
    results["curious2018_num_landmarks"] = sum(
        int(row["curious2018_n_landmarks"])
        for row in rows
    )
    return results
