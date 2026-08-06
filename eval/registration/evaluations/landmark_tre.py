import torch

from data.registration_transforms import (
    transform_points_with_voxel_displacement,
    tre_mm,
)

REQUIRED_SAMPLE_KEYS = (
    "reference_landmarks",
    "target_landmarks",
)
CURVE_METRIC = "tre_mean_mm"


def _tre_metrics(sample, displacement):
    assert "reference_landmarks" in sample, (
        "landmark TRE evaluation requires reference_landmarks"
    )
    assert "target_landmarks" in sample, (
        "landmark TRE evaluation requires target_landmarks"
    )
    estimated = transform_points_with_voxel_displacement(
        sample["reference_landmarks"],
        displacement,
    )
    tre = tre_mm(
        estimated_points=estimated,
        target_points=sample["target_landmarks"],
        spacing_xyz=sample["spacing_xyz"],
        spatial_size=sample["fixed"].shape[2:],
    )
    return {
        "tre_mean_mm": float(tre.mean().item()),
        "tre_median_mm": float(tre.median().item()),
        "n_landmarks": int(tre.numel()),
    }


def evaluate(sample, displacement):
    """evaluate a dense field against the dataset's point landmarks."""
    initial = _tre_metrics(
        sample,
        torch.zeros_like(displacement),
    )
    registered = _tre_metrics(sample, displacement)
    return {
        "initial_tre_mean_mm": initial["tre_mean_mm"],
        "initial_tre_median_mm": initial["tre_median_mm"],
        **registered,
        "tre_mean_improvement_mm": (
            initial["tre_mean_mm"] - registered["tre_mean_mm"]
        ),
        "tre_median_improvement_mm": (
            initial["tre_median_mm"] - registered["tre_median_mm"]
        ),
    }


def aggregate(rows):
    """aggregate landmark TRE metrics across registration pairs."""
    assert len(rows) > 0, "landmark TRE evaluation needs at least one sample"
    metric_names = (
        "initial_tre_mean_mm",
        "initial_tre_median_mm",
        "tre_mean_mm",
        "tre_median_mm",
        "tre_mean_improvement_mm",
        "tre_median_improvement_mm",
    )
    return {
        metric_name: sum(row[metric_name] for row in rows) / len(rows)
        for metric_name in metric_names
    }
