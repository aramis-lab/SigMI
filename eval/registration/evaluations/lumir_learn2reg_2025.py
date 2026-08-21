import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from eval.registration.lumir_learn2reg_2025_upstream import (
    digital_diffeomorphism,
)
from eval.registration.lumir_learn2reg_2025_upstream.surface_distance import (
    compute_dice_coefficient,
    compute_robust_hausdorff,
    compute_surface_distances,
)

REQUIRED_SAMPLE_KEYS = (
    "fixed_label_map",
    "moving_label_map",
)
CURVE_METRIC = "lumir_public_dice"


def _label_map_xyz(label_map):
    assert label_map.ndim == 5 and label_map.shape[:2] == (1, 1), (
        "LUMIR label maps must be shaped (1,1,x,y,z)"
    )
    return label_map[0, 0].detach().cpu().numpy()


def _warp_label_map(moving, displacement_xyz):
    identity = np.meshgrid(
        np.arange(moving.shape[0]),
        np.arange(moving.shape[1]),
        np.arange(moving.shape[2]),
        indexing="ij",
    )
    return map_coordinates(
        moving,
        identity + displacement_xyz,
        order=0,
    )


def _public_label_metrics(fixed, moving, warped_moving):
    labels = sorted(
        set(np.unique(fixed).tolist())
        | set(np.unique(moving).tolist())
    )
    dice_by_label = {}
    hd95_by_label = {}
    for label in labels:
        fixed_mask = fixed == label
        moving_mask = moving == label
        if fixed_mask.sum() == 0 or moving_mask.sum() == 0:
            continue
        dice_by_label[str(int(label))] = float(
            compute_dice_coefficient(
                fixed_mask,
                warped_moving == label,
            )
        )
        surface_distances = compute_surface_distances(
            fixed_mask,
            warped_moving == label,
            np.ones(3),
        )
        hd95_by_label[str(int(label))] = float(
            compute_robust_hausdorff(surface_distances, 95.0)
        )
    return {
        "lumir_public_dice": float(np.mean(list(dice_by_label.values()))),
        "lumir_public_hd95_voxels": float(
            np.mean(list(hd95_by_label.values()))
        ),
        "lumir_public_dice_by_label": dice_by_label,
        "lumir_public_hd95_voxels_by_label": hd95_by_label,
        "lumir_public_n_labels": len(dice_by_label),
    }


def _non_diffeomorphic_volume_percent(sample, displacement_xyz):
    fixed = nib.load(sample["fixed_path"]).get_fdata()[1:-1, 1:-1, 1:-1]
    mask = fixed > 0
    transformation = (
        displacement_xyz
        + digital_diffeomorphism.get_identity_grid(displacement_xyz)
    )
    try:
        jacobian_determinants = digital_diffeomorphism.calc_jac_dets(
            transformation
        )
    except AssertionError:
        return float("nan")
    _, _, non_diffeomorphic_volume, _ = (
        digital_diffeomorphism.calc_measurements(
            jacobian_determinants,
            mask,
        )
    )
    return float(non_diffeomorphic_volume / mask.sum() * 100.0)


def evaluate(sample, displacement):
    """evaluate one field with the official LUMIR metric implementations."""
    assert "fixed_label_map" in sample, (
        "LUMIR evaluation requires a fixed label map"
    )
    assert "moving_label_map" in sample, (
        "LUMIR evaluation requires a moving label map"
    )
    displacement_xyz = displacement.detach().cpu().float().numpy()
    assert displacement_xyz.shape[0] == 3, (
        "LUMIR displacement must be shaped (3,x,y,z)"
    )
    fixed_label_map = _label_map_xyz(sample["fixed_label_map"])
    moving_label_map = _label_map_xyz(sample["moving_label_map"])
    warped_moving_label_map = _warp_label_map(
        moving=moving_label_map,
        displacement_xyz=displacement_xyz,
    )
    return {
        "lumir_non_diffeomorphic_volume_percent": (
            _non_diffeomorphic_volume_percent(
                sample,
                displacement_xyz,
            )
        ),
        **_public_label_metrics(
            fixed=fixed_label_map,
            moving=moving_label_map,
            warped_moving=warped_moving_label_map,
        ),
    }


def aggregate(rows):
    """aggregate official LUMIR metrics and public task strata."""
    assert len(rows) > 0, "LUMIR evaluation needs at least one sample"
    scalar_metrics = (
        "lumir_public_dice",
        "lumir_public_hd95_voxels",
        "lumir_non_diffeomorphic_volume_percent",
    )
    results = {}
    for metric_name in scalar_metrics:
        values = [row[metric_name] for row in rows if metric_name in row]
        finite_values = np.asarray(
            [value for value in values if np.isfinite(value)]
        )
        results[f"{metric_name}_num_samples"] = len(values)
        results[f"{metric_name}_num_finite_samples"] = len(finite_values)
        if len(values) > 0:
            if len(finite_values) > 0:
                mean = finite_values.mean()
                std = finite_values.std()
                quantile_30 = np.quantile(finite_values, 0.3)
            else:
                mean = float("nan")
                std = float("nan")
                quantile_30 = float("nan")
            results[f"{metric_name}_mean"] = float(mean)
            results[f"{metric_name}_std"] = float(std)
            results[f"{metric_name}_quantile_30"] = float(quantile_30)
    segmentation_tasks = (
        ("in_domain_segmentation", "id"),
        ("out_of_domain_segmentation", "ood"),
        ("multimodal_segmentation", "multimodal"),
    )
    for task, task_metric_name in segmentation_tasks:
        values = np.asarray(
            [
                row["lumir_public_dice"]
                for row in rows
                if row["category"] == task
                and "lumir_public_dice" in row
            ]
        )
        metric_prefix = f"lumir_public_{task_metric_name}_dice"
        results[f"{metric_prefix}_num_samples"] = len(values)
        if len(values) > 0:
            results[f"{metric_prefix}_mean"] = float(values.mean())
            results[f"{metric_prefix}_std"] = float(values.std())
            results[f"{metric_prefix}_quantile_30"] = float(
                np.quantile(values, 0.3)
            )
    return results
