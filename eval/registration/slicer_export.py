import json
import logging
import shutil
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
import torch

from data.registration_transforms import (
    transform_points_with_voxel_displacement,
    warp_label_map_with_voxel_displacement,
)


from eval.registration.slicer_bundle import write_slicer_bundle
from eval.registration.evaluations.trusted import landmark_tre


logger = logging.getLogger(__name__)


def _save_nifti(path, tensor, affine, dtype):
    """write one project tensor in its native xyz geometry."""
    array = tensor[0, 0].detach().cpu().numpy().astype(dtype)
    nib.save(
        nib.Nifti1Image(
            array,
            np.asarray(affine, dtype=np.float64),
        ),
        path,
    )


def _volume_support_bounds_world(volume, affine):
    """bound every nonzero voxel cell in world coordinates."""
    support = torch.nonzero(volume[0, 0].detach().cpu() != 0)
    assert support.shape[0] > 0, "Slicer moving-volume crop needs nonzero support"
    minimum = support.amin(dim=0).to(dtype=torch.float64) - 0.5
    maximum = support.amax(dim=0).to(dtype=torch.float64) + 0.5
    corners = torch.tensor(
        list(
            product(
                (minimum[0], maximum[0]),
                (minimum[1], maximum[1]),
                (minimum[2], maximum[2]),
            )
        ),
        dtype=torch.float64,
    )
    homogeneous = torch.cat(
        [corners, torch.ones_like(corners[:, :1])],
        dim=1,
    )
    world = homogeneous @ torch.as_tensor(affine, dtype=torch.float64).T
    return {
        "minimum_ras_mm": world[:, :3].amin(dim=0).tolist(),
        "maximum_ras_mm": world[:, :3].amax(dim=0).tolist(),
    }


def _union_support_bounds_world(states, margin_mm):
    """union every moving-stage support and add the requested margin."""
    return {
        "minimum_ras_mm": [
            min(
                state["moving_support_bounds_ras_mm"]["minimum_ras_mm"][axis]
                for state in states
            )
            - margin_mm
            for axis in range(3)
        ],
        "maximum_ras_mm": [
            max(
                state["moving_support_bounds_ras_mm"]["maximum_ras_mm"][axis]
                for state in states
            )
            + margin_mm
            for axis in range(3)
        ],
    }


def _crop_tensor_to_world_bounds(tensor, affine, bounds):
    """crop one xyz tensor to a world-space box and update its affine."""
    corners_world = torch.tensor(
        list(
            product(
                (
                    bounds["minimum_ras_mm"][0],
                    bounds["maximum_ras_mm"][0],
                ),
                (
                    bounds["minimum_ras_mm"][1],
                    bounds["maximum_ras_mm"][1],
                ),
                (
                    bounds["minimum_ras_mm"][2],
                    bounds["maximum_ras_mm"][2],
                ),
            )
        ),
        dtype=torch.float64,
    )
    homogeneous = torch.cat(
        [corners_world, torch.ones_like(corners_world[:, :1])],
        dim=1,
    )
    inverse_affine = torch.linalg.inv(
        torch.as_tensor(affine, dtype=torch.float64)
    )
    corners_voxel = (homogeneous @ inverse_affine.T)[:, :3]
    starts = torch.floor(corners_voxel.amin(dim=0) + 0.5).to(dtype=torch.int64)
    stops = torch.ceil(corners_voxel.amax(dim=0) + 0.5).to(dtype=torch.int64)
    spatial_size = torch.tensor(tensor.shape[2:], dtype=torch.int64)
    starts = torch.maximum(starts, torch.zeros_like(starts))
    stops = torch.minimum(stops, spatial_size)
    assert torch.all(stops > starts), "fixed-image crop is empty"
    spatial_slices = tuple(
        slice(int(start), int(stop))
        for start, stop in zip(starts, stops)
    )
    cropped = tensor[(slice(None), slice(None), *spatial_slices)]
    voxel_shift = torch.eye(4, dtype=torch.float64)
    voxel_shift[:3, 3] = starts.to(dtype=torch.float64)
    cropped_affine = torch.as_tensor(affine, dtype=torch.float64) @ voxel_shift
    return cropped, cropped_affine, spatial_slices


def _normalized_to_world(points, affine, spatial_size):
    """convert align-corners normalized xyz points to nifti ras millimetres."""
    points = points.detach().cpu().to(dtype=torch.float64)
    affine = torch.as_tensor(affine, dtype=torch.float64)
    half_fov = points.new_tensor(
        [(int(size) - 1.0) / 2.0 for size in spatial_size]
    )
    points_voxel = (points + 1.0) * half_fov
    homogeneous = torch.cat(
        [points_voxel, torch.ones_like(points_voxel[:, :1])],
        dim=1,
    )
    return (homogeneous @ affine.T)[:, :3]


def _world_to_normalized(points_world, affine, spatial_size):
    """convert nifti ras millimetres to align-corners normalized xyz points."""
    points_world = points_world.detach().cpu().to(dtype=torch.float64)
    inverse_affine = torch.linalg.inv(
        torch.as_tensor(affine, dtype=torch.float64)
    )
    homogeneous = torch.cat(
        [points_world, torch.ones_like(points_world[:, :1])],
        dim=1,
    )
    points_voxel = (homogeneous @ inverse_affine.T)[:, :3]
    half_fov = points_world.new_tensor(
        [(int(size) - 1.0) / 2.0 for size in spatial_size]
    )
    return points_voxel / half_fov - 1.0


def _landmark_points_world(sample, displacement, evaluation_format):
    """return fixed, original moving, and warped moving landmarks in ras mm."""
    fixed_size = tuple(int(value) for value in sample["fixed"].shape[2:])
    moving_size = tuple(int(value) for value in sample["moving"].shape[2:])
    if evaluation_format == "curious2018":
        assert sample["metadata"]["moving_resampled_to_fixed_grid"] is True
        moving_world = torch.as_tensor(
            sample["metadata"]["reference_landmarks_world"],
            dtype=torch.float64,
        )
        fixed_world = torch.as_tensor(
            sample["metadata"]["target_landmarks_world"],
            dtype=torch.float64,
        )
        moving_normalized = _world_to_normalized(
            moving_world,
            sample["fixed_nifti_affine"],
            fixed_size,
        ).to(dtype=displacement.dtype)
    else:
        moving_normalized = sample["reference_landmarks"].detach().cpu()
        fixed_world = _normalized_to_world(
            sample["target_landmarks"],
            sample["fixed_nifti_affine"],
            fixed_size,
        )
        moving_world = _normalized_to_world(
            moving_normalized,
            sample["moving_nifti_affine"],
            moving_size,
        )
    warped_normalized = transform_points_with_voxel_displacement(
        moving_normalized.to(dtype=displacement.dtype),
        displacement.detach().cpu(),
    )
    warped_world = _normalized_to_world(
        warped_normalized,
        sample["fixed_nifti_affine"],
        fixed_size,
    )
    assert fixed_world.shape == moving_world.shape == warped_world.shape
    return fixed_world, moving_world, warped_world


def _landmark_payload(fixed_world, moving_world):
    """serialize one moving landmark state and its target errors."""
    errors = torch.linalg.vector_norm(moving_world - fixed_world, dim=1)
    return {
        "fixed_ras_mm": fixed_world.tolist(),
        "moving_ras_mm": moving_world.tolist(),
        "tre_mm": errors.tolist(),
        "tre_mean_mm": float(errors.mean().item()),
        "tre_median_mm": float(errors.median().item()),
    }


def _trusted_landmark_payload(sample, displacement, inverse_cfg):
    """approximate the US target's CT position for display, never for scoring."""
    affine = sample["fixed_nifti_affine"].cpu().numpy().astype(np.float64)
    field = displacement.detach().cpu().numpy().astype(np.float64)
    metadata = sample["metadata"]
    initial = np.asarray(metadata["initial_us_to_ct_world"], dtype=np.float64)
    us_point = np.asarray(metadata["us_landmarks_world"], dtype=np.float64)[0]
    target = (np.linalg.inv(affine) @ initial @ np.r_[us_point, 1])[:3]
    upper = np.asarray(field.shape[1:]) - 1.0

    def residual(point):
        offset = np.asarray([
            map_coordinates(channel, point[:, None], order=1, mode="nearest", prefilter=False)[0]
            for channel in field
        ])
        return affine[:3, :3] @ (point + offset - target)

    fit = least_squares(
        residual, np.clip(target, 0, upper), bounds=(np.zeros(3), upper),
        max_nfev=int(inverse_cfg.max_evaluations),
        ftol=float(inverse_cfg.convergence_tolerance),
        xtol=float(inverse_cfg.convergence_tolerance),
        gtol=float(inverse_cfg.convergence_tolerance),
    )
    inverse_residual = float(np.linalg.norm(residual(fit.x)))
    marker = (affine @ np.r_[fit.x, 1])[:3]
    fixed_point = np.asarray(metadata["ct_landmarks_world"], dtype=np.float64)[0]
    # Connector coordinates are CT-space positions, but colors/tables show the
    # real US-space TRE. Their displayed line length is not that reported TRE.
    tre = landmark_tre(metadata, affine, field)
    return {
        "fixed_ras_mm": [fixed_point.tolist()], "moving_ras_mm": [marker.tolist()],
        "tre_mm": [tre], "tre_mean_mm": tre, "tre_median_mm": tre,
        "tre_space": "native_us_world_mm", "marker_is_approximate": True,
        "inverse_residual_mm": inverse_residual,
        "inverse_converged": bool(fit.success and inverse_residual <= float(inverse_cfg.residual_tolerance_mm)),
    }


def _dice_payload(fixed_labels, moving_labels):
    """compute foreground-label dice for one visualized state."""
    labels = torch.unique(fixed_labels)
    labels = labels[labels != 0]
    assert labels.numel() > 0, "segmentation visualization needs foreground labels"
    dice_by_label = {}
    for label in labels:
        fixed_mask = fixed_labels == label
        moving_mask = moving_labels == label
        overlap = 2 * (fixed_mask & moving_mask).sum()
        denominator = fixed_mask.sum() + moving_mask.sum()
        dice_by_label[str(int(label))] = float(overlap / denominator)
    return {
        "dice_mean": float(np.mean(list(dice_by_label.values()))),
        "dice_by_label": dice_by_label,
    }


def _state_payload(
    staging_dir,
    sample,
    state_id,
    display_name,
    moving,
    displacement,
    evaluation_format,
    evaluation_metrics,
    slicer_cfg,
):
    """write one optimizer state and return its Slicer manifest entry."""
    image_path = staging_dir / f"moving_{state_id}.nii.gz"
    _save_nifti(
        image_path,
        moving,
        sample["fixed_nifti_affine"],
        np.float32,
    )
    payload = {
        "id": state_id,
        "name": display_name,
        "moving_volume": image_path.name,
        "moving_support_bounds_ras_mm": _volume_support_bounds_world(
            moving,
            sample["fixed_nifti_affine"],
        ),
        "evaluation_metrics": evaluation_metrics,
    }
    has_fixed_labels = "fixed_label_map" in sample
    has_moving_labels = "moving_label_map" in sample
    assert has_fixed_labels == has_moving_labels, (
        "Slicer export needs both fixed and moving label maps"
    )
    if has_fixed_labels:
        warped_labels = warp_label_map_with_voxel_displacement(
            sample["moving_label_map"].detach().cpu(),
            displacement.detach().cpu(),
        )
        label_path = staging_dir / f"moving_segmentation_{state_id}.nii.gz"
        _save_nifti(
            label_path,
            warped_labels,
            sample["fixed_nifti_affine"],
            np.int16,
        )
        payload["moving_segmentation"] = label_path.name
        payload["segmentation_metrics"] = _dice_payload(
            sample["fixed_label_map"],
            warped_labels,
        )
    if evaluation_format == "trusted":
        payload["landmarks"] = _trusted_landmark_payload(sample, displacement, slicer_cfg.landmark_inverse)
    elif "reference_landmarks" in sample and "target_landmarks" in sample:
        fixed_world, _, warped_world = _landmark_points_world(
            sample,
            displacement,
            evaluation_format,
        )
        payload["landmarks"] = _landmark_payload(fixed_world, warped_world)
    return payload


def _unregistered_state(staging_dir, sample, evaluation_format, slicer_cfg):
    """write the original moving image, labels, and landmarks."""
    moving_path = staging_dir / "moving_unregistered.nii.gz"
    _save_nifti(
        moving_path,
        sample["moving"],
        sample["moving_nifti_affine"],
        np.float32,
    )
    payload = {
        "id": "unregistered",
        "name": "00 Unregistered",
        "moving_volume": moving_path.name,
        "moving_support_bounds_ras_mm": _volume_support_bounds_world(
            sample["moving"],
            sample["moving_nifti_affine"],
        ),
        "evaluation_metrics": {},
    }
    has_fixed_labels = "fixed_label_map" in sample
    has_moving_labels = "moving_label_map" in sample
    assert has_fixed_labels == has_moving_labels, (
        "Slicer export needs both fixed and moving label maps"
    )
    if has_fixed_labels:
        label_path = staging_dir / "moving_segmentation_unregistered.nii.gz"
        _save_nifti(
            label_path,
            sample["moving_label_map"],
            sample["moving_nifti_affine"],
            np.int16,
        )
        payload["moving_segmentation"] = label_path.name
        payload["segmentation_metrics"] = _dice_payload(
            sample["fixed_label_map"],
            sample["moving_label_map"],
        )
    if evaluation_format == "trusted":
        zero_displacement = torch.zeros((3, *sample["fixed"].shape[2:]), dtype=torch.float32)
        payload["landmarks"] = _trusted_landmark_payload(sample, zero_displacement, slicer_cfg.landmark_inverse)
    elif "reference_landmarks" in sample and "target_landmarks" in sample:
        zero_displacement = torch.zeros(
            (3, *sample["fixed"].shape[2:]),
            dtype=torch.float32,
        )
        fixed_world, moving_world, _ = _landmark_points_world(
            sample,
            zero_displacement,
            evaluation_format,
        )
        payload["landmarks"] = _landmark_payload(fixed_world, moving_world)
    return payload


def _write_manifest(
    staging_dir,
    sample,
    solution,
    history,
    debug_warped,
    debug_metrics,
    final_metrics,
    evaluation_format,
    slicer_cfg,
):
    """write all portable source assets and the scene-build manifest."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    fixed_path = staging_dir / "fixed.nii.gz"
    manifest = {
        "schema_version": 1,
        "sample_id": str(sample["sample_id"]),
        "required_slicer_version": str(slicer_cfg.required_version),
        "fixed_volume": fixed_path.name,
        "interface": {
            "foreground_opacity": float(slicer_cfg.foreground_opacity),
            "moving_slice_color_node": str(slicer_cfg.moving_slice_color_node),
            "fixed_crop_margin_mm": float(slicer_cfg.fixed_crop_margin_mm),
            "segmentation_opacity_3d": float(slicer_cfg.segmentation_opacity_3d),
            "landmark_glyph_type": str(slicer_cfg.landmark_glyph_type),
            "landmark_glyph_scale_mm": float(slicer_cfg.landmark_glyph_scale_mm),
            "landmark_label_scale": float(slicer_cfg.landmark_label_scale),
            "landmark_occluded_opacity": float(slicer_cfg.landmark_occluded_opacity),
            "connector_radius_mm": float(slicer_cfg.connector_radius_mm),
            "tre_color_range_mm": float(slicer_cfg.tre_color_range_mm),
            "connector_overlay": {
                "enabled": bool(slicer_cfg.connector_overlay.enabled),
                "color": [float(value) for value in slicer_cfg.connector_overlay.color],
                "line_diameter_mm": float(
                    slicer_cfg.connector_overlay.line_diameter_mm
                ),
                "opacity": float(slicer_cfg.connector_overlay.opacity),
                "occluded_opacity": float(slicer_cfg.connector_overlay.occluded_opacity),
            },
            "camera_dolly": float(slicer_cfg.camera_dolly),
            "volume_rendering": {
                "enabled": bool(slicer_cfg.volume_rendering.enabled),
                "fixed_preset": str(slicer_cfg.volume_rendering.fixed_preset),
                "moving_preset": str(slicer_cfg.volume_rendering.moving_preset),
                "fixed_visible": bool(slicer_cfg.volume_rendering.fixed_visible),
                "moving_visible": bool(slicer_cfg.volume_rendering.moving_visible),
                "opacity_scale": float(slicer_cfg.volume_rendering.opacity_scale),
            },
        },
        "states": [
            _unregistered_state(staging_dir, sample, evaluation_format, slicer_cfg)
        ],
    }
    metrics_by_step = {int(row["step"]): row for row in debug_metrics}
    history_by_step = {int(row["step"]): row for row in history}
    for state_index, snapshot in enumerate(debug_warped, start=1):
        step = int(snapshot["step"])
        history_row = history_by_step[step]
        manifest["states"].append(
            _state_payload(
                staging_dir=staging_dir,
                sample=sample,
                state_id=f"step_{step:04d}",
                display_name=(
                    f"{state_index:02d} Step {step:04d} | "
                    f"{history_row['stage']}"
                ),
                moving=snapshot["warped_moving"],
                displacement=snapshot["displacement"],
                evaluation_format=evaluation_format,
                evaluation_metrics=metrics_by_step[step],
                slicer_cfg=slicer_cfg,
            )
        )

    final_step = int(history[-1]["step"])
    if len(debug_warped) == 0 or int(debug_warped[-1]["step"]) != final_step:
        manifest["states"].append(
            _state_payload(
                staging_dir=staging_dir,
                sample=sample,
                state_id="final",
                display_name=f"{len(manifest['states']):02d} Final",
                moving=solution["warped_moving"],
                displacement=solution["displacement"],
                evaluation_format=evaluation_format,
                evaluation_metrics=final_metrics,
                slicer_cfg=slicer_cfg,
            )
        )
    else:
        manifest["states"][-1]["name"] = (
            f"{len(manifest['states']) - 1:02d} Final | Step {final_step:04d}"
        )
        manifest["states"][-1]["evaluation_metrics"] = final_metrics

    if evaluation_format == "trusted":
        for state in manifest["states"]:
            landmarks = state["landmarks"]
            status = "approximate" if landmarks["inverse_converged"] else "UNRELIABLE"
            state["name"] += (
                f" | {status} landmark, inverse residual {landmarks['inverse_residual_mm']:.3f} mm"
                f" | TRE in US space"
            )

    fixed_crop_bounds = _union_support_bounds_world(
        manifest["states"],
        slicer_cfg.fixed_crop_margin_mm,
    )
    fixed, fixed_affine, fixed_crop_slices = _crop_tensor_to_world_bounds(
        sample["fixed"],
        sample["fixed_nifti_affine"],
        fixed_crop_bounds,
    )
    _save_nifti(fixed_path, fixed, fixed_affine, np.float32)
    manifest["fixed_crop_bounds_ras_mm"] = fixed_crop_bounds
    if "fixed_label_map" in sample:
        fixed_segmentation_path = staging_dir / "fixed_segmentation.nii.gz"
        fixed_labels = sample["fixed_label_map"][(
            slice(None),
            slice(None),
            *fixed_crop_slices,
        )]
        _save_nifti(
            fixed_segmentation_path,
            fixed_labels,
            fixed_affine,
            np.int16,
        )
        manifest["fixed_segmentation"] = fixed_segmentation_path.name

    manifest_path = staging_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def export_slicer_project(
    visualization_dir,
    sample,
    solution,
    history,
    debug_warped,
    debug_metrics,
    final_metrics,
    evaluation_format,
    slicer_cfg,
):
    """package one registration review scene as a Slicer MRB project."""
    if not slicer_cfg.enabled:
        return
    visualization_dir = Path(visualization_dir)
    staging_dir = visualization_dir / "slicer_staging"
    manifest_path = _write_manifest(
        staging_dir=staging_dir,
        sample=sample,
        solution=solution,
        history=history,
        debug_warped=debug_warped,
        debug_metrics=debug_metrics,
        final_metrics=final_metrics,
        evaluation_format=evaluation_format,
        slicer_cfg=slicer_cfg,
    )
    if not slicer_cfg.package_project:
        assert slicer_cfg.keep_staging, (
            "unpackaged Slicer export must keep its staging assets"
        )
        logger.info(
            f"Wrote portable Slicer staging project sample={sample['sample_id']} "
            f"path={staging_dir}"
        )
        return
    output_path = visualization_dir / str(slicer_cfg.project_filename)
    logger.info(
        f"Writing Slicer bundle sample={sample['sample_id']} path={output_path}"
    )
    write_slicer_bundle(manifest_path, output_path)
    if not slicer_cfg.keep_staging:
        shutil.rmtree(staging_dir)
