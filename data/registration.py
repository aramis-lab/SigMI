import hashlib
import json
import logging
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock
from omegaconf import OmegaConf

from data.dataset import materialize_nifti_dataset, reset_cache
from data.registration_transforms import (
    load_foreground_mask,
    load_native_nifti_tensor,
    transform_points,
    upsample_displacement,
    warp_image,
)
from utils.offline_logging import write_json


logger = logging.getLogger(__name__)


def _rotation_matrix(angles):
    rz, ry, rx = angles
    cz, sz = np.cos(rz), np.sin(rz)
    cy, sy = np.cos(ry), np.sin(ry)
    cx, sx = np.cos(rx), np.sin(rx)
    rot_z = np.asarray(
        [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rot_y = np.asarray(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]],
        dtype=np.float32,
    )
    rot_x = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]],
        dtype=np.float32,
    )
    return rot_z @ rot_y @ rot_x


def _sample_affine(rng, gen_cfg, transform_type):
    rotation_width = np.deg2rad(float(gen_cfg.max_rotation_deg))
    rotation = _rotation_matrix(rng.uniform(-rotation_width, rotation_width, 3))
    translation = rng.uniform(
        -float(gen_cfg.max_translation_norm),
        float(gen_cfg.max_translation_norm),
        3,
    ).astype(np.float32)

    linear = rotation
    if transform_type in ["affine", "deformable"]:
        scale = 1.0 + rng.uniform(
            -float(gen_cfg.max_scale_delta),
            float(gen_cfg.max_scale_delta),
            3,
        ).astype(np.float32)
        shear_values = rng.uniform(
            -float(gen_cfg.max_shear),
            float(gen_cfg.max_shear),
            6,
        ).astype(np.float32)
        shear = np.asarray(
            [
                [1.0, shear_values[0], shear_values[1]],
                [shear_values[2], 1.0, shear_values[3]],
                [shear_values[4], shear_values[5], 1.0],
            ],
            dtype=np.float32,
        )
        linear = rotation @ shear @ np.diag(scale)

    affine = np.eye(4, dtype=np.float32)
    affine[:3, :3] = linear
    affine[:3, 3] = translation
    return affine


def _sample_displacement(rng, gen_cfg, transform_type):
    if transform_type != "deformable":
        return None
    control_grid_shape = tuple(int(v) for v in gen_cfg.control_grid_shape)
    displacement = rng.normal(0.0, 1.0, (*control_grid_shape, 3)).astype(np.float32)
    norm = np.linalg.norm(displacement, axis=-1, keepdims=True)
    displacement = displacement / np.maximum(norm, 1e-6)
    scales = rng.uniform(
        0.0,
        float(gen_cfg.max_displacement_norm),
        (*control_grid_shape, 1),
    )
    return (displacement * scales).astype(np.float32)


def _load_native_mask(path):
    return load_foreground_mask(path)[0, 0].numpy()


def _normalized_xyz(indices_xyz, spatial_size):
    x_size, y_size, z_size = (float(v) for v in spatial_size)
    x = indices_xyz[:, 0].astype(np.float32)
    y = indices_xyz[:, 1].astype(np.float32)
    z = indices_xyz[:, 2].astype(np.float32)
    return np.stack(
        [
            x / (x_size - 1.0) * 2.0 - 1.0,
            y / (y_size - 1.0) * 2.0 - 1.0,
            z / (z_size - 1.0) * 2.0 - 1.0,
        ],
        axis=1,
    ).astype(np.float32)


def _sample_landmarks(rng, gen_cfg, mask):
    n_landmarks = int(gen_cfg.n_landmarks)
    foreground_xyz = np.argwhere(mask)
    assert len(foreground_xyz) >= n_landmarks, (
        f"registration mask has fewer foreground voxels than landmarks: "
        f"foreground={len(foreground_xyz)}, landmarks={n_landmarks}"
    )
    choice = rng.choice(len(foreground_xyz), size=n_landmarks, replace=False)
    return _normalized_xyz(foreground_xyz[choice], mask.shape)


def _native_tensor_spatial_size(path):
    image_shape = nib.load(Path(path)).shape
    assert len(image_shape) == 3, f"registration expects 3d images, got {image_shape}"
    return tuple(int(value) for value in image_shape)


def _dense_displacement_at_points(points, control_displacement, spatial_size):
    if control_displacement is None:
        return np.zeros_like(points, dtype=np.float32)
    dense = upsample_displacement(control_displacement, spatial_size)
    displacement_channels = dense.permute(3, 0, 1, 2)[None]
    point_grid = (
        torch.as_tensor(points, dtype=torch.float32)
        .flip(1)
        .view(1, -1, 1, 1, 3)
    )
    sampled = F.grid_sample(
        displacement_channels,
        point_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled[0, :, :, 0, 0].t().numpy()


def _index_from_normalized(values, size):
    values = np.asarray(values, dtype=np.float32)
    return (values + 1.0) * 0.5 * float(size - 1)


def _voxel_xyz_from_normalized(points, spatial_size):
    x_size, y_size, z_size = spatial_size
    x = _index_from_normalized(points[:, 0], x_size)
    y = _index_from_normalized(points[:, 1], y_size)
    z = _index_from_normalized(points[:, 2], z_size)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _landmark_colors(n_landmarks):
    tab20_rgb = np.asarray(
        [
            [31, 119, 180],
            [174, 199, 232],
            [255, 127, 14],
            [255, 187, 120],
            [44, 160, 44],
            [152, 223, 138],
            [214, 39, 40],
            [255, 152, 150],
            [148, 103, 189],
            [197, 176, 213],
            [140, 86, 75],
            [196, 156, 148],
            [227, 119, 194],
            [247, 182, 210],
            [127, 127, 127],
            [199, 199, 199],
            [188, 189, 34],
            [219, 219, 141],
            [23, 190, 207],
            [158, 218, 229],
        ],
        dtype=np.uint8,
    )
    return tab20_rgb[np.arange(n_landmarks) % len(tab20_rgb)]


def _landmark_label_volume(points, spatial_size, radius):
    volume = np.zeros(tuple(int(v) for v in spatial_size), dtype=np.int16)
    voxel_xyz = np.rint(_voxel_xyz_from_normalized(points, spatial_size)).astype(
        np.int64
    )
    x_size, y_size, z_size = (int(v) for v in spatial_size)
    radius = int(radius)
    offsets = np.asarray(
        [
            [dx, dy, dz]
            for dx in range(-radius, radius + 1)
            for dy in range(-radius, radius + 1)
            for dz in range(-radius, radius + 1)
            if dz * dz + dy * dy + dx * dx <= radius * radius
        ],
        dtype=np.int64,
    )
    in_bounds = []
    for landmark_idx, (x, y, z) in enumerate(voxel_xyz, start=1):
        center_xyz = np.asarray([x, y, z], dtype=np.int64)
        locations = center_xyz + offsets
        valid = (
            (locations[:, 0] >= 0)
            & (locations[:, 0] < x_size)
            & (locations[:, 1] >= 0)
            & (locations[:, 1] < y_size)
            & (locations[:, 2] >= 0)
            & (locations[:, 2] < z_size)
        )
        in_bounds.append(bool(valid.any()))
        volume[tuple(locations[valid].T)] = int(landmark_idx)
    return volume, np.asarray(in_bounds, dtype=bool)


def _preview_image_volume(image):
    return image.detach().cpu()[0, 0].numpy().astype(np.float32)


def _ordered_rows_by_transform(rows, transform_types):
    rows_by_transform = {row["transform_type"]: row for row in rows}
    assert set(rows_by_transform) == set(transform_types), (
        f"preview case must contain exactly the requested transforms: "
        f"got={sorted(rows_by_transform)}, expected={list(transform_types)}"
    )
    return [rows_by_transform[transform_type] for transform_type in transform_types]


def _save_nifti_volume(path, volume_xyz, reference_image, dtype):
    volume_xyz = np.asarray(volume_xyz).astype(dtype)
    header = reference_image.header.copy()
    header.set_data_dtype(np.dtype(dtype))
    header.set_data_shape(volume_xyz.shape)
    image = nib.Nifti1Image(volume_xyz, reference_image.affine, header)
    image = nib.as_closest_canonical(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, path)


def _save_case_preview_niftis(case_dir, rows, gen_cfg):
    ordered_rows = _ordered_rows_by_transform(rows, gen_cfg.transform_types)
    first_row = ordered_rows[0]
    fixed_path = first_row["fixed_path"]
    moving_path = first_row["moving_path"]
    mask_path = first_row["mask_path"]

    fixed, _, _ = load_native_nifti_tensor(fixed_path)
    moving_undeformed, _, _ = load_native_nifti_tensor(moving_path)
    assert fixed.shape == moving_undeformed.shape, "preview expects paired native shapes"
    spatial_size = fixed.shape[2:]
    mask = _load_native_mask(mask_path)
    assert mask.shape == tuple(spatial_size), (
        f"preview mask shape must match image shape: mask={mask.shape}, "
        f"image={spatial_size}"
    )

    visualization_landmarks = int(gen_cfg.visualization_landmarks)
    landmark_radius = int(gen_cfg.visualization_landmark_radius_vox)
    reference_image = nib.load(Path(fixed_path))
    case_dir.mkdir(parents=True, exist_ok=True)
    volumes = []

    def save_volume(name, volume_xyz, dtype):
        filename = f"{name}.nii.gz"
        _save_nifti_volume(case_dir / filename, volume_xyz, reference_image, dtype)
        volumes.append({"name": name, "file": filename})

    save_volume("fixed", _preview_image_volume(fixed), np.float32)
    save_volume("foreground_mask", mask.astype(np.uint8), np.uint8)
    save_volume(
        "moving_undeformed",
        _preview_image_volume(moving_undeformed),
        np.float32,
    )

    landmark_metadata = {}
    first_reference_landmarks = np.asarray(
        ordered_rows[0]["reference_landmarks"],
        dtype=np.float32,
    )[:visualization_landmarks]
    first_reference_labels, first_reference_in_bounds = _landmark_label_volume(
        first_reference_landmarks,
        spatial_size,
        landmark_radius,
    )
    save_volume("reference_landmarks", first_reference_labels, np.int16)

    for row in ordered_rows:
        transform_type = row["transform_type"]
        moving_affine = torch.tensor(row["moving_warp_affine"], dtype=torch.float32)
        moving_disp = upsample_displacement(
            row["moving_warp_displacement"],
            spatial_size,
        )
        moving = warp_image(moving_undeformed, moving_affine, moving_disp)
        save_volume(
            f"{transform_type}_moving",
            _preview_image_volume(moving),
            np.float32,
        )

        reference_landmarks = np.asarray(
            row["reference_landmarks"],
            dtype=np.float32,
        )[:visualization_landmarks]
        assert np.allclose(reference_landmarks, first_reference_landmarks), (
            "preview rows for one case must share reference landmarks"
        )
        target_landmarks = np.asarray(
            row["target_landmarks"],
            dtype=np.float32,
        )[:visualization_landmarks]
        target_labels, target_in_bounds = _landmark_label_volume(
            target_landmarks,
            spatial_size,
            landmark_radius,
        )
        save_volume(
            f"{transform_type}_target_landmarks",
            target_labels,
            np.int16,
        )
        landmark_metadata[transform_type] = {
            "reference_landmarks_normalized_xyz": reference_landmarks.tolist(),
            "target_landmarks_normalized_xyz": target_landmarks.tolist(),
            "reference_landmarks_voxel_xyz": _voxel_xyz_from_normalized(
                reference_landmarks,
                spatial_size,
            ).tolist(),
            "target_landmarks_voxel_xyz": _voxel_xyz_from_normalized(
                target_landmarks,
                spatial_size,
            ).tolist(),
            "reference_landmark_in_bounds": first_reference_in_bounds.tolist(),
            "target_landmark_in_bounds": target_in_bounds.tolist(),
        }

    metadata = {
        "format": "artificial_registration_preview_nifti_dir_v1",
        "sample_id": first_row["base_sample_index"],
        "orig_id": first_row["orig_id"],
        "coordinate_space": first_row["coordinate_space"],
        "spatial_size_xyz": [int(v) for v in spatial_size],
        "volume_axis": "x_y_z",
        "volume_orientation": "RAS",
        "landmark_voxel_coordinate_space": "native_xyz",
        "volumes": volumes,
        "transform_types": list(gen_cfg.transform_types),
        "landmark_label_values": {
            str(i + 1): {
                "landmark_index": i,
                "rgb": color.tolist(),
            }
            for i, color in enumerate(_landmark_colors(visualization_landmarks))
        },
        "landmarks": landmark_metadata,
    }
    write_json(case_dir / "metadata.json", metadata)


def _row_for_sample(
    gen_cfg,
    sample,
    sample_index,
    transform_type,
    rng,
    spatial_size,
    reference_landmarks,
):
    fixed_path = Path(sample["modality_paths"]["c1"])
    moving_path = Path(sample["modality_paths"]["c2"])
    mask_path = Path(sample["modality_paths"]["foreground_mask"])

    target_affine = _sample_affine(rng, gen_cfg, transform_type)
    moving_warp_affine = np.linalg.inv(target_affine).astype(np.float32)
    target_displacement = _sample_displacement(rng, gen_cfg, transform_type)
    moving_displacement = None if target_displacement is None else -target_displacement

    target_landmarks = transform_points(
        torch.tensor(reference_landmarks),
        torch.tensor(target_affine),
    ).numpy()
    target_landmarks = target_landmarks + _dense_displacement_at_points(
        reference_landmarks,
        target_displacement,
        spatial_size,
    )

    sample_id = f"{sample['id']}_{transform_type}"
    return {
        "sample_id": sample_id,
        "base_sample_index": int(sample_index),
        "orig_id": sample["orig_id"],
        "category": sample["category"],
        "transform_type": transform_type,
        "fixed_path": str(fixed_path),
        "moving_path": str(moving_path),
        "mask_path": str(mask_path),
        "coordinate_space": "native_normalized_xyz",
        "target_affine": target_affine.tolist(),
        "moving_warp_affine": moving_warp_affine.tolist(),
        "target_displacement": (
            None if target_displacement is None else target_displacement.tolist()
        ),
        "moving_warp_displacement": (
            None if moving_displacement is None else moving_displacement.tolist()
        ),
        "reference_landmarks": reference_landmarks.tolist(),
        "target_landmarks": target_landmarks.tolist(),
    }


def materialize_registration_dataset(data_cfg, split, samples, fingerprint):
    """materialize one artificial registration benchmark from canonical NIfTIs."""
    gen_cfg = data_cfg.registration
    rng = np.random.default_rng(int(gen_cfg.seed))
    output_dir = Path(gen_cfg.output_dir) / split
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if gen_cfg.n_samples is not None:
        samples = samples[: int(gen_cfg.n_samples)]

    n_written = 0
    sample_files = []
    spatial_size_by_fixed_path = {}
    n_preview_cases = int(gen_cfg.visualization_n_cases)
    preview_rows_by_sample_index = {
        sample_index: []
        for sample_index in range(min(n_preview_cases, len(samples)))
    }
    for sample_index, sample in enumerate(samples):
        fixed_path = Path(sample["modality_paths"]["c1"])
        mask_path = Path(sample["modality_paths"]["foreground_mask"])
        spatial_size = spatial_size_by_fixed_path.setdefault(
            fixed_path,
            _native_tensor_spatial_size(fixed_path),
        )
        mask = _load_native_mask(mask_path)
        assert mask.shape == tuple(spatial_size), (
            f"registration mask shape must match image shape: mask={mask.shape}, "
            f"image={spatial_size}"
        )
        reference_landmarks = _sample_landmarks(rng, gen_cfg, mask)
        for transform_type in gen_cfg.transform_types:
            row = _row_for_sample(
                gen_cfg,
                sample,
                sample_index,
                transform_type,
                rng,
                spatial_size,
                reference_landmarks,
            )
            sample_file = f"{row['sample_id']}.json"
            write_json(output_dir / sample_file, row)
            sample_files.append(sample_file)
            n_written += 1
            if sample_index in preview_rows_by_sample_index:
                preview_rows_by_sample_index[sample_index].append(row)

    for preview_rows in preview_rows_by_sample_index.values():
        first_row = preview_rows[0]
        _save_case_preview_niftis(
            output_dir / "previews" / f"{first_row['base_sample_index']}",
            preview_rows,
            gen_cfg,
        )

    write_json(
        output_dir / "metadata.yaml",
        {
            "format": "artificial_registration_dataset_v2",
            "fingerprint": fingerprint,
            "data_name": data_cfg.name,
            "split": split,
            "num_source_samples": len(samples),
            "num_registration_samples": n_written,
            "sample_files": sample_files,
        },
    )
    logger.info(f"Wrote {n_written} registration samples to {output_dir}")
    return output_dir


def _registration_fingerprint(data_cfg, split, source_fingerprint):
    registration = OmegaConf.to_container(data_cfg.registration, resolve=True)
    del registration["output_dir"]
    del registration["force_overwrite"]
    payload = {
        "source_fingerprint": source_fingerprint,
        "registration": registration,
        "coordinate_convention": "xyz",
        "split": split,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def ensure_registration_dataset(data_cfg, seed, split):
    """return a registration set, materializing it through the shared data API."""
    output_dir = Path(data_cfg.registration.output_dir) / split
    metadata_path = output_dir / "metadata.yaml"
    lock_path = output_dir.parent / f"{output_dir.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_path):
        reset_cache(data_cfg)
        samples = materialize_nifti_dataset(
            data_cfg,
            seed=seed,
            split=split,
            resample_each_access=False,
        )
        source_manifest_path = (
            Path(data_cfg.materialization.output_dir) / split / "manifest.json"
        )
        source_manifest = json.loads(source_manifest_path.read_text())
        fingerprint = _registration_fingerprint(
            data_cfg,
            split,
            source_manifest["fingerprint"],
        )
        if metadata_path.exists() and not data_cfg.registration.force_overwrite:
            metadata = json.loads(metadata_path.read_text())
            sample_files_exist = all(
                (output_dir / sample_file).exists()
                for sample_file in metadata["sample_files"]
            )
            if metadata["fingerprint"] == fingerprint and sample_files_exist:
                return output_dir
        return materialize_registration_dataset(
            data_cfg,
            split=split,
            samples=samples,
            fingerprint=fingerprint,
        )
