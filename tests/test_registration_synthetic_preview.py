import json
from pathlib import Path

import nibabel as nib
import numpy as np
from omegaconf import OmegaConf

from data.registration import (
    _landmark_colors,
    _landmark_label_volume,
    _ordered_rows_by_transform,
    _row_for_sample,
    _save_case_preview_niftis,
    _save_nifti_volume,
    _voxel_xyz_from_normalized,
    ensure_registration_dataset,
)


def test_landmark_label_volume_materializes_full_3d_points():
    spatial_size = (5, 6, 7)
    landmarks = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )

    labels, in_bounds = _landmark_label_volume(
        landmarks,
        spatial_size=spatial_size,
        radius=0,
    )

    assert labels.shape == spatial_size
    assert in_bounds.tolist() == [True, True, True]
    assert labels[0, 0, 0] == 1.0
    assert labels[2, 2, 3] == 2.0
    assert labels[4, 5, 6] == 3.0


def test_landmark_label_volume_tracks_out_of_bounds_points():
    landmarks = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    labels, in_bounds = _landmark_label_volume(
        landmarks,
        spatial_size=(5, 6, 7),
        radius=1,
    )

    assert in_bounds.tolist() == [True, False]
    assert 1.0 in labels
    assert 2.0 not in labels


def test_ordered_rows_by_transform_requires_every_transform():
    rows = [
        {"transform_type": "deformable"},
        {"transform_type": "rigid"},
        {"transform_type": "affine"},
    ]

    ordered = _ordered_rows_by_transform(rows, ["rigid", "affine", "deformable"])

    assert [row["transform_type"] for row in ordered] == [
        "rigid",
        "affine",
        "deformable",
    ]


def test_voxel_xyz_from_normalized_uses_xyz_order():
    points = np.asarray([[-1.0, 0.0, 1.0]], dtype=np.float32)

    voxel_xyz = _voxel_xyz_from_normalized(points, spatial_size=(5, 7, 9))

    np.testing.assert_allclose(voxel_xyz, np.asarray([[0.0, 3.0, 4.0]]))


def test_landmark_colors_are_rgb_uint8():
    colors = _landmark_colors(25)

    assert colors.shape == (25, 3)
    assert colors.dtype == np.uint8
    np.testing.assert_array_equal(colors[0], colors[20])


def test_save_nifti_volume_uses_canonical_ras_orientation(tmp_path):
    native_xyz = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    native_zyx = native_xyz.transpose(2, 1, 0)
    native_affine = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    reference_image = nib.Nifti1Image(native_xyz, native_affine)
    output_path = tmp_path / "canonical.nii.gz"

    _save_nifti_volume(output_path, native_zyx, reference_image, np.float32)

    saved = nib.load(output_path)
    assert nib.aff2axcodes(saved.affine) == ("R", "A", "S")
    np.testing.assert_array_equal(
        np.asarray(saved.dataobj),
        np.flip(native_xyz, axis=2),
    )


def test_rows_reuse_one_reference_landmark_set_per_case(tmp_path):
    gen_cfg = OmegaConf.create(
        {
            "max_rotation_deg": 12.0,
            "max_translation_norm": 0.18,
            "max_scale_delta": 0.08,
            "max_shear": 0.05,
            "control_grid_shape": [2, 2, 2],
            "max_displacement_norm": 0.08,
        }
    )
    sample = {
        "id": "0",
        "orig_id": "case-0",
        "category": "default",
        "modality_paths": {
            "c1": str(tmp_path / "fixed.nii.gz"),
            "c2": str(tmp_path / "moving.nii.gz"),
            "foreground_mask": str(tmp_path / "mask.nii.gz"),
        },
    }
    reference_landmarks = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    rng = np.random.default_rng(7)

    rows = [
        _row_for_sample(
            gen_cfg,
            sample,
            sample_index=0,
            transform_type=transform_type,
            rng=rng,
            spatial_size=(5, 6, 7),
            reference_landmarks=reference_landmarks,
        )
        for transform_type in ["rigid", "affine", "deformable"]
    ]

    for row in rows:
        np.testing.assert_allclose(row["reference_landmarks"], reference_landmarks)


def test_save_case_preview_niftis_writes_requested_files(tmp_path):
    affine = np.eye(4, dtype=np.float32)
    shape_xyz = (7, 6, 5)
    fixed = np.arange(np.prod(shape_xyz), dtype=np.float32).reshape(shape_xyz)
    moving = fixed[::-1].copy()
    mask = np.zeros(shape_xyz, dtype=np.float32)
    mask[1:6, 1:5, 1:4] = 1.0
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(fixed, affine), fixed_path)
    nib.save(nib.Nifti1Image(moving, affine), moving_path)
    nib.save(nib.Nifti1Image(mask, affine), mask_path)

    rows = []
    for transform_type in ["rigid", "affine", "deformable"]:
        rows.append(
            {
                "base_sample_index": 0,
                "orig_id": "case-0",
                "transform_type": transform_type,
                "fixed_path": str(fixed_path),
                "moving_path": str(moving_path),
                "mask_path": str(mask_path),
                "coordinate_space": "native_normalized_xyz",
                "moving_warp_affine": np.eye(4, dtype=np.float32).tolist(),
                "moving_warp_displacement": None,
                "reference_landmarks": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
                "target_landmarks": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            }
        )
    gen_cfg = OmegaConf.create(
        {
            "transform_types": ["rigid", "affine", "deformable"],
            "visualization_landmarks": 2,
            "visualization_landmark_radius_vox": 1,
        }
    )
    preview_dir = tmp_path / "preview"

    _save_case_preview_niftis(preview_dir, rows, gen_cfg)

    metadata = json.loads((preview_dir / "metadata.json").read_text())
    assert metadata["volume_orientation"] == "RAS"
    assert metadata["landmark_voxel_coordinate_space"] == "native_xyz"
    expected_names = [
        "fixed",
        "foreground_mask",
        "moving_undeformed",
        "reference_landmarks",
        "rigid_moving",
        "rigid_target_landmarks",
        "affine_moving",
        "affine_target_landmarks",
        "deformable_moving",
        "deformable_target_landmarks",
    ]
    assert [volume["name"] for volume in metadata["volumes"]] == expected_names
    for volume in metadata["volumes"]:
        image = nib.load(preview_dir / volume["file"])
        assert image.shape == (7, 6, 5)

    assert not (preview_dir / "rigid_reference_landmarks.nii.gz").exists()
    assert not (preview_dir / "mask_reference_landmarks.nii.gz").exists()
    assert not (preview_dir / "scene.mrml").exists()
    landmark_image = nib.load(preview_dir / "reference_landmarks.nii.gz")
    assert np.asarray(landmark_image.dataobj).max() == 2


def test_ensure_registration_dataset_materializes_from_canonical_niftis(
    tmp_path,
    monkeypatch,
):
    affine = np.eye(4, dtype=np.float32)
    image = np.arange(125, dtype=np.float32).reshape(5, 5, 5)
    mask = np.ones((5, 5, 5), dtype=np.uint8)
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(image, affine), fixed_path)
    nib.save(nib.Nifti1Image(image, affine), moving_path)
    nib.save(nib.Nifti1Image(mask, affine), mask_path)
    materialized_rows = [
        {
            "id": 0,
            "orig_id": "case-0",
            "category": "default",
            "modality_paths": {
                "c1": str(fixed_path),
                "c2": str(moving_path),
                "foreground_mask": str(mask_path),
            },
        }
    ]
    calls = []

    def fake_materialize(data_cfg, seed, split, resample_each_access):
        calls.append((seed, split, resample_each_access))
        manifest_dir = Path(data_cfg.materialization.output_dir) / split
        manifest_dir.mkdir(parents=True, exist_ok=True)
        (manifest_dir / "manifest.json").write_text(
            json.dumps({"fingerprint": "source-v1", "samples": materialized_rows})
        )
        return materialized_rows

    monkeypatch.setattr(
        "data.registration.materialize_nifti_dataset",
        fake_materialize,
    )
    monkeypatch.setattr("data.registration.reset_cache", lambda data_cfg: None)
    data_cfg = OmegaConf.create(
        {
            "name": "test",
            "materialization": {
                "output_dir": str(tmp_path / "materialized"),
            },
            "registration": {
                "output_dir": str(tmp_path / "registration"),
                "force_overwrite": False,
                "transform_types": ["rigid"],
                "n_samples": None,
                "n_landmarks": 2,
                "seed": 7,
                "max_rotation_deg": 12.0,
                "max_translation_norm": 0.18,
                "max_scale_delta": 0.08,
                "max_shear": 0.05,
                "control_grid_shape": [2, 2, 2],
                "max_displacement_norm": 0.08,
                "visualization_n_cases": 0,
                "visualization_landmarks": 2,
                "visualization_landmark_radius_vox": 1,
            },
        }
    )

    output_dir = ensure_registration_dataset(data_cfg, seed=42, split="val")
    ensure_registration_dataset(data_cfg, seed=42, split="val")
    first_metadata = json.loads((output_dir / "metadata.yaml").read_text())
    data_cfg.registration.max_rotation_deg = 6.0
    ensure_registration_dataset(data_cfg, seed=42, split="val")
    second_metadata = json.loads((output_dir / "metadata.yaml").read_text())

    assert calls == [
        (42, "val", False),
        (42, "val", False),
        (42, "val", False),
    ]
    assert first_metadata["fingerprint"] != second_metadata["fingerprint"]
    row = json.loads((output_dir / "0_rigid.json").read_text())
    assert row["fixed_path"] == str(fixed_path)
    assert row["moving_path"] == str(moving_path)
    assert (output_dir / "metadata.yaml").exists()
