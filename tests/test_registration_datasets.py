import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch

from eval.registration import datasets
from eval.registration.datasets import RegistrationDataset


def _data_cfg(modalities=()):
    return SimpleNamespace(modalities=list(modalities))


def test_registration_dataset_keeps_native_xyz_tensor_order(
    tmp_path,
    monkeypatch,
):
    image_xyz = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    nib.save(nib.Nifti1Image(image_xyz, np.eye(4)), fixed_path)
    nib.save(nib.Nifti1Image(image_xyz, np.eye(4)), moving_path)
    monkeypatch.setattr(
        datasets,
        "_fixed_registration_rows",
        lambda data_cfg, selection_cfg, seed: [
            {
                "sample_id": "xyz",
                "orig_id": "xyz",
                "category": "test",
                "transform_type": "fixed",
                "fixed_path": str(fixed_path),
                "moving_path": str(moving_path),
            }
        ],
    )
    selection_cfg = SimpleNamespace(
        synthesize_moving_image=False,
        annotated_only=False,
        n_samples=None,
        sample_ids=None,
    )

    sample = RegistrationDataset(
        data_cfg=_data_cfg(),
        selection_cfg=selection_cfg,
        seed=42,
    )[0]

    assert sample["fixed"].shape == (1, 1, 2, 3, 4)
    torch.testing.assert_close(
        sample["fixed"][0, 0],
        torch.from_numpy(image_xyz),
    )


def test_registration_dataset_keeps_each_image_voxel_to_world_affine(
    tmp_path,
    monkeypatch,
):
    image = np.arange(3**3, dtype=np.float32).reshape(3, 3, 3)
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    fixed_affine = np.diag([1.0, 2.0, 3.0, 1.0])
    moving_affine = np.array(
        [
            [0.0, -2.0, 0.0, 12.0],
            [1.0, 0.0, 0.0, -4.0],
            [0.0, 0.0, 3.0, 7.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    nib.save(nib.Nifti1Image(image, fixed_affine), fixed_path)
    nib.save(nib.Nifti1Image(image, moving_affine), moving_path)
    monkeypatch.setattr(
        datasets,
        "_fixed_registration_rows",
        lambda data_cfg, selection_cfg, seed: [
            {
                "sample_id": "header-geometry",
                "orig_id": "header-geometry",
                "category": "test",
                "transform_type": "fixed",
                "fixed_path": str(fixed_path),
                "moving_path": str(moving_path),
            }
        ],
    )
    selection_cfg = SimpleNamespace(
        synthesize_moving_image=False,
        annotated_only=False,
        n_samples=None,
        sample_ids=None,
    )

    sample = RegistrationDataset(
        data_cfg=_data_cfg(),
        selection_cfg=selection_cfg,
        seed=42,
    )[0]

    torch.testing.assert_close(
        sample["fixed_nifti_affine"],
        torch.from_numpy(fixed_affine),
    )
    torch.testing.assert_close(
        sample["moving_nifti_affine"],
        torch.from_numpy(moving_affine),
    )


def test_registration_dataset_loads_selected_synthetic_pair(
    tmp_path,
    monkeypatch,
):
    image = np.zeros((3, 3, 3), dtype=np.float32)
    image[1, 1, 1] = 1.0
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    affine = np.eye(4, dtype=np.float32)
    nib.save(nib.Nifti1Image(image, affine), fixed_path)
    nib.save(nib.Nifti1Image(image, affine), moving_path)

    row = {
        "sample_id": "case_deformable",
        "orig_id": "case",
        "category": "default",
        "transform_type": "deformable",
        "fixed_path": str(fixed_path),
        "moving_path": str(moving_path),
        "mask_path": str(fixed_path),
        "moving_warp_affine": np.eye(4, dtype=np.float32).tolist(),
        "moving_warp_displacement": None,
        "target_affine": np.eye(4, dtype=np.float32).tolist(),
        "reference_landmarks": [[0.0, 0.0, 0.0]],
        "target_landmarks": [[0.0, 0.0, 0.0]],
    }
    (tmp_path / "case_deformable.json").write_text(json.dumps(row))
    (tmp_path / "metadata.yaml").write_text(
        json.dumps({"sample_files": ["case_deformable.json"]})
    )
    selection_cfg = SimpleNamespace(
        split="val",
        synthesize_moving_image=True,
        annotated_only=False,
        transform_types=["deformable"],
        n_samples=None,
        sample_ids=None,
    )
    data_cfg = _data_cfg()
    monkeypatch.setattr(
        datasets,
        "ensure_registration_dataset",
        lambda data_cfg, seed, split: tmp_path,
    )

    sample = RegistrationDataset(data_cfg, selection_cfg, seed=42)[0]

    assert sample["fixed"].shape == (1, 1, 3, 3, 3)
    assert sample["moving"].shape == (1, 1, 3, 3, 3)
    assert sample["fixed"].sum() == 1.0
    assert sample["moving"].sum() == 1.0
    assert sample["fixed_mask"].dtype == torch.bool
    assert sample["moving_mask"].dtype == torch.bool
    assert sample["fixed_mask"].sum() == 1
    assert sample["moving_mask"].sum() == 1
    assert torch.equal(sample["ground_truth_moving"], sample["fixed"])


def test_fixed_registration_pair_has_no_ground_truth_moving_image(
    tmp_path,
    monkeypatch,
):
    image = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    nib.save(nib.Nifti1Image(image, np.eye(4)), fixed_path)
    nib.save(nib.Nifti1Image(image[::-1].copy(), np.eye(4)), moving_path)
    monkeypatch.setattr(
        datasets,
        "_fixed_registration_rows",
        lambda data_cfg, selection_cfg, seed: [
            {
                "sample_id": "fixed-pair",
                "orig_id": "fixed-pair",
                "category": "test",
                "transform_type": "fixed",
                "fixed_path": str(fixed_path),
                "moving_path": str(moving_path),
            }
        ],
    )
    selection_cfg = SimpleNamespace(
        synthesize_moving_image=False,
        annotated_only=False,
        n_samples=None,
        sample_ids=None,
    )

    sample = RegistrationDataset(
        data_cfg=_data_cfg(),
        selection_cfg=selection_cfg,
        seed=42,
    )[0]

    assert "ground_truth_moving" not in sample
    assert sample["moving"].shape == (1, 1, 3, 3, 3)


def test_fixed_registration_pair_derives_pooled_nonzero_modality_mask(
    tmp_path,
    monkeypatch,
):
    fixed_values = np.zeros((6, 6, 6), dtype=np.float32)
    fixed_values[:2, :2, :2] = 1.0
    fixed_values[3:, 3:, 3:] = 2.0
    moving_values = np.ones_like(fixed_values)
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    nib.save(nib.Nifti1Image(fixed_values, np.eye(4)), fixed_path)
    nib.save(nib.Nifti1Image(moving_values, np.eye(4)), moving_path)
    monkeypatch.setattr(
        datasets,
        "_fixed_registration_rows",
        lambda data_cfg, selection_cfg, seed: [
            {
                "sample_id": "implicit-masks",
                "orig_id": "implicit-masks",
                "category": "test",
                "transform_type": "fixed",
                "fixed_modality_id": "0000",
                "moving_modality_id": "0001",
                "fixed_path": str(fixed_path),
                "moving_path": str(moving_path),
            }
        ],
    )
    selection_cfg = SimpleNamespace(
        synthesize_moving_image=False,
        annotated_only=False,
        n_samples=None,
        sample_ids=None,
    )

    data_cfg = _data_cfg(
        modalities=(
            SimpleNamespace(
                code="0000",
                mask_format="pooled_nonzero",
                mask_pool_size=3,
                mask_pool_threshold=0.5,
            ),
            SimpleNamespace(
                code="0001",
                mask_format="pooled_nonzero",
                mask_pool_size=3,
                mask_pool_threshold=0.5,
            ),
        )
    )
    sample = RegistrationDataset(data_cfg, selection_cfg, seed=42)[0]

    expected = torch.zeros_like(sample["fixed"], dtype=torch.bool)
    expected[:, :, 3:, 3:, 3:] = True
    assert torch.equal(sample["fixed_mask"], expected)
    assert sample["moving_mask"].all()


def test_registration_dataset_selects_explicit_ids_in_configured_order(
    monkeypatch,
):
    rows = [
        {"sample_id": "case_a"},
        {"sample_id": "case_b"},
        {"sample_id": "case_c"},
    ]
    monkeypatch.setattr(
        datasets,
        "_fixed_registration_rows",
        lambda data_cfg, selection_cfg, seed: rows,
    )
    selection_cfg = SimpleNamespace(
        synthesize_moving_image=False,
        annotated_only=False,
        n_samples=None,
        sample_ids=["case_c", "case_a"],
    )

    dataset = RegistrationDataset(
        data_cfg=_data_cfg(),
        selection_cfg=selection_cfg,
        seed=42,
    )

    assert [row["sample_id"] for row in dataset.rows] == ["case_c", "case_a"]


def test_registration_dataset_selects_only_annotated_rows(monkeypatch):
    rows = [
        {"sample_id": "unannotated"},
        {
            "sample_id": "label_maps",
            "fixed_label_map_path": "fixed-labels.nii.gz",
            "moving_label_map_path": "moving-labels.nii.gz",
        },
        {
            "sample_id": "landmarks",
            "reference_landmarks": [[0.0, 0.0, 0.0]],
            "target_landmarks": [[0.0, 0.0, 0.0]],
        },
    ]
    monkeypatch.setattr(
        datasets,
        "_fixed_registration_rows",
        lambda data_cfg, selection_cfg, seed: rows,
    )
    selection_cfg = SimpleNamespace(
        synthesize_moving_image=False,
        annotated_only=True,
        n_samples=None,
        sample_ids=None,
    )

    dataset = RegistrationDataset(
        data_cfg=_data_cfg(),
        selection_cfg=selection_cfg,
        seed=42,
    )

    assert [row["sample_id"] for row in dataset.rows] == [
        "label_maps",
        "landmarks",
    ]
