import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from data.registration_transforms import affine_to_voxel_displacement
from eval.registration.datasets import RegistrationDataset
from eval.registration.exports import export_registration_solution
from eval.registration.evaluations.lumir_learn2reg_2025 import (
    _non_diffeomorphic_volume_percent,
    aggregate,
    evaluate,
)
from eval.registration.lumir_learn2reg_2025_upstream import (
    digital_diffeomorphism,
)
from utils.scripts.convert_lumir_metadata import convert_lumir_metadata


def _save_nifti(path, values, affine=None):
    affine = np.eye(4, dtype=np.float32) if affine is None else affine
    nib.save(nib.Nifti1Image(values, affine), path)


def test_lumir_converter_keeps_pairs_without_ground_truth_for_export(tmp_path):
    segmentation_pair = {
        "fixed": "./imagesVal/LUMIRMRI_3455_0000.nii.gz",
        "moving": "./imagesVal/LUMIRMRI_3454_0000.nii.gz",
    }
    landmark_pair = {
        "fixed": "./imagesVal/LUMIRMRI_3485_0000.nii.gz",
        "moving": "./imagesVal/LUMIRMRI_3484_0000.nii.gz",
    }
    source = {
        "name": "LUMIR",
        "release": "0.1",
        "numTraining": 1,
        "numValidation": 2,
        "tensorImageShape": {"0": [6, 7, 8]},
        "training": [
            {"image": "./imagesTr/LUMIRMRI_0000_0000.nii.gz"},
        ],
        "validation": [landmark_pair, segmentation_pair],
    }
    source_path = tmp_path / "LUMIR25_dataset.json"
    source_path.write_text(json.dumps(source))
    evaluation_config_dir = tmp_path / "evaluation_configs"
    evaluation_config_dir.mkdir()
    evaluation_configs = {
        "LUMIR25_VAL_LUMIR24_Landmark_evaluation_config.json": [
            landmark_pair
        ],
        "LUMIR25_VAL_LUMIR24_Segmentation_evaluation_config.json": (
            [segmentation_pair]
        ),
        "LUMIR25_VAL_HighField_Segmentation_evaluation_config.json": [],
        "LUMIR25_VAL_MultiModal_Segmentation_evaluation_config.json": [],
    }
    for filename, eval_pairs in evaluation_configs.items():
        (evaluation_config_dir / filename).write_text(
            json.dumps({"eval_pairs": eval_pairs})
        )
    (tmp_path / "simplelabelsVal").mkdir()
    for subject_id in ("3454", "3455"):
        (tmp_path / "simplelabelsVal" / f"LUMIRMRI_{subject_id}_0000.nii.gz").touch()

    metadata = convert_lumir_metadata(
        source_path=source_path,
        output_path=tmp_path / "dataset_metadata.json",
        evaluation_config_dir=evaluation_config_dir,
    )

    splits = metadata["categories"]["default"]["splits"]
    assert splits["train"]["n_samples"] == 1
    assert splits["val"]["n_samples"] == 0
    assert splits["test"]["n_samples"] == 4
    assert "size_stats" not in metadata
    assert "size_stats" not in metadata["categories"]["default"]
    assert "spatial_size" not in splits["train"]["samples"][0]
    assert metadata["registration_pairs"]["val"] == []
    assert len(metadata["registration_pairs"]["test"]) == 2
    landmark = metadata["registration_pairs"]["test"][0]
    assert landmark["category"] == "in_domain_landmark"
    assert "fixed_label_map_relfile" not in landmark
    assert "moving_label_map_relfile" not in landmark
    pair = metadata["registration_pairs"]["test"][1]
    assert pair["sample_id"] == "3455_0000--3454_0000"
    assert pair["pair_index"] == 1
    assert pair["category"] == "in_domain_segmentation"
    assert pair["transform_type"] == "provided"
    assert pair["fixed_label_map_relfile"].startswith("simplelabelsVal/")
    assert "reference_landmarks" not in pair
    assert "target_landmarks" not in pair


def test_lumir_config_uses_fixed_test_pairs_metrics_and_export():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data=lumir",
            ],
        )
    registration_cfg = cfg.eval.registration
    assert registration_cfg.data.metadata.generate is False
    assert registration_cfg.data.metadata.dir.endswith("/ds/lumir")
    assert registration_cfg.data.metadata.filename == "dataset_metadata.json"
    assert registration_cfg.data.metadata.file.endswith(
        "/ds/lumir/dataset_metadata.json"
    )
    assert registration_cfg.dataset.synthesize_moving_image is False
    assert registration_cfg.dataset.annotated_only is True
    assert registration_cfg.dataset.split == "test"
    assert registration_cfg.evaluation.format == "lumir_learn2reg_2025"
    assert registration_cfg.evaluation.skip_missing_annotations is True
    assert registration_cfg.exports.lumir_learn2reg_2025.enabled is True
    assert "registration" not in registration_cfg.data


def test_lumir_metadata_filename_override_resolves_in_dataset_dir():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data=lumir",
                "eval.registration.data.metadata.filename="
                "dataset_metadata_fold_1.json",
            ],
        )

    assert cfg.eval.registration.data.metadata.file.endswith(
        "/ds/lumir/dataset_metadata_fold_1.json"
    )


def test_lumir_dataset_loads_one_fixed_pair_without_materialization(tmp_path):
    shape = (6, 7, 8)
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    fixed_label_map_path = tmp_path / "fixed_labels.nii.gz"
    moving_label_map_path = tmp_path / "moving_labels.nii.gz"
    fixed = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    label_map = np.zeros(shape, dtype=np.int16)
    label_map[1:4, 2:5, 3:6] = 1
    _save_nifti(fixed_path, fixed)
    _save_nifti(moving_path, fixed[::-1].copy())
    _save_nifti(fixed_label_map_path, label_map)
    _save_nifti(moving_label_map_path, label_map)
    metadata_path = tmp_path / "dataset_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "registration_pairs": {
                    "test": [
                        {
                            "sample_id": "0001_0000--0002_0000",
                            "orig_id": "0001_0000--0002_0000",
                            "category": "in_domain_segmentation",
                            "transform_type": "provided",
                            "fixed_relfile": fixed_path.name,
                            "moving_relfile": moving_path.name,
                            "fixed_label_map_relfile": (
                                fixed_label_map_path.name
                            ),
                            "moving_label_map_relfile": (
                                moving_label_map_path.name
                            ),
                            "fixed_subject_id": "0001",
                            "moving_subject_id": "0002",
                            "fixed_modality_id": "0000",
                            "moving_modality_id": "0000",
                        }
                    ]
                }
            }
        )
    )
    data_cfg = OmegaConf.create(
        {
            "root_dir": str(tmp_path),
            "modalities": [],
            "metadata": {
                "file": str(metadata_path),
                "generate": False,
                "force_overwrite": False,
            },
        }
    )
    selection_cfg = SimpleNamespace(
        split="test",
        synthesize_moving_image=False,
        annotated_only=False,
        transform_types=["rigid", "affine", "deformable"],
        n_samples=None,
        sample_ids=None,
    )

    sample = RegistrationDataset(data_cfg, selection_cfg, seed=42)[0]

    assert sample["sample_id"] == "0001_0000--0002_0000"
    assert sample["fixed"].shape == (1, 1, 6, 7, 8)
    assert sample["moving"].shape == sample["fixed"].shape
    assert sample["fixed_label_map"].dtype == torch.int16
    assert sample["moving_label_map"].shape == sample["fixed"].shape


def test_lumir_identity_field_has_perfect_public_metrics_and_zero_ndv(tmp_path):
    shape = (6, 7, 8)
    fixed_image = np.indices(shape).sum(axis=0).astype(np.float32) + 1.0
    segmentation = np.zeros(shape, dtype=np.int16)
    segmentation[1:4, 2:5, 3:6] = 1
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    fixed_label_map_path = tmp_path / "fixed_seg.nii.gz"
    moving_label_map_path = tmp_path / "moving_seg.nii.gz"
    _save_nifti(fixed_path, fixed_image)
    _save_nifti(moving_path, fixed_image)
    _save_nifti(fixed_label_map_path, segmentation)
    _save_nifti(moving_label_map_path, segmentation)
    sample = {
        "fixed_path": fixed_path,
        "fixed_label_map": torch.from_numpy(segmentation)[None, None],
        "moving_label_map": torch.from_numpy(segmentation)[None, None],
    }
    displacement = torch.zeros((3, *shape), dtype=torch.float32)

    metrics = evaluate(sample, displacement)

    assert metrics["lumir_public_dice"] == 1.0
    assert metrics["lumir_public_hd95_voxels"] == 0.0
    assert metrics["lumir_non_diffeomorphic_volume_percent"] == 0.0


def test_lumir_jacobian_assertion_returns_nan(tmp_path, monkeypatch):
    shape = (4, 4, 4)
    fixed_path = tmp_path / "fixed.nii.gz"
    _save_nifti(fixed_path, np.ones(shape, dtype=np.float32))

    def reject_determinants(transformation):
        _ = transformation
        raise AssertionError("official determinant families disagree")

    monkeypatch.setattr(
        digital_diffeomorphism,
        "calc_jac_dets",
        reject_determinants,
    )

    value = _non_diffeomorphic_volume_percent(
        {"fixed_path": fixed_path},
        np.zeros((3, *shape), dtype=np.float32),
    )

    assert np.isnan(value)


def test_lumir_evaluation_requires_label_maps():
    with pytest.raises(
        AssertionError,
        match="requires a fixed label map",
    ):
        evaluate(
            sample={},
            displacement=torch.zeros((3, 2, 2, 2)),
        )


def test_affine_displacement_and_lumir_export_use_voxel_xyz_convention(tmp_path):
    spatial_size_xyz = (6, 7, 8)
    affine = torch.eye(4)
    affine[0, 3] = 2.0 / (spatial_size_xyz[0] - 1.0)
    displacement = affine_to_voxel_displacement(affine, spatial_size_xyz)
    assert displacement.shape == (3, 6, 7, 8)
    torch.testing.assert_close(
        displacement[0],
        torch.ones_like(displacement[0]),
    )
    torch.testing.assert_close(
        displacement[1:],
        torch.zeros_like(displacement[1:]),
    )

    fixed_path = tmp_path / "fixed.nii.gz"
    fixed_affine = np.diag([1.5, 2.0, 2.5, 1.0]).astype(np.float32)
    _save_nifti(
        fixed_path,
        np.zeros((6, 7, 8), dtype=np.float32),
        affine=fixed_affine,
    )
    sample = {
        "fixed_path": fixed_path,
        "metadata": {
            "fixed_subject_id": "3455",
            "moving_subject_id": "3454",
            "fixed_modality_id": "0000",
            "moving_modality_id": "0000",
        },
    }
    exports_cfg = OmegaConf.create(
        {
            "lumir_learn2reg_2025": {
                "enabled": True,
                "output_dir": "exports/lumir_learn2reg_2025",
            }
        }
    )

    export_registration_solution(
        exports_cfg=exports_cfg,
        artifact_dir=tmp_path,
        sample=sample,
        solution={"displacement": displacement},
    )

    output_path = (
        tmp_path
        / "exports"
        / "lumir_learn2reg_2025"
        / "disp_3455_3454.nii.gz"
    )
    exported = nib.load(output_path)
    assert exported.shape == (6, 7, 8, 3)
    assert exported.get_data_dtype() == np.dtype(np.float32)
    np.testing.assert_allclose(exported.affine, fixed_affine)
    np.testing.assert_allclose(exported.get_fdata()[..., 0], 1.0, atol=2e-7)


def test_lumir_aggregation_reports_official_task_strata():
    rows = []
    for index, task in enumerate(
        (
            "in_domain_segmentation",
            "out_of_domain_segmentation",
            "multimodal_segmentation",
            "in_domain_landmark",
        )
    ):
        row = {
            "category": task,
            "registration_runtime_seconds": float(index + 1),
            "lumir_non_diffeomorphic_volume_percent": float(index),
        }
        if task != "in_domain_landmark":
            row["lumir_non_diffeomorphic_volume_percent"] = float("nan")
            row["lumir_public_dice"] = 0.7 + 0.1 * index
            row["lumir_public_hd95_voxels"] = 3.0 - index
        rows.append(row)

    results = aggregate(rows)

    assert results["lumir_public_dice_num_samples"] == 3
    assert results["lumir_non_diffeomorphic_volume_percent_num_samples"] == 4
    assert (
        results["lumir_non_diffeomorphic_volume_percent_num_finite_samples"]
        == 1
    )
    assert results["lumir_non_diffeomorphic_volume_percent_mean"] == 3.0
    assert results["lumir_public_id_dice_mean"] == (
        pytest.approx(0.7)
    )
    assert results["lumir_public_ood_dice_mean"] == (
        pytest.approx(0.8)
    )
    assert results["lumir_public_multimodal_dice_mean"] == (
        pytest.approx(0.9)
    )
