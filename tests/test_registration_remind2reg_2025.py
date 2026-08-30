import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from eval.registration.evaluations.remind2reg_2025 import (
    aggregate,
    evaluate,
)
from eval.registration.exports import export_registration_solution
from utils.scripts.convert_remind2reg_2025_metadata import (
    convert_remind2reg_2025_metadata,
)
from utils.scripts.create_registration_folds import (
    create_registration_folds,
)


_UPSTREAM_HASHES = {
    "evaluation.py": (
        "6d1e657ccf012bc3f18b71ec6934a083"
        "5422ebe52a726dbb0563bffadb7c5a44"
    ),
    "utils.py": (
        "eff3835345e798d6d386b7c802d51ea4"
        "0c552536f0e9b5239e4788e3e1c5c4b3"
    ),
    "run_convexadam.py": (
        "58b4bcca8dfa35c9d661e0607dd41bd1"
        "d3539f71d60d664bf1d0450d787d8ab1"
    ),
}


def _official_pair(subject_id, moving_modality_id):
    return {
        "fixed": (
            f"./imagesTr/ReMIND2Reg_{subject_id}_0000.nii.gz"
        ),
        "moving": (
            f"./imagesTr/"
            f"ReMIND2Reg_{subject_id}_{moving_modality_id}.nii.gz"
        ),
    }


def _write_publisher_fixture(root):
    image_dir = root / "imagesTr"
    landmark_dir = root / "landmarksTr"
    image_dir.mkdir()
    landmark_dir.mkdir()
    subjects = [f"{subject_id:04d}" for subject_id in range(98, 103)]
    for subject_index, subject_id in enumerate(subjects):
        for modality_id in ("0000", "0001", "0002"):
            stem = f"ReMIND2Reg_{subject_id}_{modality_id}"
            (image_dir / f"{stem}.nii.gz").touch()
            landmarks = np.asarray(
                [
                    [subject_index + 1.0, 2.0, 3.0],
                    [subject_index + 4.0, 5.0, 6.0],
                ]
            )
            np.savetxt(
                landmark_dir / f"{stem}.csv",
                landmarks,
                delimiter=",",
            )
    pairs = [
        _official_pair(subject_id, modality_id)
        for modality_id in ("0001", "0002")
        for subject_id in subjects
    ]
    source = {
        "task_name": "ReMIND2Reg",
        "expected_shape": [256, 256, 256, 3],
        "eval_pairs": pairs,
        "eval_config_version": 0.2,
    }
    source_path = root / "ReMIND2Reg_VAL_evaluation_config.json"
    source_path.write_text(json.dumps(source))
    return source_path


def _save_nifti(path, values, affine):
    nib.save(nib.Nifti1Image(values, affine), path)


def test_remind2reg_upstream_sources_match_publisher_hashes():
    upstream_dir = (
        Path(__file__).parents[1]
        / "eval"
        / "registration"
        / "remind2reg_2025_upstream"
    )
    for filename, expected_hash in _UPSTREAM_HASHES.items():
        actual_hash = hashlib.sha256(
            (upstream_dir / filename).read_bytes()
        ).hexdigest()
        assert actual_hash == expected_hash


def test_remind2reg_converter_and_folds_preserve_patient_pairs(tmp_path):
    source_path = _write_publisher_fixture(tmp_path)
    metadata_path = tmp_path / "dataset_metadata.json"

    metadata = convert_remind2reg_2025_metadata(
        source_path=source_path,
        output_path=metadata_path,
    )

    pairs = metadata["registration_pairs"]["test"]
    assert metadata["total_n_samples"] == 15
    assert "size_stats" not in metadata
    assert "size_stats" not in metadata["categories"]["default"]
    assert "spatial_size" not in (
        metadata["categories"]["default"]["splits"]["test"]["samples"][0]
    )
    assert len(pairs) == 10
    assert [pair["category"] for pair in pairs] == (
        ["cet1"] * 5 + ["t2"] * 5
    )
    assert pairs[0]["sample_id"] == "0098_0000--0098_0001"
    assert pairs[-1]["sample_id"] == "0102_0000--0102_0002"
    assert len(pairs[0]["reference_landmarks"]) == 2
    assert len(pairs[0]["target_landmarks"]) == 2

    fold_paths = create_registration_folds(
        metadata_path=metadata_path,
        source_split="test",
        n_folds=5,
        excluded_categories=[],
    )

    assert len(fold_paths) == 5
    for fold_index, fold_path in enumerate(fold_paths):
        fold = json.loads(fold_path.read_text())
        validation_pairs = fold["registration_pairs"]["val"]
        test_pairs = fold["registration_pairs"]["test"]
        subject_id = f"{98 + fold_index:04d}"
        assert len(validation_pairs) == 2
        assert len(test_pairs) == 8
        assert {pair["orig_id"] for pair in validation_pairs} == {
            subject_id
        }
        assert {pair["category"] for pair in validation_pairs} == {
            "cet1",
            "t2",
        }


def test_remind2reg_config_selects_official_metrics_and_export():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data=remind2reg-2025",
            ],
        )

    registration_cfg = cfg.eval.registration
    assert registration_cfg.data.metadata.generate is False
    assert registration_cfg.data.metadata.file.endswith(
        "/ds/remind2reg_2025/dataset_metadata.json"
    )
    assert registration_cfg.dataset.synthesize_moving_image is False
    assert registration_cfg.dataset.annotated_only is True
    for modality_cfg in registration_cfg.data.modalities:
        assert modality_cfg.mask_format == "pooled_nonzero"
        assert modality_cfg.mask_pool_size == 6
        assert modality_cfg.mask_pool_threshold == 0.5
    assert registration_cfg.dataset.split == "test"
    assert registration_cfg.evaluation.format == "remind2reg_2025"
    assert registration_cfg.evaluation.skip_missing_annotations is False
    assert registration_cfg.exports.remind2reg_2025.enabled is True
    assert registration_cfg.exports.lumir_learn2reg_2025.enabled is False


def test_remind2reg_adapter_uses_official_tre_rigid_fit_and_jacobian(tmp_path):
    shape = (12, 12, 12)
    affine = np.diag([0.5, 0.5, 0.5, 1.0]).astype(np.float32)
    fixed_path = tmp_path / "fixed.nii.gz"
    moving_path = tmp_path / "moving.nii.gz"
    image = np.ones(shape, dtype=np.float32)
    _save_nifti(fixed_path, image, affine)
    _save_nifti(moving_path, image, affine)
    reference_landmarks = torch.tensor(
        [[2.0, 3.0, 4.0], [4.0, 5.0, 6.0]]
    )
    target_landmarks = reference_landmarks + torch.tensor([1.0, 0.0, 0.0])
    displacement = torch.zeros((3, *shape), dtype=torch.float32)
    displacement[0] = 1.0

    metadata = {
        "reference_landmarks": reference_landmarks.double().tolist(),
        "target_landmarks": target_landmarks.double().tolist(),
    }
    metrics = evaluate(
        sample={
            "fixed_mask": torch.ones((1, 1, *shape), dtype=torch.bool),
            "fixed_path": fixed_path,
            "moving_path": moving_path,
            "reference_landmarks": reference_landmarks,
            "target_landmarks": target_landmarks,
            "metadata": metadata,
        },
        displacement=displacement,
    )

    assert metrics["remind2reg_2025_tre_mean_mm"] == pytest.approx(0.0)
    assert metrics["remind2reg_2025_tre_detailed_mm"] == [0.0, 0.0]
    assert metrics["remind2reg_2025_tre_rigid_mean_mm"] == pytest.approx(
        0.0,
        abs=1e-5,
    )
    assert metrics["remind2reg_2025_n_landmarks"] == 2
    assert metrics["remind2reg_2025_log_jac_det_std"] == pytest.approx(0.0)
    assert metrics["remind2reg_2025_num_foldings"] == 0.0
    aggregated = aggregate([metrics, metrics])
    assert aggregated["remind2reg_2025_tre_mean_mm_mean"] == 0.0
    assert aggregated["remind2reg_2025_tre_mean_mm_std"] == 0.0
    assert aggregated["remind2reg_2025_tre_rigid_mean_mm_mean"] == pytest.approx(
        0.0,
        abs=1e-5,
    )


def test_remind2reg_export_uses_official_full_filename(tmp_path):
    shape = (6, 7, 8)
    affine = np.diag([1.5, 2.0, 2.5, 1.0]).astype(np.float32)
    fixed_path = tmp_path / "fixed.nii.gz"
    _save_nifti(
        fixed_path,
        np.zeros(shape, dtype=np.float32),
        affine,
    )
    displacement = torch.zeros((3, *shape), dtype=torch.float32)
    displacement[0] = 1.0
    sample = {
        "fixed_path": fixed_path,
        "metadata": {
            "fixed_subject_id": "0098",
            "moving_subject_id": "0098",
            "fixed_modality_id": "0000",
            "moving_modality_id": "0001",
        },
    }
    exports_cfg = OmegaConf.create(
        {
            "remind2reg_2025": {
                "enabled": True,
                "output_dir": "exports/remind2reg_2025",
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
        / "remind2reg_2025"
        / "disp_0098_0000_0098_0001.nii.gz"
    )
    exported = nib.load(output_path)
    assert exported.shape == (*shape, 3)
    assert exported.get_data_dtype() == np.dtype(np.float32)
    np.testing.assert_allclose(exported.affine, affine)
    np.testing.assert_allclose(exported.get_fdata()[..., 0], 1.0)
