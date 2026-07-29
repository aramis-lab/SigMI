import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np

from eval.registration import datasets
from eval.registration.datasets import RegistrationDataset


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
        transform_types=["deformable"],
        n_samples=None,
    )
    data_cfg = SimpleNamespace()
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
