import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np

from eval.registration.datasets import RegistrationManifestDataset


def test_registration_manifest_loads_selected_materialized_niftis(tmp_path):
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
        transform_types=["deformable"],
        n_samples=None,
    )

    sample = RegistrationManifestDataset(tmp_path, selection_cfg)[0]

    assert sample["fixed"].shape == (1, 1, 3, 3, 3)
    assert sample["moving"].shape == (1, 1, 3, 3, 3)
    assert sample["fixed"].sum() == 1.0
    assert sample["moving"].sum() == 1.0
