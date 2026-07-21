import json

import nibabel as nib
import numpy as np
from omegaconf import OmegaConf

from data.dataset import get_persistent_dataset, materialize_nifti_dataset


def test_foreground_masking_is_shared_by_persistent_and_nifti_interfaces(tmp_path):
    shape = (4, 4, 4)
    c1 = np.full(shape, 100.0, dtype=np.float32)
    c2 = np.full(shape, 200.0, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.float32)
    mask[1:3, 1:3, 1:3] = 1.0
    c1[mask > 0] = 2.0
    c2[mask > 0] = 3.0
    affine = np.eye(4, dtype=np.float32)
    for name, array in (("c1", c1), ("c2", c2), ("mask", mask)):
        nib.save(nib.Nifti1Image(array, affine), tmp_path / f"{name}.nii.gz")

    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "categories": {
                    "default": {
                        "splits": {
                            "val": {
                                "samples": [
                                    {
                                        "id": 0,
                                        "orig_id": "case-0",
                                        "category": "default",
                                        "modality_relfiles": {
                                            "c1": "c1.nii.gz",
                                            "c2": "c2.nii.gz",
                                            "segmentations": "mask.nii.gz",
                                        },
                                    }
                                ]
                            }
                        }
                    }
                }
            }
        )
    )
    data_cfg = OmegaConf.create(
        {
            "root_dir": str(tmp_path),
            "metadata": {"file": str(metadata_path), "force_overwrite": False},
            "cache": {"dir": str(tmp_path / "cache"), "force_rebuild": False},
            "materialization": {
                "output_dir": str(tmp_path / "materialized"),
                "force_overwrite": False,
                "extra_keys": ["segmentations"],
            },
            "preprocessing": {
                "foreground_mask": {
                    "enabled": True,
                    "source_key": "segmentations",
                },
                "crop_foreground": {
                    "enabled": False,
                    "source_key": "segmentations",
                    "margin": 0,
                },
            },
            "limit_samples": {"val": None},
            "categories": [{"name": "default", "enabled": True}],
            "modalities": [
                {"name": "c1", "enabled": True, "mask_format": "none"},
                {"name": "c2", "enabled": True, "mask_format": "none"},
                {
                    "name": "segmentations",
                    "enabled": False,
                    "mask_format": "nonzero_intensity",
                },
            ],
        }
    )

    dataset, _ = get_persistent_dataset(data_cfg, seed=42, split="val")
    sample = dataset[0]
    assert np.count_nonzero(sample["c1"].numpy()[:, mask == 0]) == 0
    assert np.count_nonzero(sample["c2"].numpy()[:, mask == 0]) == 0

    rows = materialize_nifti_dataset(
        data_cfg,
        seed=42,
        split="val",
    )
    c1_materialized = np.asarray(
        nib.load(rows[0]["modality_paths"]["c1"]).dataobj
    )
    assert np.count_nonzero(c1_materialized[mask == 0]) == 0
    assert c1_materialized.max() == 1.0
