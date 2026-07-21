import json
from pathlib import Path

import torch

from data.registration_transforms import (
    identity_affine,
    load_native_nifti_tensor,
    transform_points,
    upsample_displacement,
    warp_image,
)


class RegistrationManifestDataset:
    """load generated registration cases from per-sample json files.

    each json owns transform parameters while this class materializes images.
    """

    def __init__(self, path, selection_cfg):
        self.path = Path(path)
        assert (
            self.path.exists()
        ), f"registration sample dir does not exist: {self.path}"
        metadata = json.loads((self.path / "metadata.yaml").read_text())
        sample_paths = [self.path / name for name in metadata["sample_files"]]
        assert (
            len(sample_paths) > 0
        ), f"registration sample dir has no json files: {self.path}"
        self.rows = []
        for sample_path in sample_paths:
            with sample_path.open("r") as f:
                self.rows.append(json.load(f))
        transform_types = set(selection_cfg.transform_types)
        self.rows = [
            row for row in self.rows if row["transform_type"] in transform_types
        ]
        assert len(self.rows) > 0, (
            f"registration transform type filter matched no rows: "
            f"transform_types={transform_types}, path={self.path}"
        )
        n_samples = selection_cfg.n_samples
        if n_samples is not None:
            self.rows = self.rows[: int(n_samples)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        fixed, spacing_xyz, fixed_nifti_affine = load_native_nifti_tensor(
            row["fixed_path"]
        )
        aligned_moving, _, _ = load_native_nifti_tensor(row["moving_path"])
        assert (
            fixed.shape == aligned_moving.shape
        ), "registration expects paired native shapes"
        spatial_size = fixed.shape[2:]

        moving_affine = torch.tensor(row["moving_warp_affine"], dtype=torch.float32)
        moving_disp = upsample_displacement(
            row["moving_warp_displacement"],
            spatial_size,
        )
        moving = warp_image(aligned_moving, moving_affine, moving_disp)

        target_affine = torch.tensor(row["target_affine"], dtype=torch.float32)
        reference_landmarks = torch.tensor(row["reference_landmarks"], dtype=torch.float32)
        target_landmarks = torch.tensor(row["target_landmarks"], dtype=torch.float32)
        if len(target_landmarks) == 0:
            target_landmarks = transform_points(reference_landmarks, target_affine)

        return {
            "sample_id": row["sample_id"],
            "orig_id": row["orig_id"],
            "category": row["category"],
            "transform_type": row["transform_type"],
            "fixed": fixed,
            "moving": moving,
            "aligned_moving": aligned_moving,
            "spacing_xyz": spacing_xyz,
            "fixed_nifti_affine": fixed_nifti_affine,
            "target_affine": target_affine,
            "reference_landmarks": reference_landmarks,
            "target_landmarks": target_landmarks,
            "initial_affine": identity_affine(),
        }
