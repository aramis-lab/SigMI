import json
from pathlib import Path

import torch

from data.dataset import ensure_metadata
from data.registration import ensure_registration_dataset
from data.registration_transforms import (
    identity_affine,
    load_native_label_map,
    load_native_nifti_tensor,
    transform_points,
    upsample_displacement,
    warp_image,
)


def _generated_registration_rows(data_cfg, selection_cfg, seed):
    path = ensure_registration_dataset(
        data_cfg,
        seed=seed,
        split=selection_cfg.split,
    )
    metadata = json.loads((path / "metadata.yaml").read_text())
    sample_paths = [path / name for name in metadata["sample_files"]]
    assert len(sample_paths) > 0, (
        f"registration sample dir has no json files: {path}"
    )
    rows = [json.loads(sample_path.read_text()) for sample_path in sample_paths]
    transform_types = set(selection_cfg.transform_types)
    rows = [
        row for row in rows if row["transform_type"] in transform_types
    ]
    assert len(rows) > 0, (
        f"registration transform type filter matched no rows: "
        f"transform_types={transform_types}, path={path}"
    )
    return rows


def _fixed_registration_rows(data_cfg, selection_cfg, seed):
    root = Path(data_cfg.root_dir)
    metadata = ensure_metadata(data_cfg, seed)
    rows = metadata["registration_pairs"][selection_cfg.split]
    assert len(rows) > 0, (
        f"registration split has no fixed pairs: {selection_cfg.split}"
    )
    return [
        {
            **row,
            "fixed_path": str(root / row["fixed_relfile"]),
            "moving_path": str(root / row["moving_relfile"]),
            **(
                {
                    "fixed_label_map_path": str(
                        root / row["fixed_label_map_relfile"]
                    ),
                    "moving_label_map_path": str(
                        root / row["moving_label_map_relfile"]
                    ),
                }
                if "fixed_label_map_relfile" in row
                else {}
            ),
        }
        for row in rows
    ]


class RegistrationDataset:
    """load registration pairs and their optional evaluation annotations.

    configured synthetic cases materialize their moving image on access.
    """

    def __init__(self, data_cfg, selection_cfg, seed):
        self.synthesize_moving_image = selection_cfg.synthesize_moving_image
        if self.synthesize_moving_image:
            self.rows = _generated_registration_rows(
                data_cfg,
                selection_cfg,
                seed,
            )
        else:
            self.rows = _fixed_registration_rows(
                data_cfg,
                selection_cfg,
                seed,
            )
        if selection_cfg.sample_ids is not None:
            assert selection_cfg.n_samples is None, (
                "registration dataset selection cannot set both sample_ids and n_samples"
            )
            rows_by_id = {str(row["sample_id"]): row for row in self.rows}
            sample_ids = [str(sample_id) for sample_id in selection_cfg.sample_ids]
            missing_ids = [
                sample_id for sample_id in sample_ids if sample_id not in rows_by_id
            ]
            assert len(missing_ids) == 0, (
                f"registration sample_ids matched no rows: {missing_ids}"
            )
            self.rows = [rows_by_id[sample_id] for sample_id in sample_ids]
        if selection_cfg.n_samples is not None:
            self.rows = self.rows[: int(selection_cfg.n_samples)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        fixed_path = Path(row["fixed_path"])
        moving_path = Path(row["moving_path"])
        fixed, spacing_xyz, fixed_nifti_affine = load_native_nifti_tensor(
            fixed_path
        )
        aligned_moving, _, _ = load_native_nifti_tensor(moving_path)
        assert fixed.shape == aligned_moving.shape, (
            "registration expects paired native shapes"
        )
        if self.synthesize_moving_image:
            moving_affine = torch.tensor(
                row["moving_warp_affine"],
                dtype=torch.float32,
            )
            moving_displacement = upsample_displacement(
                row["moving_warp_displacement"],
                fixed.shape[2:],
            )
            moving = warp_image(
                aligned_moving,
                moving_affine,
                moving_displacement,
            )
        else:
            moving = aligned_moving

        sample = {
            "sample_id": row["sample_id"],
            "orig_id": row["orig_id"],
            "category": row["category"],
            "transform_type": row["transform_type"],
            "fixed": fixed,
            "moving": moving,
            "aligned_moving": aligned_moving,
            "spacing_xyz": spacing_xyz,
            "fixed_nifti_affine": fixed_nifti_affine,
            "fixed_path": fixed_path,
            "moving_path": moving_path,
            "initial_affine": identity_affine(),
            "metadata": row,
        }

        if "reference_landmarks" in row:
            assert "target_landmarks" in row
            reference_landmarks = torch.tensor(
                row["reference_landmarks"],
                dtype=torch.float32,
            )
            target_landmarks = torch.tensor(
                row["target_landmarks"],
                dtype=torch.float32,
            )
            if len(target_landmarks) == 0:
                target_affine = torch.tensor(
                    row["target_affine"],
                    dtype=torch.float32,
                )
                target_landmarks = transform_points(
                    reference_landmarks,
                    target_affine,
                )
            sample["reference_landmarks"] = reference_landmarks
            sample["target_landmarks"] = target_landmarks

        if "target_affine" in row:
            sample["target_affine"] = torch.tensor(
                row["target_affine"],
                dtype=torch.float32,
            )

        if "fixed_label_map_path" in row:
            assert "moving_label_map_path" in row
            sample["fixed_label_map"] = load_native_label_map(
                row["fixed_label_map_path"]
            )
            sample["moving_label_map"] = load_native_label_map(
                row["moving_label_map_path"]
            )
        return sample
