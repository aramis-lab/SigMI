import json
import logging
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from data.dataset import create_metadata
from eval.registration.transforms import (
    load_native_nifti_tensor,
    transform_points,
    upsample_displacement,
    warp_image,
)
from utils.determinism import seed_everything
from utils.offline_logging import save_figure, write_json


logger = logging.getLogger(__name__)

OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def _metadata_samples(cfg):
    metadata_path = Path(cfg.data.metadata.file)
    if cfg.data.metadata.force_overwrite or not metadata_path.exists():
        create_metadata(cfg, metadata_path)
    with metadata_path.open("r") as f:
        metadata = json.load(f)

    enabled_categories = [category.name for category in cfg.data.categories if category.enabled]
    rows = []
    for category in enabled_categories:
        split_rows = metadata["categories"][category]["splits"][cfg.eval.split]["samples"]
        for row in split_rows:
            if "c1" in row["modality_relfiles"] and "c2" in row["modality_relfiles"]:
                rows.append(row)
    n_samples = cfg.eval.registration.dataset.n_samples
    if n_samples is not None:
        rows = rows[: int(n_samples)]
    return rows


def _rotation_matrix(angles):
    rz, ry, rx = angles
    cz, sz = np.cos(rz), np.sin(rz)
    cy, sy = np.cos(ry), np.sin(ry)
    cx, sx = np.cos(rx), np.sin(rx)
    rot_z = np.asarray([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rot_y = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rot_x = np.asarray([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    return rot_z @ rot_y @ rot_x


def _sample_affine(rng, cfg, transform_type):
    gen_cfg = cfg.eval.registration.dataset.generate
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


def _sample_displacement(rng, cfg, transform_type):
    if transform_type != "deformable":
        return None
    gen_cfg = cfg.eval.registration.dataset.generate
    shape = tuple(int(v) for v in gen_cfg.control_grid_shape)
    displacement = rng.normal(0.0, 1.0, (*shape, 3)).astype(np.float32)
    norm = np.linalg.norm(displacement, axis=-1, keepdims=True)
    displacement = displacement / np.maximum(norm, 1e-6)
    scales = rng.uniform(0.0, float(gen_cfg.max_displacement_norm), (*shape, 1))
    return (displacement * scales).astype(np.float32)


def _sample_landmarks(rng, cfg):
    n_landmarks = int(cfg.eval.registration.dataset.generate.n_landmarks)
    return rng.uniform(-0.85, 0.85, (n_landmarks, 3)).astype(np.float32)


def _native_tensor_spatial_size(path):
    image_shape = nib.load(Path(path)).shape
    assert len(image_shape) == 3, f"registration expects 3d images, got {image_shape}"
    return (int(image_shape[2]), int(image_shape[1]), int(image_shape[0]))


def _dense_displacement_at_points(points, control_displacement, spatial_size):
    if control_displacement is None:
        return np.zeros_like(points, dtype=np.float32)
    dense = upsample_displacement(control_displacement, spatial_size)
    displacement_channels = dense.permute(3, 0, 1, 2)[None]
    point_grid = torch.as_tensor(points, dtype=torch.float32).view(1, -1, 1, 1, 3)
    sampled = F.grid_sample(
        displacement_channels,
        point_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled[0, :, :, 0, 0].t().numpy()


def _save_preview(path, fixed_path, moving_path, row, cfg):
    fixed, _ = load_native_nifti_tensor(fixed_path)
    aligned_moving, _ = load_native_nifti_tensor(moving_path)
    assert fixed.shape == aligned_moving.shape, "preview expects paired native shapes"
    spatial_size = fixed.shape[2:]
    moving_affine = torch.tensor(row["moving_warp_affine"], dtype=torch.float32)
    moving_disp = upsample_displacement(row["moving_warp_displacement"], spatial_size)
    moving = warp_image(aligned_moving, moving_affine, moving_disp)

    images = [
        ("fixed", fixed[0, 0].detach().cpu()),
        ("moving", moving[0, 0].detach().cpu()),
        ("aligned moving", aligned_moving[0, 0].detach().cpu()),
    ]
    axis_slices = [
        ("axial", lambda image: image[image.shape[0] // 2]),
        ("coronal", lambda image: image[:, image.shape[1] // 2, :]),
        ("sagittal", lambda image: image[:, :, image.shape[2] // 2]),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for row_idx, (axis_name, slicer) in enumerate(axis_slices):
        for col_idx, (image_name, image) in enumerate(images):
            ax = axes[row_idx, col_idx]
            ax.imshow(slicer(image), cmap="gray")
            if row_idx == 0:
                ax.set_title(image_name)
            if col_idx == 0:
                ax.set_ylabel(axis_name)
            ax.axis("off")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def _row_for_sample(cfg, sample, sample_index, transform_type, rng, spatial_size):
    ds_root = Path(cfg.data.root_dir)
    fixed_path = ds_root / sample["modality_relfiles"]["c1"]
    moving_path = ds_root / sample["modality_relfiles"]["c2"]

    target_affine = _sample_affine(rng, cfg, transform_type)
    moving_warp_affine = np.linalg.inv(target_affine).astype(np.float32)
    target_displacement = _sample_displacement(rng, cfg, transform_type)
    moving_displacement = None if target_displacement is None else -target_displacement

    reference_landmarks = _sample_landmarks(rng, cfg)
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
        "target_affine": target_affine.tolist(),
        "moving_warp_affine": moving_warp_affine.tolist(),
        "target_displacement": None if target_displacement is None else target_displacement.tolist(),
        "moving_warp_displacement": None if moving_displacement is None else moving_displacement.tolist(),
        "reference_landmarks": reference_landmarks.tolist(),
        "target_landmarks": target_landmarks.tolist(),
    }


@hydra.main(
    version_base="1.3",
    config_path=str(Path(__file__).parents[2] / "config"),
    config_name="pipeline",
)
def main(cfg):
    seed_everything(cfg)
    rng = np.random.default_rng(cfg.seed + cfg.eval.registration.dataset.generate.seed_offset)
    output_dir = Path(cfg.eval.registration.dataset.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = _metadata_samples(cfg)

    rows = []
    spatial_size_by_fixed_path = {}
    for sample_index, sample in enumerate(samples):
        fixed_path = Path(cfg.data.root_dir) / sample["modality_relfiles"]["c1"]
        spatial_size = spatial_size_by_fixed_path.setdefault(
            fixed_path,
            _native_tensor_spatial_size(fixed_path),
        )
        for transform_type in cfg.eval.registration.dataset.generate.transform_types:
            row = _row_for_sample(
                cfg,
                sample,
                sample_index,
                transform_type,
                rng,
                spatial_size,
            )
            rows.append(row)
            if len(rows) <= int(cfg.eval.registration.dataset.generate.visualization_max_samples):
                _save_preview(
                    output_dir / "previews" / f"{row['sample_id']}.png",
                    fixed_path=row["fixed_path"],
                    moving_path=row["moving_path"],
                    row=row,
                    cfg=cfg,
                )

    manifest = {
        "split": cfg.eval.split,
        "samples": rows,
    }
    transform_set_path = Path(cfg.eval.registration.dataset.transform_set_path)
    write_json(transform_set_path, manifest)
    logger.info(f"Wrote registration transform set to {transform_set_path}")


if __name__ == "__main__":
    main()
