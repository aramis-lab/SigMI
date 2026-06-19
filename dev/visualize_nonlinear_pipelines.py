#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import monai.transforms as mT
import monai.transforms.lazy.functional as lazy_functional
import numpy as np
import torch
from monai.data import MetaTensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from monai_npy import BSplineFreeFormDeformationd, ScipyLazyBackend


KEYS = ["img"]


def make_synthetic_volume(volume_size: int) -> MetaTensor:
    """make a structured toy volume that exposes warps and crop ordering."""
    axis = torch.linspace(-1.0, 1.0, volume_size, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    sphere = ((x + 0.2) ** 2 + (y - 0.1) ** 2 + z**2 < 0.42**2).float()
    shell = ((x - 0.25) ** 2 + (y + 0.2) ** 2 + (z - 0.1) ** 2 < 0.28**2).float()
    grid = (
        ((torch.sin(28.0 * x) > 0) & (torch.sin(28.0 * y) > 0)).float() * 0.25
    )
    ramp = (z + 1.0) * 0.15
    data = (sphere * 0.7 + shell * 0.45 + grid + ramp).clamp(0.0, 1.0)
    return MetaTensor(data.unsqueeze(0), affine=torch.eye(4, dtype=torch.float64))


def load_volume(path: Path) -> MetaTensor:
    sample = {"img": path}
    transform = mT.Compose(
        [
            mT.LoadImaged(KEYS),
            mT.EnsureChannelFirstd(KEYS),
            mT.EnsureTyped(KEYS, dtype=torch.float32, track_meta=True),
            mT.ScaleIntensityRangePercentilesd(
                KEYS,
                lower=1,
                upper=99,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
        ]
    )
    return transform(sample)["img"]


def sample_control_points(
    control_grid_size: int,
    displacement_scale: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    control_points = rng.normal(
        loc=0.0,
        scale=displacement_scale,
        size=(3, control_grid_size, control_grid_size, control_grid_size),
    ).astype(np.float32)
    control_points[:, 0] = 0
    control_points[:, -1] = 0
    control_points[:, :, 0] = 0
    control_points[:, :, -1] = 0
    control_points[:, :, :, 0] = 0
    control_points[:, :, :, -1] = 0
    return control_points


def lazy_deform_then_crop(
    img: MetaTensor,
    control_points: np.ndarray,
    crop_size: int,
) -> MetaTensor:
    sample = {"img": img.clone()}
    transforms = [
        BSplineFreeFormDeformationd(
            KEYS,
            control_points=control_points,
            mode="bilinear",
            padding_mode="border",
            lazy=True,
        ),
        mT.CenterSpatialCropd(KEYS, roi_size=[crop_size] * 3, lazy=True),
    ]
    for transform in transforms:
        sample = transform(sample)
    with ScipyLazyBackend(resolve_io="mmap"):
        out, _ = lazy_functional.apply_pending(sample["img"])
    return out


def eager_deform_then_crop(
    img: MetaTensor,
    control_points: np.ndarray,
    crop_size: int,
) -> MetaTensor:
    sample = {"img": img.clone()}
    transforms = [
        BSplineFreeFormDeformationd(
            KEYS,
            control_points=control_points,
            mode="bilinear",
            padding_mode="border",
            lazy=False,
        ),
        mT.CenterSpatialCropd(KEYS, roi_size=[crop_size] * 3, lazy=False),
    ]
    for transform in transforms:
        sample = transform(sample)
    return sample["img"]


def eager_crop_then_deform(
    img: MetaTensor,
    control_points: np.ndarray,
    crop_size: int,
) -> MetaTensor:
    sample = {"img": img.clone()}
    transforms = [
        mT.CenterSpatialCropd(KEYS, roi_size=[crop_size] * 3, lazy=False),
        BSplineFreeFormDeformationd(
            KEYS,
            control_points=control_points,
            mode="bilinear",
            padding_mode="zeros",
            lazy=False,
        ),
    ]
    for transform in transforms:
        sample = transform(sample)
    return sample["img"]


def direction_slices(img: MetaTensor) -> list[tuple[str, np.ndarray]]:
    arr = img.as_tensor()[0].detach().cpu().numpy()
    z_idx = arr.shape[0] // 2
    y_idx = arr.shape[1] // 2
    x_idx = arr.shape[2] // 2
    return [
        ("axial", arr[z_idx]),
        ("coronal", arr[:, y_idx, :]),
        ("sagittal", arr[:, :, x_idx]),
    ]


def compare(a: MetaTensor, b: MetaTensor) -> dict[str, float]:
    diff = (a.as_tensor() - b.as_tensor()).abs()
    return {
        "mean_abs": float(diff.mean().item()),
        "max_abs": float(diff.max().item()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["synthetic", "remind"], default="synthetic")
    parser.add_argument("--volume-size", type=int, default=28)
    parser.add_argument("--crop-size", type=int, default=16)
    parser.add_argument("--input-crop-size", type=int, default=128)
    parser.add_argument("--volumes", type=int, default=1)
    parser.add_argument("--control-grid-size", type=int, default=4)
    parser.add_argument("--displacement-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "tmp_figures" / "nonlinear_pipeline",
    )
    return parser.parse_args()


def crop_input(img: MetaTensor, input_crop_size: int) -> MetaTensor:
    sample = {"img": img}
    transform = mT.CenterSpatialCropd(KEYS, roi_size=[input_crop_size] * 3, lazy=False)
    return transform(sample)["img"]


def load_images(args: argparse.Namespace) -> list[tuple[str, MetaTensor]]:
    if args.source == "synthetic":
        return [("synthetic", make_synthetic_volume(args.volume_size))]

    paths = sorted((REPO_ROOT / "ds" / "remind_preprocessed").glob("*-cet1.nii.gz"))[
        : args.volumes
    ]
    assert len(paths) == args.volumes, f"expected {args.volumes} ReMIND cet1 volumes"
    return [
        (path.stem.replace(".nii", ""), crop_input(load_volume(path), args.input_crop_size))
        for path in paths
    ]


def safe_stem(name: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in name)


def save_patch_grid(
    out_path: Path,
    volume_name: str,
    outputs: dict[str, MetaTensor],
) -> None:
    pipeline_names = [
        "lazy deform -> crop",
        "eager deform -> crop",
        "eager crop -> deform",
    ]
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(6.0, 5.7),
        dpi=180,
        squeeze=False,
    )
    for row_idx, pipeline_name in enumerate(pipeline_names):
        for col_idx, (direction_name, image) in enumerate(
            direction_slices(outputs[pipeline_name])
        ):
            ax = axes[row_idx, col_idx]
            ax.imshow(image.T, cmap="gray", origin="lower", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(direction_name, fontsize=9)
            if col_idx == 0:
                ax.set_ylabel(pipeline_name, fontsize=8)
    fig.suptitle(volume_name, fontsize=10)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    control_points = sample_control_points(
        control_grid_size=args.control_grid_size,
        displacement_scale=args.displacement_scale,
        seed=args.seed,
    )
    pipelines = [
        ("lazy deform -> crop", lazy_deform_then_crop),
        ("eager deform -> crop", eager_deform_then_crop),
        ("eager crop -> deform", eager_crop_then_deform),
    ]

    summaries = []
    for volume_idx, (volume_name, img) in enumerate(load_images(args)):
        outputs = {}
        for pipeline_name, pipeline in pipelines:
            output = pipeline(img, control_points, args.crop_size)
            outputs[pipeline_name] = output
        out_path = (
            args.out_dir
            / f"patch_{volume_idx + 1:03d}_{safe_stem(volume_name)}_3x3.png"
        )
        save_patch_grid(
            out_path=out_path,
            volume_name=f"patch {volume_idx + 1}: {volume_name}",
            outputs=outputs,
        )
        summaries.append(
            {
                "volume": volume_name,
                "figure": str(out_path),
                "lazy_vs_eager_deform_crop": compare(
                    outputs["lazy deform -> crop"],
                    outputs["eager deform -> crop"],
                ),
                "lazy_deform_crop_vs_eager_crop_deform": compare(
                    outputs["lazy deform -> crop"],
                    outputs["eager crop -> deform"],
                ),
            }
        )

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2))
    print(args.out_dir)
    print(summary_path)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
