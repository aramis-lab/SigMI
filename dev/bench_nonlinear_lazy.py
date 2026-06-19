from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import monai.transforms as mT
import monai.transforms.lazy.functional as lazy_functional
from monai.data import MetaTensor

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from monai_npy import BSplineFreeFormDeformationd, ScipyLazyBackend


KEYS = ["img"]


def make_control_points(control_grid_shape: tuple[int, int, int], scale: float):
    """make a smooth deterministic control grid for stable benchmark runs."""
    control_points = np.zeros((3, *control_grid_shape), dtype=np.float32)
    center = tuple(axis_size // 2 for axis_size in control_grid_shape)
    control_points[0, center[0], center[1], center[2]] = scale
    control_points[1, 1:-1, center[1], center[2]] = -scale / 2
    control_points[2, center[0], 1:-1, center[2]] = scale / 3
    return control_points


def make_img(volume_size: int):
    data = torch.rand(1, volume_size, volume_size, volume_size, dtype=torch.float32)
    return MetaTensor(data, affine=torch.eye(4, dtype=torch.float64))


def eager_affine_crop(img, pixdim: float, crop_size: int):
    sample = {"img": img.clone()}
    transforms = [
        mT.Spacingd(KEYS, pixdim=[pixdim] * 3, mode="trilinear", lazy=False),
        mT.CenterSpatialCropd(KEYS, roi_size=[crop_size] * 3, lazy=False),
    ]
    for transform in transforms:
        sample = transform(sample)
    return sample["img"]


def lazy_affine_crop(img, pixdim: float, crop_size: int):
    sample = {"img": img.clone()}
    transforms = [
        mT.Spacingd(KEYS, pixdim=[pixdim] * 3, mode="trilinear", lazy=True),
        mT.CenterSpatialCropd(KEYS, roi_size=[crop_size] * 3, lazy=True),
    ]
    for transform in transforms:
        sample = transform(sample)
    with ScipyLazyBackend(resolve_io="mmap"):
        out, _ = lazy_functional.apply_pending(sample["img"])
    return out


def eager_affine_bspline_crop(img, pixdim: float, crop_size: int, control_points):
    sample = {"img": img.clone()}
    transforms = [
        mT.Spacingd(KEYS, pixdim=[pixdim] * 3, mode="trilinear", lazy=False),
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


def lazy_affine_bspline_crop(img, pixdim: float, crop_size: int, control_points):
    sample = {"img": img.clone()}
    transforms = [
        mT.Spacingd(KEYS, pixdim=[pixdim] * 3, mode="trilinear", lazy=True),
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


def time_case(name: str, fn, repeats: int, warmup: int):
    times = []
    out_shape = None
    for idx in range(warmup + repeats):
        start = time.perf_counter()
        out = fn()
        elapsed = time.perf_counter() - start
        out_shape = tuple(int(v) for v in out.shape)
        if idx >= warmup:
            times.append(elapsed)
    return {
        "name": name,
        "mean_s": statistics.mean(times),
        "median_s": statistics.median(times),
        "std_s": statistics.stdev(times) if len(times) > 1 else 0.0,
        "times_s": times,
        "out_shape": out_shape,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--volume-size", type=int, default=96)
    parser.add_argument("--crop-size", type=int, default=32)
    parser.add_argument("--pixdim", type=float, default=1.5)
    parser.add_argument("--control-grid-size", type=int, default=6)
    parser.add_argument("--displacement-scale", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("dev/nonlinear_lazy_bench.json"))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    np.random.seed(0)
    torch.manual_seed(0)

    img = make_img(volume_size=args.volume_size)
    control_points = make_control_points(
        control_grid_shape=(args.control_grid_size,) * 3,
        scale=args.displacement_scale,
    )

    cases = [
        (
            "eager_affine_crop",
            lambda: eager_affine_crop(img, pixdim=args.pixdim, crop_size=args.crop_size),
        ),
        (
            "lazy_affine_crop",
            lambda: lazy_affine_crop(img, pixdim=args.pixdim, crop_size=args.crop_size),
        ),
        (
            "eager_affine_bspline_crop",
            lambda: eager_affine_bspline_crop(
                img,
                pixdim=args.pixdim,
                crop_size=args.crop_size,
                control_points=control_points,
            ),
        ),
        (
            "lazy_affine_bspline_crop",
            lambda: lazy_affine_bspline_crop(
                img,
                pixdim=args.pixdim,
                crop_size=args.crop_size,
                control_points=control_points,
            ),
        ),
    ]

    results = [
        time_case(name=name, fn=fn, repeats=args.repeats, warmup=args.warmup)
        for name, fn in cases
    ]
    result_by_name = {row["name"]: row for row in results}
    summary = {
        "settings": vars(args) | {"out": str(args.out)},
        "results": results,
        "speedups": {
            "affine_lazy_vs_eager": (
                result_by_name["eager_affine_crop"]["median_s"]
                / result_by_name["lazy_affine_crop"]["median_s"]
            ),
            "bspline_lazy_vs_eager": (
                result_by_name["eager_affine_bspline_crop"]["median_s"]
                / result_by_name["lazy_affine_bspline_crop"]["median_s"]
            ),
            "lazy_bspline_over_lazy_affine": (
                result_by_name["lazy_affine_bspline_crop"]["median_s"]
                / result_by_name["lazy_affine_crop"]["median_s"]
            ),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
