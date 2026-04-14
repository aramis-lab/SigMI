"""
dev/bench_transforms.py

Benchmark data-loading pipelines over the synthetic dataset subset:

    Exp 1  Base       — eager execution, PersistentDataset (.pt cache), torch backend
        Exp 2-13 Lazy grid — all combinations of:
            dataset: PersistentDataset (.pt cache) vs NpyPersistentDataset (.npy cache)
            backend: torch vs scipy
            order target: 0 vs 1 vs 3
            mode strings: nearest vs trilinear vs bicubic

All experiments share batch_size=4, num_workers=0 (required for cProfile).
Metrics per experiment:
    - Two profiled runs (run 1 and run 2), each over N_BATCHES
    - Wall time per batch (mean ± std) and cProfile top-N by cumulative time

Usage:
    pixi run python dev/bench_transforms.py
"""

import cProfile
import io
import pstats
import re
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import monai.transforms as mT
from monai.data.dataset import PersistentDataset
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from monai_npy.dataset import NpyPersistentDataset
from monai_npy.backend import ScipyLazyBackend

# ── Settings ──────────────────────────────────────────────────────────────────
DS_ROOT = REPO_ROOT / "ds" / "synthetic"
CACHE_PT = REPO_ROOT / "dev" / "cache_pt"  # shared by exp 1 + 2
CACHE_NPY = REPO_ROOT / "dev" / "cache_npy"
BATCH_SIZE = 4
N_BATCHES = 5
IMAGE_KEYS = ["c1", "c2"]
PIXDIM = [2.0, 2.0, 2.0]
CROP_SIZE = [32, 32, 32]
PROFILE_TOP = 20
SYNTHETIC_CATEGORY = "alle"
MAX_SAMPLES = 16

# ── Data helpers ──────────────────────────────────────────────────────────────


def scan_data(root: Path) -> list:
    """Return list of {c1: Path, c2: Path, id: int, orig_id: str}."""
    pattern = re.compile(
        r"(?P<cat>[a-z]+)_Sim_Suj_(?P<idx>\d+)_(?P<mod>C[12])\.nii\.gz"
    )
    by_idx: dict = {}
    for f in sorted(root.glob("*.nii.gz")):
        m = pattern.fullmatch(f.name)
        assert m, f"Unexpected filename: {f.name}"
        if m.group("cat") != SYNTHETIC_CATEGORY:
            continue
        by_idx.setdefault(m.group("idx"), {})[m.group("mod").lower()] = f
    data = []
    for i, (key, mods) in enumerate(sorted(by_idx.items())[:MAX_SAMPLES]):
        assert "c1" in mods and "c2" in mods, f"Missing modality for {key}"
        data.append({"c1": mods["c1"], "c2": mods["c2"], "id": i, "orig_id": key})
    print(
        f"Found {len(data)} paired samples in {root} (category={SYNTHETIC_CATEGORY}, max_samples={MAX_SAMPLES})"
    )
    return data


def make_base_cache(data: list, cache_dir: Path, ds_cls) -> Dataset:
    """PersistentDataset (or NpyPersistentDataset) with deterministic base transforms."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    transforms = mT.Compose(
        [
            mT.LoadImaged(IMAGE_KEYS),
            mT.EnsureChannelFirstd(IMAGE_KEYS),
            mT.EnsureTyped(IMAGE_KEYS, track_meta=True),
            mT.Orientationd(IMAGE_KEYS, axcodes="RAS"),
            mT.ScaleIntensityd(IMAGE_KEYS),
        ]
    )
    return ds_cls(
        data=data,
        transform=transforms,
        cache_dir=str(cache_dir),
        track_meta=True,
        weights_only=False,
    )


# ── Post-transforms ────────────────────────────────────────────────────────────


def eager_post_transform():
    """Non-lazy: each op materialises immediately."""
    return mT.Compose(
        [
            mT.Spacingd(
                IMAGE_KEYS, pixdim=PIXDIM, mode=("bilinear", "bilinear"), lazy=False
            ),
            mT.CenterSpatialCropd(IMAGE_KEYS, roi_size=CROP_SIZE, lazy=False),
            mT.ResizeWithPadOrCropd(IMAGE_KEYS, spatial_size=CROP_SIZE, lazy=False),
            mT.EnsureTyped(IMAGE_KEYS, track_meta=False),
        ]
    )


def lazy_post_transform(spacing_mode: str = "bilinear"):
    """MONAI lazy: ops queue up, single interpolation call at EnsureTyped.

    Compose(lazy=None) lets each transform use its own lazy property so that
    Spacingd/Crop/Pad accumulate pending ops and EnsureTyped materialises them
    in one fused resampling call.  This is required for ScipyLazyBackend to
    intercept the apply_pending → lf.resample path.
    """
    return mT.Compose(
        [
            mT.Spacingd(
                IMAGE_KEYS, pixdim=PIXDIM, mode=(spacing_mode, spacing_mode), lazy=True
            ),
            mT.CenterSpatialCropd(IMAGE_KEYS, roi_size=CROP_SIZE, lazy=True),
            mT.ResizeWithPadOrCropd(IMAGE_KEYS, spatial_size=CROP_SIZE, lazy=True),
            mT.EnsureTyped(IMAGE_KEYS, track_meta=False),
        ],
        lazy=None,
    )


# ── Collate functions ─────────────────────────────────────────────────────────


def make_collate(post_transform, use_scipy: bool):
    """Returns a collate_fn that applies post_transform per sample, optionally under ScipyLazyBackend."""

    def _collate(batch_list):
        if use_scipy:
            with ScipyLazyBackend():
                batch_list = [post_transform(s) for s in batch_list]
        else:
            batch_list = [post_transform(s) for s in batch_list]
        return default_collate(batch_list)

    return _collate


# ── Benchmark runner ──────────────────────────────────────────────────────────


def _infinite(loader: DataLoader):
    """Cycle a DataLoader across epochs indefinitely."""
    while True:
        yield from loader


def run_experiment(name: str, loader: DataLoader) -> None:
    sep = "=" * 62
    print(f"\n{sep}")
    print(f"  {name}")
    print(f"{sep}")

    it = _infinite(loader)

    for run_idx in (1, 2):
        times: list[float] = []
        profiler = cProfile.Profile()

        profiler.enable()
        for _ in range(N_BATCHES):
            t0 = time.perf_counter()
            next(it)
            t1 = time.perf_counter()
            times.append(t1 - t0)
        profiler.disable()

        mean_t = statistics.mean(times)
        std_t = statistics.stdev(times) if len(times) > 1 else 0.0

        print(f"\n  Run {run_idx} batch times (s) : {[f'{t:.3f}' for t in times]}")
        print(f"  Run {run_idx} mean ± std (s)  : {mean_t:.3f} ± {std_t:.3f}")

        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(
            PROFILE_TOP
        )
        lines = stream.getvalue().splitlines()
        # skip boilerplate header lines, print from the column-header line onward
        start = next((i for i, l in enumerate(lines) if "ncalls" in l), 5)
        print(f"\n  -- Run {run_idx} cProfile top {PROFILE_TOP} by cumulative time --")
        for line in lines[start:]:
            print(f"  {line}")


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    data = scan_data(DS_ROOT)

    # Build caches once (warm them so timings are not dominated by cache misses)
    print("\nBuilding base cache (PersistentDataset / .pt)…")
    base_pt = make_base_cache(data, CACHE_PT, PersistentDataset)

    print("\nBuilding base cache (NpyPersistentDataset / .npy)…")
    base_npy = make_base_cache(data, CACHE_NPY, NpyPersistentDataset)

    # ── Exp 1: Base eager torch benchmark ──────────────────────────────────────
    base_loader = DataLoader(
        base_pt,
        batch_size=BATCH_SIZE,
        num_workers=0,
        shuffle=True,
        drop_last=True,
        collate_fn=make_collate(eager_post_transform(), use_scipy=False),
    )
    run_experiment(
        "Exp 1 — Base eager (PersistentDataset .pt cache, torch backend)",
        base_loader,
    )

    # ── Exp 2-13: Lazy matrix over dataset × backend × mode ───────────────────
    lazy_datasets = [
        ("PersistentDataset .pt cache", base_pt),
        ("NpyPersistentDataset .npy cache", base_npy),
    ]
    lazy_backends = [
        ("torch backend", False),
        ("scipy backend", True),
    ]
    lazy_modes = [
        ("order=0", "nearest"),
        ("order=1", "trilinear"),
        ("order=3", "bicubic"),
    ]

    exp_id = 2
    for dataset_name, dataset_obj in lazy_datasets:
        for backend_name, use_scipy in lazy_backends:
            for order_label, spacing_mode in lazy_modes:
                loader = DataLoader(
                    dataset_obj,
                    batch_size=BATCH_SIZE,
                    num_workers=0,
                    shuffle=True,
                    drop_last=True,
                    collate_fn=make_collate(
                        lazy_post_transform(spacing_mode=spacing_mode),
                        use_scipy=use_scipy,
                    ),
                )
                run_experiment(
                    f"Exp {exp_id} — Lazy ({dataset_name}, {backend_name}, {order_label}, mode={spacing_mode})",
                    loader,
                )
                exp_id += 1

    print("\nDone.")


if __name__ == "__main__":
    main()
