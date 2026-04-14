"""
dev/bench_transforms.py

Benchmark three data-loading pipelines over the synthetic dataset subset:

  Exp 1  Baseline  — PersistentDataset (.pt cache), eager Spacingd + crop
  Exp 2  Lazy      — PersistentDataset (.pt cache), MONAI lazy (fused resampling)
  Exp 3  Memmap    — NpyPersistentDataset (.npy cache) + lazy + ScipyLazyBackend

All three share batch_size=4, num_workers=0 (required for cProfile).
Metrics per experiment:
  - Wall time per batch (mean ± std, N_BATCHES after N_WARMUP warm-up batches)
  - Peak RSS delta per batch (process RSS after − before each batch call)
  - cProfile top-N functions by cumulative time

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

import psutil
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
CACHE_NPY = REPO_ROOT / "dev" / "cache_npy"  # exp 3
BATCH_SIZE = 4
N_WARMUP = 1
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
            mT.RandSpatialCropd(
                IMAGE_KEYS, roi_size=CROP_SIZE, random_size=False, lazy=False
            ),
            mT.ResizeWithPadOrCropd(IMAGE_KEYS, spatial_size=CROP_SIZE, lazy=False),
            mT.EnsureTyped(IMAGE_KEYS, track_meta=False),
        ]
    )


def lazy_post_transform():
    """MONAI lazy: ops queue up, single interpolation call at EnsureTyped.

    Compose(lazy=None) lets each transform use its own lazy property so that
    Spacingd/Crop/Pad accumulate pending ops and EnsureTyped materialises them
    in one fused resampling call.  This is required for ScipyLazyBackend to
    intercept the apply_pending → lf.resample path.
    """
    return mT.Compose(
        [
            mT.Spacingd(
                IMAGE_KEYS, pixdim=PIXDIM, mode=("bilinear", "bilinear"), lazy=True
            ),
            mT.RandSpatialCropd(
                IMAGE_KEYS, roi_size=CROP_SIZE, random_size=False, lazy=True
            ),
            mT.ResizeWithPadOrCropd(IMAGE_KEYS, spatial_size=CROP_SIZE, lazy=True),
            mT.EnsureTyped(IMAGE_KEYS, track_meta=False),
        ],
        lazy=None,
    )


# ── Collate functions ─────────────────────────────────────────────────────────


def make_collate(post_transform, use_scipy: bool, interp_order: int = 1):
    """Returns a collate_fn that applies post_transform per sample, optionally under ScipyLazyBackend."""

    def _collate(batch_list):
        ctx = (
            ScipyLazyBackend(interp_order=interp_order) if use_scipy else nullcontext()
        )
        with ctx:
            batch_list = [post_transform(s) for s in batch_list]
        return default_collate(batch_list)

    return _collate


# ── Memory helper ─────────────────────────────────────────────────────────────

_proc = psutil.Process()


def rss_mb() -> float:
    return _proc.memory_info().rss / 1024**2


# ── Benchmark runner ──────────────────────────────────────────────────────────


def warm_cache(dataset: Dataset) -> None:
    """Touch every item to ensure the PersistentDataset cache is fully populated."""
    print(f"  Pre-warming cache ({len(dataset)} items)...", end="", flush=True)
    for i in range(len(dataset)):
        _ = dataset[i]
        if (i + 1) % 4 == 0:
            print(f" {i+1}", end="", flush=True)
    print(" done")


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

    # warm-up: prime caches and JIT paths
    print(f"  Warming up ({N_WARMUP} batch(es))...", end="", flush=True)
    for _ in range(N_WARMUP):
        next(it)
    print(" done")

    times: list[float] = []
    rss_deltas: list[float] = []
    profiler = cProfile.Profile()

    profiler.enable()
    for _ in range(N_BATCHES):
        rss0 = rss_mb()
        t0 = time.perf_counter()
        next(it)
        t1 = time.perf_counter()
        rss1 = rss_mb()
        times.append(t1 - t0)
        rss_deltas.append(rss1 - rss0)
    profiler.disable()

    mean_t = statistics.mean(times)
    std_t = statistics.stdev(times) if len(times) > 1 else 0.0
    mean_r = statistics.mean(rss_deltas)
    std_r = statistics.stdev(rss_deltas) if len(rss_deltas) > 1 else 0.0

    print(f"\n  Batch times (s) : {[f'{t:.3f}' for t in times]}")
    print(f"  Mean ± std (s)  : {mean_t:.3f} ± {std_t:.3f}")
    print(f"  RSS delta (MB)  : {[f'{r:+.1f}' for r in rss_deltas]}")
    print(f"  Mean ± std (MB) : {mean_r:+.1f} ± {std_r:.1f}")

    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(
        PROFILE_TOP
    )
    lines = stream.getvalue().splitlines()
    # skip boilerplate header lines, print from the column-header line onward
    start = next((i for i, l in enumerate(lines) if "ncalls" in l), 5)
    print(f"\n  -- cProfile top {PROFILE_TOP} by cumulative time --")
    for line in lines[start:]:
        print(f"  {line}")


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    data = scan_data(DS_ROOT)

    # Build caches once (warm them so timings are not dominated by cache misses)
    print("\nBuilding base cache (PersistentDataset / .pt)…")
    base_pt = make_base_cache(data, CACHE_PT, PersistentDataset)
    warm_cache(base_pt)

    print("\nBuilding base cache (NpyPersistentDataset / .npy)…")
    base_npy = make_base_cache(data, CACHE_NPY, NpyPersistentDataset)
    warm_cache(base_npy)

    # ── Exp 1: Baseline (eager, PersistentDataset) ────────────────────────────
    loader_1 = DataLoader(
        base_pt,
        batch_size=BATCH_SIZE,
        num_workers=0,
        shuffle=True,
        drop_last=True,
        collate_fn=make_collate(eager_post_transform(), use_scipy=False),
    )
    run_experiment("Exp 1 — Baseline (eager, PersistentDataset .pt cache)", loader_1)

    # ── Exp 2: MONAI lazy (PersistentDataset) ─────────────────────────────────
    loader_2 = DataLoader(
        base_pt,
        batch_size=BATCH_SIZE,
        num_workers=0,
        shuffle=True,
        drop_last=True,
        collate_fn=make_collate(lazy_post_transform(), use_scipy=False),
    )
    run_experiment("Exp 2 — MONAI lazy (PersistentDataset .pt cache)", loader_2)

    # ── Exp 3: Lazy + scipy order=1 (NpyPersistentDataset) ────────────────────
    loader_3 = DataLoader(
        base_npy,
        batch_size=BATCH_SIZE,
        num_workers=0,
        shuffle=True,
        drop_last=True,
        collate_fn=make_collate(lazy_post_transform(), use_scipy=True, interp_order=1),
    )
    run_experiment(
        "Exp 3 — Lazy + ScipyLazyBackend order=1 (NpyPersistentDataset .npy cache)",
        loader_3,
    )

    # ── Exp 4: Lazy + scipy order=0 (NpyPersistentDataset) ────────────────────
    loader_4 = DataLoader(
        base_npy,
        batch_size=BATCH_SIZE,
        num_workers=0,
        shuffle=True,
        drop_last=True,
        collate_fn=make_collate(lazy_post_transform(), use_scipy=True, interp_order=0),
    )
    run_experiment(
        "Exp 4 — Lazy + ScipyLazyBackend order=0 (NpyPersistentDataset .npy cache)",
        loader_4,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
