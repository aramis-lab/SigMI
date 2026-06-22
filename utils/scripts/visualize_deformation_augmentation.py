from pathlib import Path
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra import compose, initialize_config_dir
import monai.transforms as mT
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from data.dataset import (
    _get_base_ds,
    _get_deformation_augmentation_transform,
)


OUTPUT_DIR = Path("tmp_figures/deformation_augmentation")
HYDRA_OVERRIDES = ["data=synthetic"]
SPLIT = "train"
SEED = 0
PATCHES_PER_VOLUME = 1
MAX_SAMPLES = 50
PATCH_SIZE = [32, 32, 32]
SPACING = [1.0, 1.0, 1.0]
SIGMA = 1.0
HISTOGRAM_BINS = 100


def _load_cfg():
    with initialize_config_dir(
        config_dir=str(REPO_ROOT / "config"),
        version_base=None,
    ):
        cfg = compose(config_name="pipeline", overrides=HYDRA_OVERRIDES)

    cfg.data.processing.patch_size = PATCH_SIZE
    cfg.data.processing.spacing.train.mode = "const"
    cfg.data.processing.spacing.train.const.pixdim = SPACING
    deform_schedule = cfg.data.processing.deformation_augmentation_joint.deform_schedule
    deform_schedule.alpha = 0.0
    deform_schedule.sigma_min = SIGMA
    deform_schedule.sigma_max = SIGMA
    return cfg


def _load_metadata(cfg):
    with Path(cfg.data.metadata.file).open("r") as f:
        return json.load(f)


def _mid_slices(tensor):
    arr = torch.as_tensor(tensor).detach().cpu().numpy()[0]
    z, y, x = (axis_size // 2 for axis_size in arr.shape)
    return [arr[z], arr[:, y, :], arr[:, :, x]]


def _display_limits(tensors):
    arrays = [torch.as_tensor(tensor).detach().cpu().numpy() for tensor in tensors]
    values = np.concatenate([arr.reshape(-1) for arr in arrays])
    return float(np.quantile(values, 0.01)), float(np.quantile(values, 0.99))


def _params_with_modes(params, apply_linear, apply_non_linear):
    return params.__class__(
        sigma=params.sigma,
        key_idx=params.key_idx,
        apply_linear=apply_linear,
        apply_non_linear=apply_non_linear,
        rotate=params.rotate if apply_linear else (0.0, 0.0, 0.0),
        scale=params.scale if apply_linear else (1.0, 1.0, 1.0),
        shear=params.shear if apply_linear else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        translate=params.translate if apply_linear else (0.0, 0.0, 0.0),
        control_points=(
            params.control_points
            if apply_non_linear
            else np.zeros_like(params.control_points)
        ),
        overlap=params.overlap,
    )


def _ensure_plain(sample):
    return mT.EnsureTyped(["c1", "c2"], track_meta=False)(sample)


def _state_samples(transform, patch, params, full_sample):
    states = [("original", _ensure_plain({"c1": patch["c1"], "c2": patch["c2"]}))]

    affine_params = _params_with_modes(
        params=params,
        apply_linear=params.apply_linear,
        apply_non_linear=False,
    )
    states.append(
        (
            "affine",
            _ensure_plain(transform.apply_deformation(patch, affine_params, lazy=False)),
        )
    )

    nonlinear_params = _params_with_modes(
        params=params,
        apply_linear=False,
        apply_non_linear=params.apply_non_linear,
    )
    states.append(
        (
            "nonlinear",
            _ensure_plain(transform.apply_deformation(patch, nonlinear_params, lazy=False)),
        )
    )

    states.append(("full", full_sample))
    return states


def _resample_full_state(transform, patch, params):
    start_time = time.perf_counter()
    full_sample = _ensure_plain(transform.apply_deformation(patch, params, lazy=False))
    return full_sample, time.perf_counter() - start_time


def _save_patch_figure(states, params, volume_idx, patch_idx):
    tensors = [sample[key] for _, sample in states for key in ["c1", "c2"]]
    vmin, vmax = _display_limits(tensors)
    fig, axes = plt.subplots(
        nrows=len(states),
        ncols=6,
        figsize=(15, 2.5 * len(states)),
        constrained_layout=True,
    )
    plane_names = ["z", "y", "x"]
    for row, (state_name, sample) in enumerate(states):
        for plane_idx, plane_name in enumerate(plane_names):
            for contrast_idx, key in enumerate(["c1", "c2"]):
                col = plane_idx * 2 + contrast_idx
                ax = axes[row, col]
                ax.imshow(
                    _mid_slices(sample[key])[plane_idx],
                    cmap="gray",
                    origin="lower",
                    vmin=vmin,
                    vmax=vmax,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(f"{plane_name} {key}")
                if col == 0:
                    ax.set_ylabel(state_name)

    deformed_key = ["c1", "c2"][params.key_idx]
    fig.suptitle(
        f"volume={volume_idx} patch={patch_idx} deformed={deformed_key} "
        f"sigma={params.sigma:.4f} overlap={params.overlap:.4f}"
    )
    out_path = OUTPUT_DIR / "samples" / f"volume{volume_idx:02d}_patch{patch_idx:02d}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def _save_overlap_histogram(values, title, out_path):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.hist(values, bins=HISTOGRAM_BINS, range=(0.0, 1.0), color="steelblue")
    ax.axvline(np.mean(values), color="black", linewidth=1.5, label="mean")
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks(np.arange(0.0, 1.0001, 0.05))
    ax.set_xlabel("overlap")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def _summarize(values):
    values = np.asarray(values, dtype=np.float32)
    return {
        "min": float(values.min()),
        "p05": float(np.quantile(values, 0.05)),
        "mean": float(values.mean()),
        "median": float(np.quantile(values, 0.5)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(values.max()),
    }


def _count_values(values):
    counts = {}
    for value in values:
        counts[str(int(value))] = counts.get(str(int(value)), 0) + 1
    return counts


def _sample_deformation_with_stats(transform, spatial_shape):
    original_deformation_overlap = transform.deformation_overlap
    overlap_seconds = []

    def timed_deformation_overlap(spatial_shape, params):
        start_time = time.perf_counter()
        overlap = original_deformation_overlap(spatial_shape, params)
        overlap_seconds.append(time.perf_counter() - start_time)
        return overlap

    transform.deformation_overlap = timed_deformation_overlap
    tried_params = []
    chosen_params = None
    try:
        for _ in range(transform.max_resample_attempts):
            params = transform._sample_one_params(spatial_shape)
            tried_params.append(params)
            if params.overlap >= transform.overlap_threshold:
                chosen_params = params
                break
    finally:
        transform.deformation_overlap = original_deformation_overlap

    accepted = chosen_params is not None
    if chosen_params is None:
        chosen_params = max(tried_params, key=lambda params: params.overlap)

    return {
        "chosen_params": chosen_params,
        "tried_overlaps": [float(params.overlap) for params in tried_params],
        "overlap_seconds": overlap_seconds,
        "n_attempts": len(tried_params),
        "accepted": accepted,
    }


def _patch_transform(seed):
    transform = mT.Compose(
        [
            mT.Spacingd(
                keys=["c1", "c2"],
                pixdim=SPACING,
                mode=("bilinear", "bilinear"),
            ),
            mT.RandSpatialCropd(
                keys=["c1", "c2"],
                roi_size=PATCH_SIZE,
                random_size=False,
            ),
            mT.ResizeWithPadOrCropd(
                keys=["c1", "c2"],
                spatial_size=PATCH_SIZE,
            ),
        ]
    )
    transform.set_random_state(seed=seed)
    return transform


def main():
    cfg = _load_cfg()
    metadata = _load_metadata(cfg)
    base_ds, image_keys = _get_base_ds(cfg, metadata, split=SPLIT)
    assert image_keys == ["c1", "c2"], f"expected synthetic c1/c2, got {image_keys}"

    deform_transform = _get_deformation_augmentation_transform(cfg, image_keys)
    deform_transform.set_random_state(seed=SEED)

    applied_overlaps = []
    all_tried_overlaps = []
    attempts_per_patch = []
    overlap_times = []
    resample_times = []
    failed_volume_indices = []
    figure_paths = []
    rows = []

    n_samples = min(MAX_SAMPLES, len(base_ds))
    for volume_idx in range(n_samples):
        sample = base_ds[volume_idx]
        crop = _patch_transform(seed=SEED + volume_idx)
        for patch_idx in range(PATCHES_PER_VOLUME):
            patch = crop({"c1": sample["c1"], "c2": sample["c2"]})
            sample_stats = _sample_deformation_with_stats(
                transform=deform_transform,
                spatial_shape=tuple(PATCH_SIZE),
            )
            params = sample_stats["chosen_params"]
            full_sample, resample_seconds = _resample_full_state(
                transform=deform_transform,
                patch=patch,
                params=params,
            )
            states = _state_samples(deform_transform, patch, params, full_sample)
            out_path = _save_patch_figure(
                states=states,
                params=params,
                volume_idx=volume_idx,
                patch_idx=patch_idx,
            )
            figure_paths.append(str(out_path))
            applied_overlaps.append(float(params.overlap))
            all_tried_overlaps.extend(sample_stats["tried_overlaps"])
            attempts_per_patch.append(sample_stats["n_attempts"])
            overlap_times.extend(sample_stats["overlap_seconds"])
            resample_times.append(resample_seconds)
            if not sample_stats["accepted"]:
                failed_volume_indices.append(volume_idx)
            rows.append(
                {
                    "volume_idx": volume_idx,
                    "patch_idx": patch_idx,
                    "accepted": sample_stats["accepted"],
                    "n_attempts": sample_stats["n_attempts"],
                    "applied_overlap": float(params.overlap),
                    "mean_tried_overlap": float(np.mean(sample_stats["tried_overlaps"])),
                    "min_tried_overlap": float(np.min(sample_stats["tried_overlaps"])),
                    "max_tried_overlap": float(np.max(sample_stats["tried_overlaps"])),
                    "mean_overlap_seconds": float(
                        np.mean(sample_stats["overlap_seconds"])
                    ),
                    "resample_seconds": resample_seconds,
                    "figure": str(out_path),
                }
            )
            print(f"wrote {out_path}")

    applied_hist_path = _save_overlap_histogram(
        values=applied_overlaps,
        title="applied deformation overlap",
        out_path=OUTPUT_DIR / "applied_overlap_histogram.png",
    )
    tried_hist_path = _save_overlap_histogram(
        values=all_tried_overlaps,
        title="all tried deformation overlap",
        out_path=OUTPUT_DIR / "all_tried_overlap_histogram.png",
    )
    stats = {
        "hydra_overrides": HYDRA_OVERRIDES,
        "split": SPLIT,
        "n_volumes": len(base_ds),
        "max_samples": MAX_SAMPLES,
        "patches_per_volume": PATCHES_PER_VOLUME,
        "patch_size": PATCH_SIZE,
        "spacing": SPACING,
        "sigma_mode": "fixed",
        "sigma": SIGMA,
        "overlap_threshold": float(deform_transform.overlap_threshold),
        "max_resample_attempts": int(deform_transform.max_resample_attempts),
        "n_patches": len(rows),
        "n_failed_acceptance": len(failed_volume_indices),
        "failed_volume_indices": failed_volume_indices,
        "mean_n_params_sampled_per_patch": float(np.mean(attempts_per_patch)),
        "mean_overlap_for_applied_deformations": float(np.mean(applied_overlaps)),
        "mean_overlap_for_all_deformations_tried": float(np.mean(all_tried_overlaps)),
        "mean_overlap_seconds_per_param": float(np.mean(overlap_times)),
        "mean_resample_seconds_per_patch": float(np.mean(resample_times)),
        "applied_overlap": _summarize(applied_overlaps),
        "all_tried_overlap": _summarize(all_tried_overlaps),
        "attempts_per_patch": _summarize(attempts_per_patch),
        "attempt_counts": _count_values(attempts_per_patch),
        "overlap_seconds_per_param": _summarize(overlap_times),
        "resample_seconds_per_patch": _summarize(resample_times),
        "rows": rows,
        "figures": figure_paths,
        "histograms": {
            "applied_overlap": str(applied_hist_path),
            "all_tried_overlap": str(tried_hist_path),
        },
        "resolved_deformation_config": OmegaConf.to_container(
            cfg.data.processing.deformation_augmentation_joint,
            resolve=True,
        ),
    }
    stats_path = OUTPUT_DIR / "overlap_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with stats_path.open("w") as f:
        json.dump(stats, f, indent=2)
    print(f"wrote {stats_path}")


if __name__ == "__main__":
    main()
