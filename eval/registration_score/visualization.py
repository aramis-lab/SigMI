import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from omegaconf import OmegaConf
import torch

from data.registration_transforms import load_native_nifti_tensor_raw
from eval.metrics.utils import minmax_normalize_values
from eval.registration_score.analysis import read_cases
from eval.registration_score.spatial import warp_volume
from utils.offline_logging import write_json


def slice_planes(values, indices):
    """take the requested xyz planes, transposed consistently for display."""
    assert values.ndim == 3 and len(indices) == 3
    return [np.take(values, indices[axis], axis=axis).T for axis in range(3)]


def annotation_slice_indices(labels, landmark_centers):
    """center the three planes on fixed annotation bounds, independent of the warp."""
    if len(landmark_centers):
        coordinates = landmark_centers
    else:
        coordinates = np.argwhere(labels > 0)
    assert len(coordinates), "annotation region is empty"
    center = np.floor((coordinates.min(axis=0) + coordinates.max(axis=0)) / 2).astype(int)
    return np.clip(center, 0, np.asarray(labels.shape) - 1).tolist()


def case_slice_indices(case):
    centers = np.asarray([row["center_voxel_xyz"] for row in case["scores"]["landmarks"]], dtype=np.float64).reshape(-1, 3) if case["identity"]["dataset"] == "resect" else np.empty((0, 3), dtype=np.float64)
    with np.load(case["scores"]["initial_map_path"], allow_pickle=False) as arrays:
        return annotation_slice_indices(arrays["labels"], centers)


def scale_key(case):
    return f"rf{case['identity']['rf']}_{case['scorer']}"


def fit_scales(cases, cfg):
    """fit one display range per rf/objective across every displayed annotation-centered validation slice."""
    groups = {}
    for case in cases:
        groups.setdefault(scale_key(case), []).append(case)
    scales = {}
    for key, group in sorted(groups.items()):
        pixels = []
        for case in group:
            indices = case_slice_indices(case)
            for state in ("initial", "final"):
                with np.load(case["scores"][f"{state}_map_path"], allow_pickle=False) as arrays:
                    slices = slice_planes(arrays["score"], indices)
                pixels.extend(plane.ravel() for plane in slices)
        values = np.concatenate(pixels)
        assert np.isfinite(values).all()
        lower, upper = np.quantile(values, list(cfg.scale_quantiles))
        assert lower < upper, f"constant visualization scores: {key}"
        scorer = group[0]["scorer"]
        provenance = group[0]["identity"]["provenance"][scorer]
        assert all(case["identity"]["provenance"][scorer] == provenance for case in group)
        scales[key] = {"vmin": float(lower), "vmax": float(upper), "scorer_provenance": provenance}
    return scales


def render_sample(fixed, moving, registered, initial_scores, final_scores, affine, indices, scale, title, path, cfg):
    """make two plain three-axis blocks, with a fixed/moving/score column order."""
    shape = fixed.shape
    assert moving.shape == registered.shape == initial_scores.shape == final_scores.shape == shape
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    normalization = Normalize(vmin=scale["vmin"], vmax=scale["vmax"], clip=True)
    fig = plt.figure(figsize=list(cfg.figure_size), dpi=int(cfg.dpi), facecolor="white")
    outer = fig.add_gridspec(2, 1, left=0.08, right=0.995, bottom=0.005, top=0.95, hspace=0.10)
    for state, images, maps in ((0, moving, initial_scores), (1, registered, final_scores)):
        grid = outer[state].subgridspec(3, 3, wspace=0.015, hspace=0.015)
        first, second, score = slice_planes(fixed, indices), slice_planes(images, indices), slice_planes(maps, indices)
        for axis in range(3):
            remaining = [index for index in range(3) if index != axis]
            aspect = spacing[remaining[1]] / spacing[remaining[0]]
            for column, image in enumerate((first[axis], second[axis], first[axis])):
                ax = fig.add_subplot(grid[axis, column])
                ax.imshow(image, cmap="gray", vmin=0, vmax=1, origin="lower", aspect=aspect, interpolation="nearest")
                if column == 2:
                    ax.imshow(score[axis], cmap=cfg.colormap, norm=normalization, alpha=float(cfg.heatmap_alpha), origin="lower", aspect=aspect, interpolation="nearest")
                ax.set_axis_off()
                if axis == 0:
                    ax.set_title(("Fixed", "Moving", "Score")[column], fontsize=10, pad=3)
                if column == 0:
                    ax.text(-0.035, 0.5, "XYZ"[axis], transform=ax.transAxes, ha="right", va="center", fontsize=9)
        box = outer[state].get_position(fig)
        fig.text(0.012, (box.y0 + box.y1) / 2, ("Unregistered", "Registered")[state], rotation=90, ha="left", va="center", fontsize=10)
    fig.suptitle(title, fontsize=11, y=0.985)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(cfg.dpi), facecolor="white")
    plt.close(fig)


def visualize(cfg, output_dir):
    """render saved fields and scores; freeze shared validation display scales for test."""
    cases = read_cases(cfg)
    settings = cfg.eval.registration_score.visualization
    split = str(cfg.eval.registration_score.analysis.split)
    assert settings.slice_center == "annotation_bounds"
    if settings.scales_path is None:
        assert split == "val", "test visualization requires validation display scales"
        protocol = {
            "split": "val", "colormap": str(settings.colormap),
            "heatmap_alpha": float(settings.heatmap_alpha), "scale_quantiles": list(settings.scale_quantiles),
            "scale_source": "all displayed annotation-centered planes, both states, all datasets and warp producers",
            "slice_center": str(settings.slice_center),
            "scales": fit_scales(cases, settings),
            "validation_records": sorted({case["record_path"] for case in cases}),
        }
    else:
        protocol = json.loads(Path(settings.scales_path).read_text())
        assert protocol["split"] == "val"
        assert protocol["slice_center"] == settings.slice_center
        assert protocol["colormap"] == settings.colormap and protocol["heatmap_alpha"] == settings.heatmap_alpha
        assert protocol["scale_quantiles"] == list(settings.scale_quantiles)
    write_json(output_dir / "visualization_scales.json", protocol)
    by_record = {}
    for case in cases:
        by_record.setdefault(case["record_path"], []).append(case)
    manifest = []
    for record_path, group in by_record.items():
        record = json.loads(Path(record_path).read_text())
        registration = OmegaConf.load(Path(record_path).parents[1] / "registration_config.yaml")
        assert not registration.dataset.synthesize_moving_image
        fixed, _, affine = load_native_nifti_tensor_raw(Path(record["identity"]["inputs"]["fixed"]["path"]))
        moving, _, moving_affine = load_native_nifti_tensor_raw(Path(record["identity"]["inputs"]["moving"]["path"]))
        assert torch.allclose(affine, moving_affine)
        fixed = minmax_normalize_values(fixed)
        moving = minmax_normalize_values(moving)
        with np.load(record["field_path"], allow_pickle=False) as arrays:
            field = torch.from_numpy(arrays["displacement_xyz"])
            assert np.allclose(arrays["affine"], affine.numpy())
        registered = warp_volume(moving, field)[0, 0].numpy()
        fixed, moving = fixed[0, 0].numpy(), moving[0, 0].numpy()
        for case in group:
            identity = case["identity"]
            indices = case_slice_indices(case)
            scale = protocol["scales"][scale_key(case)]
            assert identity["provenance"][case["scorer"]] == scale["scorer_provenance"]
            with np.load(case["scores"]["initial_map_path"], allow_pickle=False) as arrays:
                initial = arrays["score"]
            with np.load(case["scores"]["final_map_path"], allow_pickle=False) as arrays:
                final = arrays["score"]
            path = output_dir / "visualizations" / identity["dataset"] / identity["solver"] / identity["producer"] / scale_key(case) / f"{identity['sample_id']}.png"
            render_sample(fixed, moving, registered, initial, final, affine.numpy(), indices, scale, f"{identity['dataset']} · {identity['sample_id']}", path, settings)
            manifest.append({
                "path": str(path.resolve()), "record_path": record_path, "dataset": identity["dataset"],
                "sample_id": identity["sample_id"], "solver": identity["solver"], "registration_model": identity["producer"],
                "receptive_field": identity["rf"], "scoring_model": case["scorer"], "scale": scale_key(case),
                "slice_indices_xyz": indices, "slice_center": settings.slice_center,
            })
    for key, scale in protocol["scales"].items():
        fig, ax = plt.subplots(figsize=(1.2, 4), dpi=int(settings.dpi))
        fig.colorbar(ScalarMappable(norm=Normalize(scale["vmin"], scale["vmax"]), cmap=settings.colormap), cax=ax)
        path = output_dir / "visualizations" / "scales" / f"{key}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    write_json(output_dir / "visualization_manifest.json", {"figures": manifest, "layout": "two states, three xyz rows per state, fixed/moving/score columns"})
