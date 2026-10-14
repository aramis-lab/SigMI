import json
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, generate_binary_structure, label

from eval.registration_score.analysis import read_cases
from utils.offline_logging import write_json


def cluster_summary(maps, threshold, connectivity, minimum_volume_mm3):
    """describe low-score islands in physical space without hiding invalid support."""
    roi = maps["labels"] > 0
    valid = roi & maps["valid"]
    low = valid & (maps["score"] < threshold)
    components, count = label(low, structure=generate_binary_structure(3, connectivity))
    voxel_volume = abs(float(np.linalg.det(maps["affine"][:3, :3])))
    clusters = []
    for index, slices in enumerate(find_objects(components), start=1):
        selected = components[slices] == index
        n_voxels = int(selected.sum())
        volume = n_voxels * voxel_volume
        if volume < minimum_volume_mm3:
            continue
        offset = maps["crop_start_xyz"] + np.asarray([axis.start for axis in slices])
        local_centroid = np.asarray(np.where(selected)).mean(axis=1)
        center = offset + local_centroid
        world = maps["affine"] @ np.r_[center, 1]
        values = maps["score"][slices][selected]
        clusters.append({
            "component": index, "n_voxels": n_voxels, "volume_mm3": volume,
            "centroid_voxel_xyz": center.tolist(), "centroid_world_xyz_mm": world[:3].tolist(),
            "bbox_start_xyz": offset.tolist(),
            "bbox_stop_xyz": (maps["crop_start_xyz"] + np.asarray([axis.stop for axis in slices])).tolist(),
            "score_mean": float(values.mean()), "score_min": float(values.min()),
            "annotation_labels": np.unique(maps["labels"][slices][selected]).tolist(),
        })
    return {
        "threshold": threshold, "roi_count": int(roi.sum()), "valid_count": int(valid.sum()),
        "coverage": float(valid.sum() / roi.sum()),
        "low_score_fraction_of_valid": float(low.sum() / valid.sum()) if valid.any() else None,
        "n_components_before_size_filter": count, "clusters": clusters,
    }


def analyze_clusters(cfg, output_dir):
    """explore local cutoffs on validation and reuse that frozen protocol on test."""
    cases = read_cases(cfg)
    if cfg.eval.registration_score.analysis.split == "val":
        path = output_dir / "validation_cluster_protocol.json"
        assert len(cfg.eval.registration_score.analysis.local_thresholds) > 0, "provide explicit validation local-score thresholds"
        protocol = {
            "split": "val", "thresholds": list(cfg.eval.registration_score.analysis.local_thresholds),
            "connectivity": int(cfg.eval.registration_score.analysis.cluster_connectivity),
            "minimum_volume_mm3": float(cfg.eval.registration_score.analysis.minimum_cluster_volume_mm3),
            "provenance": {f"{case['identity']['rf']}:{case['scorer']}": case["identity"]["provenance"][case["scorer"]] for case in cases},
        }
        assert not path.exists(), "use a new Hydra run directory for a different validation exploration"
        write_json(path, protocol)
    else:
        assert cfg.eval.registration_score.analysis.split == "test"
        assert len(cfg.eval.registration_score.analysis.local_thresholds) == 0, "test reads local thresholds only from the validation protocol"
        path = Path(cfg.eval.registration_score.analysis.cluster_protocol_path)
        protocol = json.loads(path.read_text())
        assert protocol["split"] == "val"
    for case in cases:
        identity = case["identity"]
        assert identity["provenance"][case["scorer"]] == protocol["provenance"][f"{identity['rf']}:{case['scorer']}"]
        destination = output_dir / "clusters" / identity["dataset"] / identity["solver"] / f"rf{identity['rf']}" / identity["producer"] / f"trial_{identity['trial']}" / f"{identity['sample_id']}_{case['scorer']}.json"
        result = {"identity": identity, "scorer": case["scorer"], "protocol_path": str(path.resolve()), "states": {}}
        for state in ("initial", "final"):
            with np.load(case["scores"][f"{state}_map_path"], allow_pickle=False) as arrays:
                maps = {key: arrays[key] for key in arrays.files}
            result["states"][state] = [cluster_summary(maps, float(threshold), protocol["connectivity"], protocol["minimum_volume_mm3"]) for threshold in protocol["thresholds"]]
        write_json(destination, result)
