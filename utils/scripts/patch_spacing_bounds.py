import argparse
import json
from pathlib import Path

import numpy as np
import torch


def _load_samples(metadata_path, split):
    with Path(metadata_path).open("r") as f:
        metadata = json.load(f)

    samples = []
    for category_name, category_metadata in metadata["categories"].items():
        for sample in category_metadata["splits"][split]["samples"]:
            samples.append((category_name, sample))
    return samples


def _split_keys(metadata_path, split):
    return {
        (category_name, sample["orig_id"])
        for category_name, sample in _load_samples(metadata_path, split)
    }


def _load_cached_samples(cache_dir, modality, allowed_keys):
    samples = []
    for meta_path in sorted(Path(cache_dir).glob("*.meta.pt")):
        meta = torch.load(meta_path, weights_only=False)
        sample_key = (meta["category"], meta["orig_id"])
        if sample_key not in allowed_keys:
            continue
        shape = tuple(int(v) for v in meta[f"{modality}__shape"][1:])
        samples.append(
            (
                meta["category"],
                {
                    "orig_id": meta["orig_id"],
                    "spatial_size": shape,
                    "modality_relfiles": {modality: meta_path.name},
                },
            )
        )
    return samples


def _post_spacing_shape(shape, zooms, spacing):
    return tuple(
        int(round((axis_size - 1) * axis_zoom / spacing + 1))
        for axis_size, axis_zoom in zip(shape, zooms)
    )


def _n_grid_cells(post_shape, patch_size):
    axis_cells = [
        post_axis_size // patch_axis_size
        for post_axis_size, patch_axis_size in zip(post_shape, patch_size)
    ]
    return int(np.prod(axis_cells)), axis_cells


def _can_sample_count(shape, zooms, spacing, patch_size, count):
    post_shape = _post_spacing_shape(shape, zooms, spacing)
    n_cells, axis_cells = _n_grid_cells(post_shape, patch_size)
    return n_cells >= count, post_shape, axis_cells, n_cells


def _max_spacing_for_sample(shape, zooms, patch_size, count, low, high, steps):
    lo = low
    hi = high
    for _ in range(steps):
        mid = (lo + hi) / 2.0
        ok, _, _, _ = _can_sample_count(shape, zooms, mid, patch_size, count)
        if ok:
            lo = mid
        else:
            hi = mid
    ok, post_shape, axis_cells, n_cells = _can_sample_count(
        shape, zooms, lo, patch_size, count
    )
    assert ok, f"binary search ended at infeasible spacing {lo}"
    return lo, post_shape, axis_cells, n_cells


def _load_volume_info(sample, modality, zooms):
    relfile = sample["modality_relfiles"][modality]
    shape = tuple(int(v) for v in sample["spatial_size"])
    assert len(shape) == 3, f"expected 3D image, got {shape} for {relfile}"
    return relfile, shape, zooms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="ds/synthetic_romain.json")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--root", default="ds/synthetic")
    parser.add_argument("--split", default="train")
    parser.add_argument("--modality", default="c1")
    parser.add_argument("--zooms", nargs=3, type=float, default=[0.75, 0.75, 0.75])
    parser.add_argument("--patch-size", nargs=3, type=int, default=[32, 32, 32])
    parser.add_argument("--counts", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--low", type=float, default=0.05)
    parser.add_argument("--high", type=float, default=8.0)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()

    patch_size = tuple(args.patch_size)
    zooms = tuple(args.zooms)
    if args.cache_dir is None:
        samples = _load_samples(args.metadata, args.split)
        source = args.metadata
    else:
        allowed_keys = _split_keys(args.metadata, args.split)
        samples = _load_cached_samples(args.cache_dir, args.modality, allowed_keys)
        source = args.cache_dir
    assert samples, f"no samples found in {source} split={args.split}"

    volume_infos = []
    for category_name, sample in samples:
        relfile, shape, sample_zooms = _load_volume_info(
            sample,
            args.modality,
            zooms,
        )
        volume_infos.append(
            {
                "category": category_name,
                "orig_id": sample["orig_id"],
                "relfile": relfile,
                "shape": shape,
                "zooms": sample_zooms,
            }
        )

    print(f"source: {source}")
    print(f"split: {args.split}")
    print(f"modality: {args.modality}")
    print(f"zooms: {zooms}")
    print(f"n_volumes: {len(volume_infos)}")
    print(f"patch_size: {patch_size}")
    print()

    for count in args.counts:
        per_sample = []
        for info in volume_infos:
            max_spacing, post_shape, axis_cells, n_cells = _max_spacing_for_sample(
                shape=info["shape"],
                zooms=info["zooms"],
                patch_size=patch_size,
                count=count,
                low=args.low,
                high=args.high,
                steps=args.steps,
            )
            per_sample.append((max_spacing, post_shape, axis_cells, n_cells, info))

        worst = min(per_sample, key=lambda item: item[0])
        max_spacing, post_shape, axis_cells, n_cells, info = worst
        print(f"count={count}")
        print(f"  upper_bound_all_volumes: {max_spacing:.6f} mm")
        print(
            "  limiting_volume: "
            f"{info['category']} orig_id={info['orig_id']} relfile={info['relfile']}"
        )
        print(f"  limiting_original_shape: {info['shape']}")
        print(f"  limiting_post_spacing_shape: {post_shape}")
        print(f"  limiting_grid_cells: {axis_cells} product={n_cells}")
        print()


if __name__ == "__main__":
    main()
