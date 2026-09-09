"""prepare the released TRUSTED voxel data and its original patient folds."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

import nibabel as nib
import numpy as np
from scipy.ndimage import (
    affine_transform,
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    binary_opening,
    center_of_mass,
    label,
)


# Fixed preparation recipe; these are data-format choices, not solver settings.
SPACING_MM = 2.0
FORMAT = "trusted_voxel_v6"
NOISE_LEVELS = (0, 2, 4, 6, 8, 10)
US_SUPPORT_MORPHOLOGY_RADIUS_PIXELS = 4
US_SUPPORT_DILATION_RADIUS_PIXELS = 3
US_PREVIEW_SEARCH_SLICES = 64
US_PREVIEW_MAX_OCCUPANCY_RATIO = 0.25
# Source: release README.txt US_cv1--5 / IRCAD/trusted_code_nsd reganalysis.yml,
# commit 1444db4938e3d5912f974828eb467da11061855f. Never generate new folds.
OFFICIAL_FOLDS = (
    ("263R", "263L", "794R", "794L", "592R", "206R", "206L", "579R", "579L", "915L", "250R", "250L"),
    ("561R", "418R", "418L", "636R", "258R", "258L", "283L", "610L", "517R", "517L"),
    ("443R", "506R", "506L", "641R", "641L", "398R", "711L", "532R", "532L", "371R", "721L", "735R", "680L"),
    ("755R", "755L", "510R", "510L", "701R", "701L", "948R", "948L", "329R", "329L", "704L", "399R"),
    ("861R", "861L", "200R", "220R", "716R", "348R", "348L", "466R", "466L", "738R", "314R", "314L"),
)


def read_official_folds(root):
    """verify that the downloaded release has exactly the published folds."""
    readme = (root / "README.txt").read_text()
    folds = tuple(
        tuple(ast.literal_eval(re.search(rf"US_cv{i}\s*=\s*(\[[^\n]+\])", readme)[1]))
        for i in range(1, 6)
    )
    assert folds == OFFICIAL_FOLDS, "TRUSTED release folds differ from the pinned protocol"
    ids = [kidney for fold in folds for kidney in fold]
    assert len(ids) == len(set(ids)) == 59
    patients = [{kidney[:-1] for kidney in fold} for fold in folds]
    assert sum(map(len, patients)) == len(set.union(*patients)) == 39
    image_ids = {p.name.removesuffix("_imgUS.nii.gz") for p in (root / "US_DATA/US_images").glob("*_imgUS.nii.gz")}
    assert image_ids == set(ids), "US images and official registration pairs differ"
    return folds


def load_landmarks(path):
    points = np.loadtxt(path, dtype=np.float64)
    assert points.shape == (7, 3) and np.isfinite(points).all(), path
    return points


def load_transform(path):
    matrix = np.loadtxt(path, dtype=np.float64)
    assert matrix.shape == (4, 4) and np.isfinite(matrix).all(), path
    np.testing.assert_allclose(matrix[3], [0, 0, 0, 1])
    assert np.linalg.det(matrix[:3, :3]) > 0, path
    return matrix


def ct_grid(image):
    """cover the native CT voxel centres with our shared 2 mm grid."""
    spacing = nib.affines.voxel_sizes(image.affine)
    direction = image.affine[:3, :3] / spacing
    np.testing.assert_allclose(direction.T @ direction, np.eye(3), atol=1e-5)
    shape = tuple((np.ceil((np.asarray(image.shape) - 1) * spacing / SPACING_MM).astype(int) + 1).tolist())
    affine = image.affine.copy()
    affine[:3, :3] = direction * SPACING_MM
    return shape, affine


def resample(values, source_affine, shape, affine, order):
    lookup = np.linalg.inv(source_affine) @ affine
    return affine_transform(
        values, lookup[:3, :3], lookup[:3, 3], output_shape=shape,
        order=order, mode="constant", cval=0, prefilter=False,
    )


def disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return x * x + y * y <= radius * radius


def ultrasound_acquisition_support(values):
    """find the real sweep and isolate its fan from baked-in graphics."""
    assert values.ndim == 3
    early_nonzero = np.count_nonzero(
        values[:, :, :US_PREVIEW_SEARCH_SLICES + 1], axis=(0, 1)
    )
    assert np.all(early_nonzero > 0)
    occupancy_ratios = early_nonzero[1:] / early_nonzero[:-1]
    sweep_start = int(np.argmin(occupancy_ratios)) + 1
    assert occupancy_ratios[sweep_start - 1] < US_PREVIEW_MAX_OCCUPANCY_RATIO, (
        "US volume has no clear transition from the preview frames to the sweep"
    )
    projected_signal = values[:, :, sweep_start:].max(axis=2) > 0
    structure = disk(US_SUPPORT_MORPHOLOGY_RADIUS_PIXELS)
    opened = binary_opening(projected_signal, structure=structure)
    components, count = label(opened)
    assert count > 0, "US volume has no connected signal after support-mask opening"
    counts = np.bincount(components.ravel())
    main_label = np.argmax(counts[1:]) + 1
    support = binary_closing(components == main_label, structure=structure)
    support = binary_fill_holes(support)
    support = binary_dilation(
        support,
        structure=disk(US_SUPPORT_DILATION_RADIUS_PIXELS),
    )
    assert support.any()
    return support, sweep_start


def save_volume(path, values, affine):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(values, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


def kidney_mask(mask_image, landmarks_world):
    """select one CT kidney for evaluation only, using the two largest components."""
    components, count = label(np.asanyarray(mask_image.dataobj) > 0)
    assert count >= 2, "bilateral CT mask must contain two kidneys"
    counts = np.bincount(components.ravel())
    largest = np.argsort(counts[1:])[-2:] + 1
    centres = np.asarray(center_of_mass(components > 0, components, largest))
    centres_world = nib.affines.apply_affine(mask_image.affine, centres)
    selected = largest[np.argmin(np.linalg.norm(centres_world - landmarks_world.mean(axis=0), axis=1))]
    return (components == selected).astype(np.uint8)


def normalized_points(points, affine, shape):
    voxels = nib.affines.apply_affine(np.linalg.inv(affine), points)
    normalized = 2 * voxels / (np.asarray(shape) - 1) - 1
    assert np.all(np.abs(normalized) <= 1), "landmarks outside prepared CT coverage"
    return normalized.tolist()


def prepare_pair(root, output, kidney, fold, repetition, noise):
    """place US into the CT frame once, keeping the original US metric scale."""
    patient = kidney[:-1]
    case = f"{kidney}-repeat{repetition}"
    ct_path = root / f"CT_DATA/CT_images/{patient}_imgCT.nii.gz"
    us_path = root / f"US_DATA/US_images/{kidney}_imgUS.nii.gz"
    ct = nib.load(ct_path)
    us = nib.load(us_path)
    assert len(ct.shape) == len(us.shape) == 3
    shape, affine = ct_grid(ct)
    ct_ldk = load_landmarks(root / f"CT_DATA/CT_landmarks/GT_estimated_ldksCT/{kidney}_ldkCT.txt")
    us_ldk = load_landmarks(root / f"US_DATA/US_landmarks/GT_estimated_ldksUS/{kidney}_ldkUS.txt")
    back = load_transform(root / f"CT_DATA/CT_tbackldk_transforms/{patient}tbackldk.txt")
    init_path = root / f"Initial_Transforms_from_noisy_landmarks/ldks_transforms_std{noise}.0/{kidney}Tinit{repetition}.txt"
    initial = back @ load_transform(init_path)
    ct_world = nib.affines.apply_affine(back, ct_ldk)
    ct_inimg = load_landmarks(root / f"CT_DATA/CT_landmarks_inimg/GT_estimated_ldksCT/{kidney}_ldkCT.txt")
    np.testing.assert_allclose(ct_world, ct_inimg, atol=1e-4)
    initialized_us = nib.affines.apply_affine(initial, us_ldk)
    reference = normalized_points(ct_world[[0]], affine, shape)
    target = normalized_points(initialized_us[[0]], affine, shape)
    paths = {name: f"cases/{case}/{name}.nii.gz" for name in ("ct", "us", "ct_mask", "us_mask", "ct_valid", "us_valid")}
    for name, image, image_affine in (("ct", ct, ct.affine), ("us", us, initial @ us.affine)):
        values = np.asarray(image.dataobj, dtype=np.float32)
        if name == "us":
            support_2d, sweep_start = ultrasound_acquisition_support(values)
            values *= support_2d[:, :, None]
            values[:, :, :sweep_start] = 0
            support = np.broadcast_to(support_2d[:, :, None], image.shape).astype(np.uint8)
            support[:, :, :sweep_start] = 0
            source_us_support = support
        else:
            support = np.ones(image.shape, dtype=np.uint8)
        prepared = resample(values, image_affine, shape, affine, order=1)
        assert np.isfinite(prepared).all()
        save_volume(output / paths[name], prepared, affine)
        del values, prepared
        support = resample(support, image_affine, shape, affine, order=0)
        save_volume(output / paths[f"{name}_valid"], support, affine)
    us_landmark_voxels = nib.affines.apply_affine(np.linalg.inv(us.affine), us_ldk)
    us_landmark_indices = np.rint(us_landmark_voxels).astype(int)
    assert np.all(us_landmark_indices >= 0)
    assert np.all(us_landmark_indices < np.asarray(source_us_support.shape))
    assert source_us_support[
        us_landmark_indices[:, 0], us_landmark_indices[:, 1], us_landmark_indices[:, 2]
    ].all(), (
        f"US support excludes a released landmark: {kidney}"
    )
    for name, path, image_affine in (
        ("ct", root / f"CT_DATA/CT_masks/GT_estimated_masksCT/{patient}_maskCT.nii.gz", ct.affine),
        ("us", root / f"US_DATA/US_masks/GT_estimated_masksUS/{kidney}_maskUS.nii.gz", initial @ us.affine),
    ):
        image = nib.load(path)
        original = ct if name == "ct" else us
        assert image.shape == original.shape
        np.testing.assert_allclose(image.affine, original.affine, atol=1e-4)
        values = kidney_mask(image, ct_world) if name == "ct" else (np.asanyarray(image.dataobj) > 0).astype(np.uint8)
        if name == "us":
            assert np.all(~values.astype(bool) | source_us_support.astype(bool)), (
                f"US support excludes part of the released kidney mask: {kidney}"
            )
        prepared = resample(values, image_affine, shape, affine, order=0)
        assert prepared.any(), f"empty prepared {name} kidney: {case}"
        save_volume(output / paths[f"{name}_mask"], prepared, affine)
    return {
        "sample_id": case, "orig_id": patient, "kidney_id": kidney,
        "official_fold": fold, "noise_std_mm": noise, "repetition": repetition,
        "category": "default", "transform_type": "provided",
        "fixed_subject_id": patient, "moving_subject_id": patient,
        "fixed_modality_id": "CT", "moving_modality_id": "US",
        "fixed_relfile": paths["ct"], "moving_relfile": paths["us"],
        "fixed_label_map_relfile": paths["ct_mask"], "moving_label_map_relfile": paths["us_mask"],
        "fixed_mask_relfile": paths["ct_valid"], "moving_mask_relfile": paths["us_valid"],
        "reference_landmarks": reference, "target_landmarks": target,
        "ct_landmarks_world": ct_world.tolist(), "us_landmarks_world": us_ldk.tolist(),
        "initial_us_to_ct_world": initial.tolist(),
        "spacing_mm": nib.affines.voxel_sizes(affine).tolist(),
        "source_ct_affine": ct.affine.tolist(), "source_us_affine": us.affine.tolist(),
        "initialization_relfile": str(init_path.relative_to(root)),
        "initialization_sha256": hashlib.sha256(init_path.read_bytes()).hexdigest(),
        "moving_resampled_to_fixed_grid": True, "preprocessing_format": FORMAT,
        "us_support_method": "detect_preview_then_nonzero_sweep_projection_open_largest_close_fill",
        "us_support_morphology_radius_pixels": US_SUPPORT_MORPHOLOGY_RADIUS_PIXELS,
        "us_support_dilation_radius_pixels": US_SUPPORT_DILATION_RADIUS_PIXELS,
        "us_preview_slices_removed": sweep_start,
    }


def write_metadata(output, filename, rows, split_rows, source):
    """write the repo's normal metadata schema, with no cross-fold runner."""
    splits = {}
    for split, pairs in split_rows.items():
        samples = [
            {"id": row["pair_index"], "orig_id": row["orig_id"], "category": "default",
             "modality_relfiles": {"ct": row["fixed_relfile"], "us": row["moving_relfile"]}}
            for row in pairs
        ]
        splits[split] = {"n_samples": len(samples), "samples": samples}
    metadata = {
        "source": source, "total_n_samples": len(rows),
        "categories": {"default": {"category_n_samples": len(rows), "splits": splits}},
        "registration_pairs": split_rows,
    }
    (output / filename).write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def preprocess_trusted(root, output, noise_std_mm=0):
    root, output = Path(root).resolve(), Path(output).resolve()
    assert root != output and root not in output.parents, "output must be outside the source release"
    assert noise_std_mm in NOISE_LEVELS
    output.mkdir(parents=True, exist_ok=False)
    folds = read_official_folds(root)
    rows = []
    for fold_index, fold in enumerate(folds, start=1):
        for kidney in fold:
            for repetition in range(1 if noise_std_mm == 0 else 5):
                print(f"Preparing {kidney}, fold {fold_index}, repetition {repetition}", flush=True)
                row = prepare_pair(root, output, kidney, fold_index, repetition, noise_std_mm)
                row["pair_index"] = len(rows)
                rows.append(row)
    source = {
        "format": FORMAT, "dataset": "TRUSTED", "doi": "10.1038/s41597-025-04467-1",
        "spacing_policy": "ct_frame_isotropic", "spacing_mm": SPACING_MM, "noise_std_mm": noise_std_mm,
        "tre_space": "native_us_world_mm", "mask_metrics_grid": "prepared_ct_2mm",
        "us_support_method": "detect_preview_then_nonzero_sweep_projection_open_largest_close_fill",
        "us_support_morphology_radius_pixels": US_SUPPORT_MORPHOLOGY_RADIUS_PIXELS,
        "us_support_dilation_radius_pixels": US_SUPPORT_DILATION_RADIUS_PIXELS,
        "us_preview_search_slices": US_PREVIEW_SEARCH_SLICES,
        "us_preview_max_occupancy_ratio": US_PREVIEW_MAX_OCCUPANCY_RATIO,
        "official_fold_kidneys": folds,
        "readme_sha256": hashlib.sha256((root / "README.txt").read_bytes()).hexdigest(),
    }
    write_metadata(output, "dataset_full.json", rows, {"train": [], "val": [], "test": rows}, source)
    custom = {"train": [], "val": [r for r in rows if r["official_fold"] == 1], "test": [r for r in rows if r["official_fold"] != 1]}
    write_metadata(output, "dataset_metadata.json", rows, custom, {**source, "split_protocol": "official_fold_1_val_rest_test"})
    for fold in range(1, 6):
        splits = {"train": [r for r in rows if r["official_fold"] != fold], "val": [], "test": [r for r in rows if r["official_fold"] == fold]}
        write_metadata(output, f"dataset_fold{fold}.json", rows, splits, {**source, "held_out_official_fold": fold})
    (output / "COMPLETE.json").write_text(json.dumps({"format": FORMAT, "num_pairs": len(rows)}, indent=2) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--noise-std-mm", type=int, choices=NOISE_LEVELS, default=0)
    args = parser.parse_args()
    preprocess_trusted(args.input_dir, args.output_dir, args.noise_std_mm)


if __name__ == "__main__":
    main()
