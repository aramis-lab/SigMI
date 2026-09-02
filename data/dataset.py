import hashlib
import json
import random
import re
import shutil
from functools import partial
from pathlib import Path
from typing import Literal

import monai.transforms as mT
import nibabel as nib
import numpy as np
import torch.nn.functional as F
from filelock import FileLock
from monai.transforms import MapTransform
from omegaconf import OmegaConf

from data.wrappers import VariantDataset
from monai_npy.dataset import MemmappedPersistentDataset


Split = Literal["train", "val", "test"]
_VARIANT_CROP_START_KEY = "variant_crop_start"
_VARIANT_CROP_END_KEY = "variant_crop_end"


def _regex_text(sample_file, root, regex_target):
    if regex_target == "name":
        return sample_file.name
    if regex_target == "relative_path":
        return sample_file.relative_to(root).as_posix()
    raise ValueError(f"Unsupported sample_regex_target: {regex_target}")


def _modality_code(captures):
    if "modality_code" in captures and captures["modality_code"] is not None:
        return captures["modality_code"]
    modality_codes = [
        (name.removeprefix("modality_code_"), value)
        for name, value in captures.items()
        if name.startswith("modality_code_") and value is not None
    ]
    assert len(modality_codes) == 1, f"Expected exactly one modality code: {captures}"
    code_prefix, code = modality_codes[0]
    return f"{code_prefix}_{code}"


def _orig_index(captures):
    if "orig_index" in captures and captures["orig_index"] is not None:
        return captures["orig_index"]
    orig_indices = [
        value
        for name, value in captures.items()
        if name.startswith("orig_index_") and value is not None
    ]
    assert len(orig_indices) == 1, f"Expected exactly one orig index: {captures}"
    return orig_indices[0]


def _variant_code(captures):
    assert captures["variant_code"] is not None, f"Missing variant code: {captures}"
    return captures["variant_code"]


def _split_metadata(samples, sample_variants_enabled):
    split_metadata = {
        "n_samples": len({sample["id"] for sample in samples}),
        "samples": samples,
    }
    if sample_variants_enabled:
        split_metadata["n_variants"] = len(samples)
    return split_metadata


def _sampling_geometry(image):
    """derive canonical geometry needed to plan spacing-aware batches."""
    image = nib.as_closest_canonical(image)
    assert len(image.shape) == 3, f"Expected 3D image shape, got {image.shape}"
    return {
        "spatial_size": [int(value) for value in image.shape],
        "affine": np.asarray(image.affine, dtype=np.float64).tolist(),
    }


def _coordinate_crop_geometry(image_path, crop_start, crop_end):
    """derive geometry for one fixed coordinate crop without loading voxels."""
    image = nib.as_closest_canonical(nib.load(image_path))
    crop_start = np.asarray(crop_start, dtype=int)
    crop_end = np.asarray(crop_end, dtype=int)
    affine = np.asarray(image.affine, dtype=np.float64).copy()
    affine[:3, 3] = (affine @ np.append(crop_start, 1.0))[:3]
    return {
        "spatial_size": (crop_end - crop_start).tolist(),
        "affine": affine.tolist(),
    }


def create_metadata(data_cfg, seed, metadata_path=None):
    """index configured modalities and write deterministic dataset splits."""
    root = Path(data_cfg.root_dir)
    sample_regex = re.compile(data_cfg.sample_regex_pattern)
    sample_files = sorted(
        sample_file
        for glob_pattern in data_cfg.sample_glob_patterns
        for sample_file in root.glob(glob_pattern)
    )
    modality_name_by_code = {
        modality.code: modality.name for modality in data_cfg.modalities
    }
    category_name_by_code = {
        category.code: category.name for category in data_cfg.categories
    }

    samples_by_key = {}
    sample_id_by_key = {}
    for sample_file in sample_files:
        text = _regex_text(sample_file, root, data_cfg.sample_regex_target)
        match = sample_regex.fullmatch(text)
        assert match is not None, f"Sample path does not match sample regex: {text}"
        captures = match.groupdict()
        modality_code = _modality_code(captures)
        assert modality_code in modality_name_by_code, (
            f"Unknown modality code '{modality_code}' in {sample_file.name}"
        )
        modality_name = modality_name_by_code[modality_code]
        if "category_code" in captures and captures["category_code"] is not None:
            category_code = captures["category_code"]
            assert category_code in category_name_by_code, (
                f"Unknown category code '{category_code}' in {sample_file.name}"
            )
            category_name = category_name_by_code[category_code]
        else:
            assert len(data_cfg.categories) == 1, (
                "Regex has no category_code but config defines multiple categories"
            )
            category_name = data_cfg.categories[0].name
        orig_index = _orig_index(captures)
        logical_sample_key = f"{orig_index}_{category_name}"
        if logical_sample_key not in sample_id_by_key:
            sample_id_by_key[logical_sample_key] = len(sample_id_by_key)
        if data_cfg.sample_variants.enabled:
            variant = _variant_code(captures)
            sample_key = f"{logical_sample_key}_{variant}"
        else:
            variant = None
            sample_key = logical_sample_key
        relpath = str(sample_file.relative_to(root))
        if sample_key not in samples_by_key:
            samples_by_key[sample_key] = {
                "id": sample_id_by_key[logical_sample_key],
                "orig_id": orig_index,
                "category": category_name,
                "modality_relfiles": {modality_name: relpath},
            }
            if data_cfg.sample_variants.enabled:
                samples_by_key[sample_key]["variant"] = variant
        else:
            samples_by_key[sample_key]["modality_relfiles"][modality_name] = relpath

    all_samples = list(samples_by_key.values())
    samples_by_category = {}
    for sample in all_samples:
        samples_by_category.setdefault(sample["category"], {}).setdefault(
            sample["id"], []
        ).append(sample)
    split_sum = data_cfg.splits.train + data_cfg.splits.val + data_cfg.splits.test
    assert abs(split_sum - 1.0) < 1e-8, "Split ratios must sum to 1"
    splits_per_category = {}
    for category, samples_by_id in samples_by_category.items():
        sample_groups = list(samples_by_id.values())
        rng = random.Random(seed)
        rng.shuffle(sample_groups)
        n_train = int(len(sample_groups) * data_cfg.splits.train)
        n_val = int(len(sample_groups) * data_cfg.splits.val)
        splits_per_category[category] = {
            "train": [
                sample for group in sample_groups[:n_train] for sample in group
            ],
            "val": [
                sample
                for group in sample_groups[n_train : n_train + n_val]
                for sample in group
            ],
            "test": [
                sample for group in sample_groups[n_train + n_val :] for sample in group
            ],
        }

    metadata = {
        "total_n_samples": len(sample_id_by_key),
        "categories": {},
    }
    if data_cfg.sample_variants.enabled:
        metadata["total_n_variants"] = len(all_samples)
    for category, splits in splits_per_category.items():
        metadata["categories"][category] = {
            "category_n_samples": len(samples_by_category[category]),
            "splits": {
                split: _split_metadata(
                    samples,
                    sample_variants_enabled=data_cfg.sample_variants.enabled,
                )
                for split, samples in splits.items()
            },
        }
    path = Path(data_cfg.metadata.file) if metadata_path is None else Path(metadata_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=4))
    return metadata


def ensure_metadata(data_cfg, seed):
    """load dataset metadata, creating the configured split index when needed."""
    path = Path(data_cfg.metadata.file)
    if not data_cfg.metadata.generate:
        assert not data_cfg.metadata.force_overwrite, (
            "fixed metadata cannot enable force_overwrite"
        )
        assert path.exists(), (
            f"fixed metadata does not exist: {path}; run its explicit converter"
        )
        return json.loads(path.read_text())
    lock_path = path.parent / f"{path.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_path):
        if data_cfg.metadata.force_overwrite or not path.exists():
            return create_metadata(data_cfg, seed=seed, metadata_path=path)
        return json.loads(path.read_text())


def reset_cache(data_cfg):
    """clear the configured persistent cache when explicitly requested."""
    cache_dir = Path(data_cfg.cache.dir)
    if data_cfg.cache.force_rebuild and cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)


def _dataset_rows(data_cfg, metadata, split: Split, modality_keys):
    root = Path(data_cfg.root_dir)
    enabled_categories = [c.name for c in data_cfg.categories if c.enabled]
    rows = []
    for category in enabled_categories:
        samples = metadata["categories"][category]["splits"][split]["samples"]
        for sample in samples:
            if not all(key in sample["modality_relfiles"] for key in modality_keys):
                continue
            row = {
                key: root / sample["modality_relfiles"][key]
                for key in modality_keys
            }
            row.update(
                id=sample["id"],
                orig_id=sample["orig_id"],
                category=sample["category"],
            )
            rows.append(row)
    limit = data_cfg.limit_samples[split]
    if limit is not None:
        rows = rows[: int(limit)]
    return rows


def _modality_dataset_rows(
    data_cfg,
    metadata,
    split: Split,
    modality_subsets,
):
    modality_sampling = _normalize_modality_sampling(modality_subsets)
    sampling_rules = [
        ("single_variant", modality_sampling["single_variant"], True),
    ]
    if modality_sampling["cross_variant"] is not None:
        sampling_rules.append(
            ("cross_variant", modality_sampling["cross_variant"], False)
        )
    root = Path(data_cfg.root_dir)
    enabled_categories = [c.name for c in data_cfg.categories if c.enabled]
    modality_keys = [modality.name for modality in data_cfg.modalities]
    required_modalities = set(data_cfg.sample_variants.required_modalities)
    unknown_modalities = required_modalities.difference(modality_keys)
    assert not unknown_modalities, (
        f"Unknown required variant modalities: {sorted(unknown_modalities)}"
    )
    rows_by_sample = []
    for category in enabled_categories:
        samples = metadata["categories"][category]["splits"][split]["samples"]
        category_rows = {}
        for sample in samples:
            available_modalities = sample["modality_relfiles"]
            if not required_modalities.issubset(available_modalities):
                continue
            variant = (
                sample["variant"] if data_cfg.sample_variants.enabled else "default"
            )
            for rule_name, modality_subsets, require_distinct in sampling_rules:
                for target_modality, modalities in modality_subsets.items():
                    assert any(
                        modality in available_modalities for modality in modalities
                    ), (
                        f"Variant '{variant}' for sample "
                        f"'{sample['orig_id']}' has no candidate modality for "
                        f"'{rule_name}.{target_modality}'"
                    )
                if require_distinct:
                    assert any(
                        c1_modality != c2_modality
                        for c1_modality in modality_subsets["c1"]
                        for c2_modality in modality_subsets["c2"]
                        if c1_modality in available_modalities
                        and c2_modality in available_modalities
                    ), (
                        f"Variant '{variant}' for sample '{sample['orig_id']}' "
                        "has no distinct single_variant c1/c2 modality pair"
                    )
            row = {
                key: root / available_modalities[key]
                for key in modality_keys
                if key in available_modalities
            }
            row.update(
                id=sample["id"],
                orig_id=sample["orig_id"],
                category=sample["category"],
                variant=variant,
            )
            category_rows.setdefault(sample["id"], []).append(row)
        if modality_sampling["cross_variant_probability"] > 0.0:
            assert all(len(rows) >= 2 for rows in category_rows.values()), (
                "cross_variant sampling requires at least two variants per sample"
            )
        rows_by_sample.extend(category_rows.values())
    limit = data_cfg.limit_samples[split]
    if limit is not None:
        rows_by_sample = rows_by_sample[: int(limit)]
    return rows_by_sample


def _normalize_modality_sampling(modality_sampling):
    """normalize legacy same-variant and relation-aware sampling configs."""
    if OmegaConf.is_config(modality_sampling):
        modality_sampling = OmegaConf.to_container(
            modality_sampling,
            resolve=True,
        )
    if list(modality_sampling) == ["c1", "c2"]:
        normalized = {
            "cross_variant_probability": 0.0,
            "single_variant": modality_sampling,
            "cross_variant": None,
        }
    else:
        assert list(modality_sampling) == [
            "cross_variant_probability",
            "single_variant",
            "cross_variant",
        ], (
            "modality_sampling must define either c1/c2 or "
            "cross_variant_probability/single_variant/cross_variant"
        )
        normalized = modality_sampling

    probability = float(normalized["cross_variant_probability"])
    assert 0.0 <= probability <= 1.0, (
        "modality_sampling.cross_variant_probability must be between 0 and 1"
    )
    for rule_name in ("single_variant", "cross_variant"):
        modality_subsets = normalized[rule_name]
        if modality_subsets is None:
            assert rule_name == "cross_variant" and probability == 0.0, (
                "cross_variant modality lists are required when its probability "
                "is nonzero"
            )
            continue
        assert list(modality_subsets) == ["c1", "c2"], (
            f"modality_sampling.{rule_name} must define c1 and c2 in that order"
        )
        for target_modality, modalities in modality_subsets.items():
            assert modalities, (
                f"modality_sampling.{rule_name}.{target_modality} must not be empty"
            )
    return normalized


def _sampling_source_modalities(modality_sampling):
    return list(
        dict.fromkeys(
            modality
            for rule_name in ("single_variant", "cross_variant")
            if modality_sampling[rule_name] is not None
            for modalities in modality_sampling[rule_name].values()
            for modality in modalities
        )
    )


def get_sampling_geometries(data_cfg, seed, split: Split):
    """derive each post-preprocessing geometry in logical dataset index order."""
    metadata = ensure_metadata(data_cfg, seed)
    modality_sampling = _normalize_modality_sampling(data_cfg.modality_sampling)
    rows_by_sample = _modality_dataset_rows(
        data_cfg,
        metadata,
        split,
        modality_sampling,
    )
    crop_foreground = data_cfg.preprocessing.crop_foreground.enabled
    foreground_source = data_cfg.preprocessing.foreground_mask.source_key
    modality_configs = {modality.name: modality for modality in data_cfg.modalities}
    if (
        crop_foreground
        and data_cfg.preprocessing.crop_foreground.mode == "variant_intersection"
    ):
        _add_variant_intersection_crop_coordinates(
            rows_by_sample,
            source_key=foreground_source,
            crop_margin=data_cfg.preprocessing.crop_foreground.margin,
            modality_cfg=modality_configs[foreground_source],
        )

    def geometry(row):
        if crop_foreground:
            if (
                data_cfg.preprocessing.crop_foreground.mode
                == "variant_intersection"
            ):
                return _coordinate_crop_geometry(
                    row[foreground_source],
                    crop_start=row[_VARIANT_CROP_START_KEY],
                    crop_end=row[_VARIANT_CROP_END_KEY],
                )
            return _cropped_sampling_geometry(
                row[foreground_source],
                source_key=foreground_source,
                preprocessing=data_cfg.preprocessing,
                modality_cfg=modality_configs[foreground_source],
            )
        image_path = next(
            row[modality.name]
            for modality in data_cfg.modalities
            if modality.name in row
        )
        return _sampling_geometry(nib.load(image_path))

    variant_geometries = [
        [geometry(row) for row in sample_rows]
        for sample_rows in rows_by_sample
    ]
    if modality_sampling["cross_variant_probability"] > 0.0:
        for geometries in variant_geometries:
            reference = geometries[0]
            assert all(
                geometry["spatial_size"] == reference["spatial_size"]
                and np.allclose(geometry["affine"], reference["affine"])
                for geometry in geometries[1:]
            ), "cross_variant sampling requires identical variant geometry"
    return variant_geometries


def _nonzero_labelmap_mask(value):
    return value != 0


def nonzero_intensity_mask(value):
    return value > 0


def pooled_nonzero_mask(value, pool_size, threshold):
    """expand a pooled nonzero-majority mask back onto the image grid."""
    assert value.ndim == 4 and value.shape[0] == 1
    spatial_shape = tuple(int(size) for size in value.shape[1:])
    pooled = F.avg_pool3d(
        nonzero_intensity_mask(value).float(),
        kernel_size=pool_size,
        stride=pool_size,
    ) > threshold
    expanded = pooled
    for dimension in (-3, -2, -1):
        expanded = expanded.repeat_interleave(pool_size, dim=dimension)
    padding = tuple(
        value
        for size, expanded_size in reversed(
            tuple(zip(spatial_shape, expanded.shape[1:]))
        )
        for value in (0, size - expanded_size)
    )
    return F.pad(expanded, padding, value=False)


class CreateForegroundMaskd(MapTransform):
    """derive the canonical binary foreground mask from one loaded modality."""

    def __init__(self, source_key):
        super().__init__([source_key])
        self.source_key = source_key

    def __call__(self, data):
        result = dict(data)
        result["foreground_mask"] = result[self.source_key].bool()
        return result


class ApplyForegroundMaskd(MapTransform):
    """zero configured images outside one already-loaded foreground mask."""

    def __init__(self, keys, source_key, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys=allow_missing_keys)
        self.source_key = source_key

    def __call__(self, data):
        result = dict(data)
        mask = result[self.source_key].bool()
        for key in self.key_iterator(result):
            result[key] = result[key] * mask
        return result


class CropFromCoordinatesd(MapTransform):
    """crop every requested tensor with coordinates stored in the sample."""

    def __init__(self, keys, start_key, end_key, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys=allow_missing_keys)
        self.start_key = start_key
        self.end_key = end_key

    def __call__(self, data):
        result = dict(data)
        crop = mT.SpatialCrop(
            roi_start=result[self.start_key],
            roi_end=result[self.end_key],
        )
        for key in self.key_iterator(result):
            result[key] = crop(result[key])
        return result


def _foreground_mask_transforms(source_key, modality_cfg):
    """return the configured mask conversion and canonical mask transform."""
    mask_format = modality_cfg.mask_format
    transforms = []
    if mask_format == "nonzero_labelmap":
        transforms.append(mT.Lambdad(keys=[source_key], func=_nonzero_labelmap_mask))
    elif mask_format == "nonzero_intensity":
        transforms.append(mT.Lambdad(keys=[source_key], func=nonzero_intensity_mask))
    elif mask_format == "pooled_nonzero":
        transforms.append(
            mT.Lambdad(
                keys=[source_key],
                func=partial(
                    pooled_nonzero_mask,
                    pool_size=int(modality_cfg.mask_pool_size),
                    threshold=float(modality_cfg.mask_pool_threshold),
                ),
            )
        )
    elif mask_format != "none":
        raise ValueError(f"Unsupported mask format: {mask_format}")
    transforms.append(CreateForegroundMaskd(source_key=source_key))
    return transforms


def _needs_foreground_mask(preprocessing, requested_keys):
    return (
        preprocessing.foreground_mask.apply_to_images
        or preprocessing.crop_foreground.enabled
        or "foreground_mask" in requested_keys
    )


def _pre_cache_transforms(
    source_modalities,
    preprocessing,
    modality_configs,
    requested_keys=(),
):
    """build the single canonical preprocessing pipeline used before caching."""
    needs_foreground_mask = _needs_foreground_mask(preprocessing, requested_keys)
    foreground_source = preprocessing.foreground_mask.source_key
    loaded_keys = list(source_modalities)
    if needs_foreground_mask:
        loaded_keys = list(dict.fromkeys([*loaded_keys, foreground_source]))
    transforms = [
        mT.LoadImaged(loaded_keys, allow_missing_keys=True),
        mT.EnsureChannelFirstd(loaded_keys, allow_missing_keys=True),
        mT.EnsureTyped(loaded_keys, track_meta=True, allow_missing_keys=True),
        mT.Orientationd(loaded_keys, axcodes="RAS", allow_missing_keys=True),
    ]
    if needs_foreground_mask:
        transforms.extend(
            _foreground_mask_transforms(
                foreground_source,
                modality_configs[foreground_source],
            )
        )
    if preprocessing.foreground_mask.apply_to_images:
        transforms.append(
            ApplyForegroundMaskd(
                keys=source_modalities,
                source_key="foreground_mask",
                allow_missing_keys=True,
            )
        )
    transforms.append(mT.ScaleIntensityd(source_modalities, allow_missing_keys=True))
    if preprocessing.crop_foreground.enabled:
        crop_mode = preprocessing.crop_foreground.mode
        if crop_mode == "per_variant":
            transforms.append(
                mT.CropForegroundd(
                    keys=[*source_modalities, "foreground_mask"],
                    source_key="foreground_mask",
                    margin=preprocessing.crop_foreground.margin,
                    allow_missing_keys=True,
                )
            )
        elif crop_mode == "variant_intersection":
            transforms.extend(
                [
                    CropFromCoordinatesd(
                        keys=[*source_modalities, "foreground_mask"],
                        start_key=_VARIANT_CROP_START_KEY,
                        end_key=_VARIANT_CROP_END_KEY,
                        allow_missing_keys=True,
                    ),
                    mT.DeleteItemsd(
                        keys=[_VARIANT_CROP_START_KEY, _VARIANT_CROP_END_KEY]
                    ),
                ]
            )
        else:
            raise ValueError(f"Unsupported foreground crop mode: {crop_mode}")
    deleted_keys = []
    if needs_foreground_mask and foreground_source not in source_modalities:
        deleted_keys.append(foreground_source)
    if needs_foreground_mask and "foreground_mask" not in requested_keys:
        deleted_keys.append("foreground_mask")
    if deleted_keys:
        transforms.append(mT.DeleteItemsd(keys=deleted_keys))
    return transforms


def _cropped_sampling_geometry(
    image_path,
    source_key,
    preprocessing,
    modality_cfg,
):
    """derive geometry by running the canonical pre-cache pipeline."""
    transforms = _pre_cache_transforms(
        source_modalities=[source_key],
        preprocessing=preprocessing,
        modality_configs={source_key: modality_cfg},
    )
    image = mT.Compose(transforms)({source_key: image_path})[source_key]
    assert image.ndim == 4, f"Expected channel-first 3D image, got {image.shape}"
    return {
        "spatial_size": [int(value) for value in image.shape[1:]],
        "affine": np.asarray(image.affine, dtype=np.float64).tolist(),
    }


def _canonical_foreground(image_path, source_key, modality_cfg):
    """load one foreground source on its canonical RAS voxel grid."""
    transforms = [
        mT.LoadImaged([source_key]),
        mT.EnsureChannelFirstd([source_key]),
        mT.EnsureTyped([source_key], track_meta=True),
        mT.Orientationd([source_key], axcodes="RAS"),
        *_foreground_mask_transforms(source_key, modality_cfg),
    ]
    return mT.Compose(transforms)({source_key: image_path})["foreground_mask"]


def _add_variant_intersection_crop_coordinates(
    rows_by_sample,
    source_key,
    crop_margin,
    modality_cfg,
):
    """attach one common physical foreground intersection to every variant."""
    cropper = mT.CropForeground(margin=crop_margin, allow_smaller=True)
    for sample_rows in rows_by_sample:
        assert len(sample_rows) >= 2, (
            "variant_intersection foreground cropping requires multiple variants"
        )
        masks = [
            _canonical_foreground(row[source_key], source_key, modality_cfg)
            for row in sample_rows
        ]
        assert all(mask.any() for mask in masks), (
            "variant_intersection foreground cropping requires nonempty masks"
        )
        reference_affine = np.asarray(masks[0].affine, dtype=np.float64)
        offsets = []
        starts = []
        ends = []
        for mask in masks:
            reference_from_variant = np.linalg.inv(reference_affine) @ np.asarray(
                mask.affine,
                dtype=np.float64,
            )
            assert np.allclose(reference_from_variant[:3, :3], np.eye(3)), (
                "variant_intersection foreground cropping requires equal voxel axes "
                "and spacing"
            )
            offset = reference_from_variant[:3, 3]
            rounded_offset = np.rint(offset).astype(int)
            assert np.allclose(offset, rounded_offset), (
                "variant_intersection foreground cropping requires integer-aligned "
                "voxel grids"
            )
            start, end = cropper.compute_bounding_box(mask)
            offsets.append(rounded_offset)
            starts.append(np.asarray(start, dtype=int) + rounded_offset)
            ends.append(np.asarray(end, dtype=int) + rounded_offset)

        shared_start = np.max(np.stack(starts), axis=0)
        shared_end = np.min(np.stack(ends), axis=0)
        assert np.all(shared_start < shared_end), (
            "variant foreground boxes do not have a common physical intersection"
        )
        for row, offset in zip(sample_rows, offsets, strict=True):
            row[_VARIANT_CROP_START_KEY] = (shared_start - offset).tolist()
            row[_VARIANT_CROP_END_KEY] = (shared_end - offset).tolist()


def _get_modality_sampling_dataset(
    data_cfg,
    metadata,
    split,
    requested_keys,
    seed,
    resample_each_access,
):
    modality_sampling = _normalize_modality_sampling(data_cfg.modality_sampling)
    single_variant_subsets = modality_sampling["single_variant"]
    cross_variant_subsets = modality_sampling["cross_variant"]
    image_keys = ["c1", "c2"]
    preprocessing = data_cfg.preprocessing
    assert set(requested_keys).issubset({"foreground_mask"}), (
        f"Unsupported auxiliary output keys: {requested_keys}"
    )
    modality_configs = {modality.name: modality for modality in data_cfg.modalities}
    source_modalities = _sampling_source_modalities(modality_sampling)
    for modality in source_modalities:
        assert modality_configs[modality].mask_format == "none", (
            f"Sampled modality '{modality}' must be an intensity image"
        )
    needs_foreground_mask = _needs_foreground_mask(preprocessing, requested_keys)
    foreground_source = preprocessing.foreground_mask.source_key
    rows_by_sample = _modality_dataset_rows(
        data_cfg,
        metadata,
        split,
        modality_sampling,
    )
    if (
        preprocessing.crop_foreground.enabled
        and preprocessing.crop_foreground.mode == "variant_intersection"
    ):
        _add_variant_intersection_crop_coordinates(
            rows_by_sample,
            source_key=foreground_source,
            crop_margin=preprocessing.crop_foreground.margin,
            modality_cfg=modality_configs[foreground_source],
        )
    variant_rows = []
    sample_variants = []
    for sample_rows in rows_by_sample:
        variants = []
        for row in sample_rows:
            available_modalities = list(
                dict.fromkeys(
                    modality
                    for modality in source_modalities
                    if modality in row
                )
            )
            variant_index = len(variant_rows)
            variant_row = {
                modality: row[modality] for modality in available_modalities
            }
            if needs_foreground_mask:
                variant_row[foreground_source] = row[foreground_source]
            if (
                preprocessing.crop_foreground.enabled
                and preprocessing.crop_foreground.mode == "variant_intersection"
            ):
                variant_row[_VARIANT_CROP_START_KEY] = row[
                    _VARIANT_CROP_START_KEY
                ]
                variant_row[_VARIANT_CROP_END_KEY] = row[_VARIANT_CROP_END_KEY]
            variant_row.update(
                {
                    key: row[key]
                    for key in ("id", "orig_id", "category", "variant")
                }
            )
            variant_rows.append(variant_row)
            variants.append(
                {
                    "index": variant_index,
                    "variant": row["variant"],
                    "modalities": available_modalities,
                }
            )
        sample_variants.append(variants)

    transforms = _pre_cache_transforms(
        source_modalities=source_modalities,
        preprocessing=preprocessing,
        modality_configs=modality_configs,
        requested_keys=requested_keys,
    )

    transform_fingerprint = _fingerprint(
        {
            "backend": OmegaConf.to_container(data_cfg.backend, resolve=True),
            "preprocessing": OmegaConf.to_container(
                data_cfg.preprocessing,
                resolve=True,
            ),
        }
    )[:12]
    dataset = MemmappedPersistentDataset(
        data=variant_rows,
        transform=mT.Compose(transforms),
        cache_dir=(
            Path(data_cfg.cache.dir)
            / f"{transform_fingerprint}_variants_keep-{'__'.join(requested_keys)}"
        ),
        track_meta=True,
        weights_only=False,
    )
    return (
        VariantDataset(
            base_dataset=dataset,
            sample_variants=sample_variants,
            modality_subsets=single_variant_subsets,
            extra_tensor_keys=requested_keys,
            resample_each_access=resample_each_access,
            seed=seed,
            cross_variant_probability=(
                modality_sampling["cross_variant_probability"]
            ),
            cross_variant_subsets=cross_variant_subsets,
        ),
        image_keys,
    )


def get_persistent_dataset(
    data_cfg,
    seed,
    split: Split,
    *,
    resample_each_access,
    extra_keys=(),
):
    """return the canonical persistent MONAI dataset for one configured split."""
    metadata = ensure_metadata(data_cfg, seed)
    requested_keys = list(extra_keys)
    dataset, image_keys = _get_modality_sampling_dataset(
        data_cfg,
        metadata,
        split,
        requested_keys,
        seed,
        resample_each_access,
    )
    return dataset, image_keys


def _plain_value(value):
    return value.item() if hasattr(value, "item") else value


def _fingerprint(payload):
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def _materialization_fingerprint(
    data_cfg,
    seed,
    split,
    resample_each_access,
):
    metadata = ensure_metadata(data_cfg, seed)
    payload = {
        "name": data_cfg.name,
        "root_dir": str(data_cfg.root_dir),
        "modalities": OmegaConf.to_container(data_cfg.modalities, resolve=True),
        "sample_variants": OmegaConf.to_container(
            data_cfg.sample_variants,
            resolve=True,
        ),
        "modality_sampling": OmegaConf.to_container(
            data_cfg.modality_sampling,
            resolve=True,
        ),
        "categories": OmegaConf.to_container(data_cfg.categories, resolve=True),
        "splits": OmegaConf.to_container(data_cfg.splits, resolve=True),
        "limit_samples": OmegaConf.to_container(
            data_cfg.limit_samples,
            resolve=True,
        ),
        "backend": OmegaConf.to_container(data_cfg.backend, resolve=True),
        "preprocessing": OmegaConf.to_container(
            data_cfg.preprocessing,
            resolve=True,
        ),
        "extra_keys": list(data_cfg.materialization.extra_keys),
        "seed": int(seed),
        "split": split,
        "resample_each_access": resample_each_access,
        "metadata": metadata,
    }
    return _fingerprint(payload)


def _materialized_files_exist(samples):
    return all(
        Path(path).exists()
        for sample in samples
        for path in sample["modality_paths"].values()
    )


def materialize_nifti_dataset(
    data_cfg,
    seed,
    split: Split,
    *,
    resample_each_access,
):
    """dump the canonical split to NIfTI and return its modality paths."""
    output_dir = Path(data_cfg.materialization.output_dir) / split
    manifest_path = output_dir / "manifest.json"
    fingerprint = _materialization_fingerprint(
        data_cfg,
        seed,
        split,
        resample_each_access,
    )
    if manifest_path.exists() and not data_cfg.materialization.force_overwrite:
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["fingerprint"] == fingerprint
            and _materialized_files_exist(manifest["samples"])
        ):
            return manifest["samples"]

    if output_dir.exists():
        shutil.rmtree(output_dir)

    dataset, image_keys = get_persistent_dataset(
        data_cfg,
        seed=seed,
        split=split,
        resample_each_access=resample_each_access,
        extra_keys=data_cfg.materialization.extra_keys,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys([*image_keys, *data_cfg.materialization.extra_keys]))
    rows = []
    for index in range(len(dataset)):
        sample = dataset[index]
        sample_id = str(_plain_value(sample["id"]))
        modality_paths = {}
        for key in keys:
            value = sample[key]
            assert value.ndim == 4 and value.shape[0] == 1, (
                f"NIfTI materialization expects (1,x,y,z), got {value.shape}"
            )
            array = value[0].detach().cpu().numpy()
            if array.dtype == np.bool_:
                array = array.astype(np.uint8)
            else:
                array = array.astype(np.float32)
            path = output_dir / f"{sample_id}_{key}.nii.gz"
            affine = value.affine.detach().cpu().numpy()
            nib.save(nib.Nifti1Image(array, affine), path)
            modality_paths[key] = str(path)
        rows.append(
            {
                "id": _plain_value(sample["id"]),
                "orig_id": _plain_value(sample["orig_id"]),
                "category": _plain_value(sample["category"]),
                "modality_paths": modality_paths,
            }
        )
    manifest_path.write_text(
        json.dumps({"fingerprint": fingerprint, "samples": rows}, indent=2)
    )
    return rows
