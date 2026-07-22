import hashlib
import json
import random
import re
import shutil
from pathlib import Path
from typing import Literal

import monai.transforms as mT
import nibabel as nib
import numpy as np
from filelock import FileLock
from monai.transforms import MapTransform
from omegaconf import OmegaConf

from monai_npy.dataset import MemmappedPersistentDataset


Split = Literal["train", "val", "test"]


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


def _update_size_stats(size_stats, spatial_size):
    if size_stats["min_size"] is None:
        size_stats["min_size"] = spatial_size.copy()
        size_stats["max_size"] = spatial_size.copy()
        return
    size_stats["min_size"] = [
        min(a, b) for a, b in zip(size_stats["min_size"], spatial_size)
    ]
    size_stats["max_size"] = [
        max(a, b) for a, b in zip(size_stats["max_size"], spatial_size)
    ]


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
        sample_key = f"{orig_index}_{category_name}"
        relpath = str(sample_file.relative_to(root))
        if sample_key not in samples_by_key:
            samples_by_key[sample_key] = {
                "id": len(samples_by_key),
                "orig_id": orig_index,
                "category": category_name,
                "modality_relfiles": {modality_name: relpath},
            }
        else:
            samples_by_key[sample_key]["modality_relfiles"][modality_name] = relpath

    all_samples = list(samples_by_key.values())
    dataset_size_stats = {"min_size": None, "max_size": None}
    category_size_stats = {
        category.name: {"min_size": None, "max_size": None}
        for category in data_cfg.categories
    }
    for sample in all_samples:
        relfile = next(iter(sample["modality_relfiles"].values()))
        spatial_size = list(nib.load(root / relfile).shape)
        assert len(spatial_size) == 3, (
            f"Expected 3D image shape, got {spatial_size} for {relfile}"
        )
        sample["spatial_size"] = spatial_size
        _update_size_stats(dataset_size_stats, spatial_size)
        _update_size_stats(category_size_stats[sample["category"]], spatial_size)

    samples_by_category = {}
    for sample in all_samples:
        samples_by_category.setdefault(sample["category"], []).append(sample)
    split_sum = data_cfg.splits.train + data_cfg.splits.val + data_cfg.splits.test
    assert abs(split_sum - 1.0) < 1e-8, "Split ratios must sum to 1"
    splits_per_category = {}
    for category, samples in samples_by_category.items():
        rng = random.Random(seed)
        rng.shuffle(samples)
        n_train = int(len(samples) * data_cfg.splits.train)
        n_val = int(len(samples) * data_cfg.splits.val)
        splits_per_category[category] = {
            "train": samples[:n_train],
            "val": samples[n_train : n_train + n_val],
            "test": samples[n_train + n_val :],
        }

    metadata = {
        "total_n_samples": len(all_samples),
        "size_stats": dataset_size_stats,
        "categories": {},
    }
    for category, splits in splits_per_category.items():
        metadata["categories"][category] = {
            "category_n_samples": len(samples_by_category[category]),
            "size_stats": category_size_stats[category],
            "splits": {
                split: {"n_samples": len(samples), "samples": samples}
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


def _nonzero_labelmap_mask(value):
    return value != 0


def _nonzero_intensity_mask(value):
    return value > 0


def _mask_format_transforms(data_cfg, keys):
    mask_formats = {m.name: m.mask_format for m in data_cfg.modalities}
    transforms = []
    for key in keys:
        mask_format = mask_formats[key]
        if mask_format == "none":
            continue
        if mask_format == "nonzero_labelmap":
            transforms.append(mT.Lambdad(keys=[key], func=_nonzero_labelmap_mask))
        elif mask_format == "nonzero_intensity":
            transforms.append(mT.Lambdad(keys=[key], func=_nonzero_intensity_mask))
        else:
            raise ValueError(f"Unsupported mask format: {mask_format}")
    return transforms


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

    def __init__(self, keys, source_key):
        super().__init__(keys)
        self.source_key = source_key

    def __call__(self, data):
        result = dict(data)
        mask = result[self.source_key].bool()
        for key in self.keys:
            result[key] = result[key] * mask
        return result


def get_persistent_dataset(data_cfg, seed, split: Split, extra_keys=()):
    """return the canonical persistent MONAI dataset for one configured split."""
    metadata = ensure_metadata(data_cfg, seed)
    image_keys = [m.name for m in data_cfg.modalities if m.enabled]
    preprocessing = data_cfg.preprocessing
    requested_keys = list(extra_keys)
    auxiliary_keys = [key for key in requested_keys if key != "foreground_mask"]
    needs_foreground_mask = (
        preprocessing.foreground_mask.apply_to_images
        or preprocessing.crop_foreground.enabled
        or "foreground_mask" in requested_keys
    )
    if needs_foreground_mask:
        auxiliary_keys.append(preprocessing.foreground_mask.source_key)
    loaded_keys = list(dict.fromkeys([*image_keys, *auxiliary_keys]))
    rows = _dataset_rows(data_cfg, metadata, split, loaded_keys)

    transforms = [
        mT.LoadImaged(loaded_keys),
        mT.EnsureChannelFirstd(loaded_keys),
        mT.EnsureTyped(loaded_keys, track_meta=True),
        mT.Orientationd(loaded_keys, axcodes="RAS"),
        *_mask_format_transforms(data_cfg, loaded_keys),
    ]
    if needs_foreground_mask:
        transforms.append(
            CreateForegroundMaskd(
                source_key=preprocessing.foreground_mask.source_key,
            )
        )
    if preprocessing.foreground_mask.apply_to_images:
        transforms.append(
            ApplyForegroundMaskd(
                keys=image_keys,
                source_key="foreground_mask",
            )
        )
    transforms.append(mT.ScaleIntensityd(image_keys))
    if preprocessing.crop_foreground.enabled:
        crop_keys = list(dict.fromkeys([*loaded_keys, "foreground_mask"]))
        transforms.append(
            mT.CropForegroundd(
                keys=crop_keys,
                source_key="foreground_mask",
                margin=preprocessing.crop_foreground.margin,
            )
        )
    kept_keys = set([*image_keys, *requested_keys])
    available_keys = list(loaded_keys)
    if needs_foreground_mask:
        available_keys.append("foreground_mask")
    available_keys = list(dict.fromkeys(available_keys))
    deleted_keys = [key for key in available_keys if key not in kept_keys]
    if deleted_keys:
        transforms.append(mT.DeleteItemsd(keys=deleted_keys))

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
        data=rows,
        transform=mT.Compose(transforms),
        cache_dir=(
            Path(data_cfg.cache.dir)
            / f"{transform_fingerprint}_load-{'__'.join(loaded_keys)}_keep-{'__'.join(sorted(kept_keys))}"
        ),
        track_meta=True,
        weights_only=False,
    )
    return dataset, image_keys


def _plain_value(value):
    return value.item() if hasattr(value, "item") else value


def _fingerprint(payload):
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def _materialization_fingerprint(data_cfg, seed, split):
    metadata = ensure_metadata(data_cfg, seed)
    payload = {
        "name": data_cfg.name,
        "root_dir": str(data_cfg.root_dir),
        "modalities": OmegaConf.to_container(data_cfg.modalities, resolve=True),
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
        "metadata": metadata,
    }
    return _fingerprint(payload)


def _materialized_files_exist(samples):
    return all(
        Path(path).exists()
        for sample in samples
        for path in sample["modality_paths"].values()
    )


def materialize_nifti_dataset(data_cfg, seed, split: Split):
    """dump the canonical split to NIfTI and return its modality paths."""
    output_dir = Path(data_cfg.materialization.output_dir) / split
    manifest_path = output_dir / "manifest.json"
    fingerprint = _materialization_fingerprint(data_cfg, seed, split)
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
