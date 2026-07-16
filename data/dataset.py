import logging
import re
import random
import json
from typing import Literal
from pathlib import Path

import nibabel as nib
import monai.transforms as mT
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import Subset

from monai_npy.dataset import MemmappedPersistentDataset
from data.wrappers import RepeatedDataset
from data.batch_transform import BatchTransformCompose, BatchTransformDataset
from data.transforms import (
    AddAllNegativeIndicesB,
    AdjacentPatchesB,
    AddDerangedNegativeIndicesB,
    FillPatchGroupsB,
    AddGroupIndexB,
    AddRandomNegativeIndicesB,
    RandDeformationAugmentedPositivePaird,
    RandomNonOverlappingPatchesB,
    SpacingB,
    FixedDiscreteSpacingGroupedB,
    RandomSpacingB,
    RandomSpacingGroupedB,
    RandomContinuousSpacingB,
    RandomContinuousSpacingGroupedB,
)

logger = logging.getLogger(__name__)


def _get_patch_transform(cfg, image_keys, count):
    patch_kwargs = {
        "keys": image_keys,
        "patch_size": OmegaConf.to_container(
            cfg.data.processing.patch_size, resolve=True
        ),
        "count": count,
        "lazy": True,
    }
    if cfg.data.processing.patching.strategy == "random_non_overlapping":
        return RandomNonOverlappingPatchesB(**patch_kwargs)
    if cfg.data.processing.patching.strategy == "adjacent":
        return AdjacentPatchesB(**patch_kwargs)
    raise ValueError(
        f"Unsupported patching strategy: {cfg.data.processing.patching.strategy}"
    )


def _get_negative_indices_transform(cfg):
    neg_construction_cfg = cfg.data.processing.neg_construction
    if neg_construction_cfg.mode == "random":
        return AddRandomNegativeIndicesB(
            key="neg_indices",
            n_negatives_per_positive=(
                neg_construction_cfg.random.n_negatives_per_positive
            ),
            group_key="group_idx",
        )
    if neg_construction_cfg.mode == "derange":
        return AddDerangedNegativeIndicesB(
            key="neg_indices",
            group_key="group_idx",
        )
    if neg_construction_cfg.mode == "all":
        return AddAllNegativeIndicesB(
            key="neg_indices",
            group_key="group_idx",
        )
    raise ValueError(
        f"Unsupported negative construction mode: {neg_construction_cfg.mode}"
    )


def _get_deformation_augmentation_transform(cfg, image_keys):
    aug_cfg = cfg.data.processing.deformation_augmentation_joint
    affine_cfg = aug_cfg.affine
    return RandDeformationAugmentedPositivePaird(
        keys=image_keys,
        alpha=aug_cfg.deform_schedule.alpha,
        sigma_min=aug_cfg.deform_schedule.sigma_min,
        sigma_max=aug_cfg.deform_schedule.sigma_max,
        schedule=aug_cfg.deform_schedule.shape,
        affine_enabled=affine_cfg.enabled,
        rotation_enabled=affine_cfg.rotation.enabled,
        rotation_sigma_multiplier=affine_cfg.rotation.sigma_multiplier,
        scaling_enabled=affine_cfg.scaling.enabled,
        scaling_sigma_multiplier=affine_cfg.scaling.sigma_multiplier,
        shear_enabled=affine_cfg.shear.enabled,
        shear_sigma_multiplier=affine_cfg.shear.sigma_multiplier,
        translation_enabled=affine_cfg.translation.enabled,
        translation_sigma_multiplier=affine_cfg.translation.sigma_multiplier,
        non_linear_enabled=aug_cfg.non_linear.enabled,
        non_linear_sigma_multiplier=aug_cfg.non_linear.sigma_multiplier,
        control_grid_shape=OmegaConf.to_container(
            aug_cfg.non_linear.n_control_points,
            resolve=True,
        ),
        overlap_threshold=aug_cfg.overlap_check.threshold,
        overlap_grid_stride=aug_cfg.overlap_check.grid_stride,
        max_resample_attempts=aug_cfg.overlap_check.max_attempts,
        mode=aug_cfg.mode,
        padding_mode=aug_cfg.padding_mode,
        lazy=True,
    )


def _get_regex_text(sample_file, root, regex_target):
    if regex_target == "name":
        return sample_file.name
    if regex_target == "relative_path":
        return sample_file.relative_to(root).as_posix()
    raise ValueError(f"Unsupported sample_regex_target: {regex_target}")


def _get_modality_code(captures):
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


def _get_orig_index(captures):
    if "orig_index" in captures and captures["orig_index"] is not None:
        return captures["orig_index"]

    orig_indices = [
        value
        for name, value in captures.items()
        if name.startswith("orig_index_") and value is not None
    ]
    assert len(orig_indices) == 1, f"Expected exactly one orig index: {captures}"
    return orig_indices[0]


def _nonzero_labelmap_mask(x):
    return x != 0


def _nonzero_intensity_mask(x):
    return x > 0


def _get_mask_format_transforms(cfg, keys):
    mask_formats = {
        modality_cfg.name: modality_cfg.mask_format for modality_cfg in cfg.data.modalities
    }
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


def _get_train_spacing_transform(cfg, image_keys):
    spacing_cfg = cfg.data.processing.spacing.train
    padding_mode = cfg.data.processing.padding.resampling_mode
    if spacing_cfg.mode == "const":
        return SpacingB(
            keys=image_keys,
            pixdim=OmegaConf.to_container(spacing_cfg.const.pixdim, resolve=True),
            spacing_key="spacing",
            padding_mode=padding_mode,
            lazy=True,
        )

    if spacing_cfg.mode == "disc":
        kwargs = {
            "keys": image_keys,
            "pixdim_choices": OmegaConf.to_container(
                spacing_cfg.disc.pixdims, resolve=True
            ),
            "spacing_key": "spacing",
            "padding_mode": padding_mode,
            "lazy": True,
        }
        if spacing_cfg.disc.group_equal:
            return RandomSpacingGroupedB(group_key="group_idx", **kwargs)
        return RandomSpacingB(**kwargs)

    if spacing_cfg.mode == "cont":
        kwargs = {
            "keys": image_keys,
            "pixdim_min": OmegaConf.to_container(
                spacing_cfg.cont.pixdim_min, resolve=True
            ),
            "pixdim_max": OmegaConf.to_container(
                spacing_cfg.cont.pixdim_max, resolve=True
            ),
            "isotropic": spacing_cfg.cont.isotropic,
            "distribution": spacing_cfg.cont.distribution,
            "spacing_key": "spacing",
            "padding_mode": padding_mode,
            "lazy": True,
        }
        if spacing_cfg.cont.group_equal:
            return RandomContinuousSpacingGroupedB(group_key="group_idx", **kwargs)
        return RandomContinuousSpacingB(**kwargs)

    raise ValueError(f"Unsupported train spacing mode: {spacing_cfg.mode}")


def _train_non_spatial_aug_transforms(cfg, image_keys):
    """
    build image-only training augs with shared or per-image random draws.
    """
    sampling_mode = cfg.data.processing.train_aug.non_spatial_sampling
    if sampling_mode == "shared":
        aug_key_groups = [image_keys]
    elif sampling_mode == "independent":
        aug_key_groups = [[key] for key in image_keys]
    else:
        raise ValueError(f"Unsupported non-spatial aug sampling mode: {sampling_mode}")

    transforms = []
    for keys in aug_key_groups:
        transforms.extend(
            [
                mT.RandGaussianNoised(
                    keys=keys,
                    prob=cfg.data.processing.train_aug.gaussian_noise.prob,
                    mean=cfg.data.processing.train_aug.gaussian_noise.mean,
                    std=cfg.data.processing.train_aug.gaussian_noise.std,
                    sample_std=(
                        cfg.data.processing.train_aug.gaussian_noise.sample_std
                    ),
                ),
                mT.RandAdjustContrastd(
                    keys=keys,
                    prob=cfg.data.processing.train_aug.adjust_contrast.prob,
                    gamma=OmegaConf.to_container(
                        cfg.data.processing.train_aug.adjust_contrast.gamma,
                        resolve=True,
                    ),
                    invert_image=(
                        cfg.data.processing.train_aug.adjust_contrast.invert_image
                    ),
                    retain_stats=(
                        cfg.data.processing.train_aug.adjust_contrast.retain_stats
                    ),
                ),
                mT.RandGaussianSmoothd(
                    keys=keys,
                    prob=cfg.data.processing.train_aug.gaussian_smooth.prob,
                    sigma_x=OmegaConf.to_container(
                        cfg.data.processing.train_aug.gaussian_smooth.sigma_x,
                        resolve=True,
                    ),
                    sigma_y=OmegaConf.to_container(
                        cfg.data.processing.train_aug.gaussian_smooth.sigma_y,
                        resolve=True,
                    ),
                    sigma_z=OmegaConf.to_container(
                        cfg.data.processing.train_aug.gaussian_smooth.sigma_z,
                        resolve=True,
                    ),
                    approx=cfg.data.processing.train_aug.gaussian_smooth.approx,
                ),
                mT.RandBiasFieldd(
                    keys=keys,
                    prob=cfg.data.processing.train_aug.bias_field.prob,
                    degree=cfg.data.processing.train_aug.bias_field.degree,
                    coeff_range=OmegaConf.to_container(
                        cfg.data.processing.train_aug.bias_field.coeff_range,
                        resolve=True,
                    ),
                ),
            ]
        )
    return transforms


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


def create_metadata(cfg, metadata_path=None):
    """
    split samples by category,
    create ds splits per category,
    write ds metadata file
    """
    root = Path(cfg.data.root_dir)

    sample_regex = re.compile(cfg.data.sample_regex_pattern)
    all_sample_files = sorted(
        sample_file
        for sample_glob_pattern in cfg.data.sample_glob_patterns
        for sample_file in root.glob(sample_glob_pattern)
    )

    modality_name_by_code = {
        modality_cfg.code: modality_cfg.name for modality_cfg in cfg.data.modalities
    }
    category_name_by_code = {
        category_cfg.code: category_cfg.name for category_cfg in cfg.data.categories
    }

    # build sample list
    samples_by_key = {}
    for sample_file in all_sample_files:
        regex_text = _get_regex_text(sample_file, root, cfg.data.sample_regex_target)
        match = sample_regex.fullmatch(regex_text)
        assert (
            match is not None
        ), f"Sample path does not match sample regex: {regex_text}"
        captures = match.groupdict()

        # modality
        modality_code = _get_modality_code(captures)
        assert (
            modality_code in modality_name_by_code
        ), f"Unknown modality code '{modality_code}' in {sample_file.name}"
        modality_name = modality_name_by_code[modality_code]

        # category (optional)
        if "category_code" in captures and captures["category_code"] is not None:
            category_code = captures["category_code"]
            assert (
                category_code in category_name_by_code
            ), f"Unknown category code '{category_code}' in {sample_file.name}"
            category_name = category_name_by_code[category_code]
        else:
            assert (
                len(cfg.data.categories) == 1
            ), "Regex has no category_code but config defines multiple categories"
            category_name = cfg.data.categories[0].name

        # original index
        orig_index = _get_orig_index(captures)

        # build key because original index might be per category
        sample_key = f"{orig_index}_{category_name}"

        # relative path of modality file
        relpath = str(sample_file.relative_to(root))

        # create sample or add modalitiy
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

    # parse spatial size once per sample and aggregate min/max globally + per category
    dataset_size_stats = {"min_size": None, "max_size": None}
    category_size_stats = {
        category_cfg.name: {"min_size": None, "max_size": None}
        for category_cfg in cfg.data.categories
    }
    for sample in all_samples:
        relfile = next(iter(sample["modality_relfiles"].values()))
        spatial_size = list(nib.load(root / relfile).shape)
        assert (
            len(spatial_size) == 3
        ), f"Expected 3D image shape, got {spatial_size} for {relfile}"

        sample["spatial_size"] = spatial_size
        _update_size_stats(dataset_size_stats, spatial_size)
        _update_size_stats(category_size_stats[sample["category"]], spatial_size)

    # separate by category
    samples_by_category = {}
    for sample in all_samples:
        category = sample["category"]
        if category not in samples_by_category:
            samples_by_category[category] = []
        samples_by_category[category].append(sample)

    # splits per category
    assert (
        abs((cfg.data.splits.train + cfg.data.splits.val + cfg.data.splits.test) - 1.0)
        < 1e-8
    ), "Split ratios must sum to 1"
    splits_per_category = {}
    for c, samples in samples_by_category.items():
        rg = random.Random(cfg.seed)
        rg.shuffle(samples)
        n_samples = len(samples)
        n_train = int(n_samples * cfg.data.splits.train)
        n_val = int(n_samples * cfg.data.splits.val)

        splits_per_category[c] = {
            "train": samples[:n_train],
            "val": samples[n_train : n_train + n_val],
            "test": samples[n_train + n_val :],
        }

    # write metadata
    metadata = {
        "total_n_samples": len(all_samples),
        "size_stats": dataset_size_stats,
        "categories": {},
    }
    for c, splits in splits_per_category.items():
        metadata["categories"][c] = {
            "category_n_samples": len(samples_by_category[c]),
            "size_stats": category_size_stats[c],
            "splits": {
                split_name: {"n_samples": len(split_samples), "samples": split_samples}
                for split_name, split_samples in splits.items()
            },
        }
    metadata_file = (
        Path(cfg.data.metadata.file) if metadata_path is None else metadata_path
    )
    with metadata_file.open("w") as f:
        json.dump(metadata, f, indent=4)


def _monai_ds_data(
    cfg,
    metadata,
    split: Literal["train", "val", "test"],
    modalities,
    filter_partial_modalities=True,
):
    """
    create monai flat list of dict pattern for the requested modalities.
    higher-level dataset builders decide which modalities should be loaded.
    """
    ds_root = Path(cfg.data.root_dir)

    enabled_categories = [c.name for c in cfg.data.categories if c.enabled]
    modalities = list(modalities)
    samples = []

    for c in enabled_categories:
        category_metadata = metadata["categories"][c]

        for s in category_metadata["splits"][split]["samples"]:
            # skip this if missing modalities
            if filter_partial_modalities and not all(
                modality in s["modality_relfiles"] for modality in modalities
            ):
                continue

            # paths
            sample = {
                mod: ds_root / path
                for mod, path in s["modality_relfiles"].items()
                if mod in modalities
            }

            # other metadata
            sample["id"] = s["id"]
            sample["orig_id"] = s["orig_id"]
            sample["category"] = s["category"]

            samples.append(sample)

    return samples


def _get_cache_dir(cfg):
    """
    keep cropped and uncropped persistent caches physically separate.
    """
    cache_subdir = (
        "cropped_foreground"
        if cfg.data.processing.precache.crop_foreground.enabled
        else "uncropped"
    )
    return Path(cfg.data.cache.dir) / cache_subdir


def _get_base_ds(cfg, metadata, split: Literal["train", "val", "test"]):
    """
    dataset cached with deterministic transforms
    """
    crop_source_key = (
        cfg.data.processing.precache.crop_foreground.source_key
        if cfg.data.processing.precache.crop_foreground.enabled
        else None
    )
    image_keys = [m.name for m in cfg.data.modalities if m.enabled]
    cache_keys = image_keys.copy()
    if crop_source_key is not None and crop_source_key not in cache_keys:
        cache_keys.append(crop_source_key)
    ds_data = _monai_ds_data(
        cfg,
        metadata,
        split,
        modalities=cache_keys,
    )

    # limit samples if specified
    if cfg.data.limit_samples[split] and cfg.data.limit_samples[split] > 0:
        ds_data = ds_data[: cfg.data.limit_samples[split]]

    # deterministic transforms
    transforms = [
        mT.LoadImaged(cache_keys),
        mT.EnsureChannelFirstd(cache_keys),
        mT.EnsureTyped(cache_keys, track_meta=True),
        mT.Orientationd(cache_keys, axcodes="RAS"),
        *_get_mask_format_transforms(cfg, cache_keys),
        mT.ScaleIntensityd(image_keys),
    ]
    if crop_source_key is not None:
        transforms.append(
            mT.CropForegroundd(
                keys=cache_keys,
                source_key=crop_source_key,
                margin=cfg.data.processing.precache.crop_foreground.margin,
            )
        )
        if crop_source_key not in image_keys:
            transforms.append(mT.DeleteItemsd(keys=[crop_source_key]))

    cache_dir = _get_cache_dir(cfg)
    ds = MemmappedPersistentDataset(
        data=ds_data,
        transform=mT.Compose(transforms),
        cache_dir=cache_dir,
        track_meta=True,
        weights_only=False,
    )

    return ds, image_keys


def get_train_ds(
    cfg, metadata_path, split: Literal["train", "val", "test"], group_size
):
    """
    dataset for training a discriminator
    """

    with Path(metadata_path).open("r") as f:
        metadata = json.load(f)

    base_ds, image_keys = _get_base_ds(cfg, metadata, split=split)
    patch_count = cfg.data.processing.patching.count
    assert (
        cfg.train.micro_batch_size % group_size == 0
    ), f"train batch_size must be divisible by group_size ({group_size})"
    assert (
        group_size % patch_count == 0
    ), f"group_size must be divisible by patching.count ({patch_count})"
    assert group_size >= 2 * patch_count, (
        f"group_size must be at least twice patching.count ({patch_count}) "
        "so every patch group contains at least two source volumes"
    )
    volume_group_size = group_size // patch_count

    # grouping and negative pair construction
    add_group_idx = AddGroupIndexB(
        key="group_idx",
        group_size=volume_group_size,
    )
    add_neg_indices = _get_negative_indices_transform(cfg)

    spacing = _get_train_spacing_transform(cfg, image_keys)
    patching = _get_patch_transform(cfg, image_keys, count=patch_count)
    if cfg.data.processing.patching.fill_mode == "duplicate":
        fill_patches = FillPatchGroupsB(
            group_key="group_idx",
            target_group_size=group_size,
        )
    elif cfg.data.processing.patching.fill_mode == "leave_empty":
        fill_patches = None
    else:
        raise ValueError(
            f"Unsupported patch fill_mode: {cfg.data.processing.patching.fill_mode}"
        )

    batch = [
        add_group_idx,
        spacing,
        patching,
    ]
    if fill_patches is not None:
        batch.append(fill_patches)
    batch.append(add_neg_indices)

    post = [
        mT.ResizeWithPadOrCropd(
            keys=image_keys,
            spatial_size=OmegaConf.to_container(
                cfg.data.processing.patch_size, resolve=True
            ),
            mode=cfg.data.processing.padding.patch_mode,
            constant_values=cfg.data.processing.padding.patch_value,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=cfg.data.processing.train_aug.flip.prob,
            spatial_axis=0,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=cfg.data.processing.train_aug.flip.prob,
            spatial_axis=1,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=cfg.data.processing.train_aug.flip.prob,
            spatial_axis=2,
            lazy=True,
        ),
        mT.RandRotate90d(
            keys=image_keys,
            prob=cfg.data.processing.train_aug.rotate90.prob,
            max_k=cfg.data.processing.train_aug.rotate90.max_k,
            lazy=True,
        ),
        mT.RandAffined(
            keys=image_keys,
            prob=cfg.data.processing.train_aug.affine.prob,
            rotate_range=OmegaConf.to_container(
                cfg.data.processing.train_aug.affine.rotate_range, resolve=True
            ),
            shear_range=OmegaConf.to_container(
                cfg.data.processing.train_aug.affine.shear_range, resolve=True
            ),
            translate_range=OmegaConf.to_container(
                cfg.data.processing.train_aug.affine.translate_range, resolve=True
            ),
            scale_range=OmegaConf.to_container(
                cfg.data.processing.train_aug.affine.scale_range, resolve=True
            ),
            mode=cfg.data.processing.train_aug.affine.mode,
            padding_mode=cfg.data.processing.train_aug.affine.padding_mode,
            lazy=True,
        ),
    ]
    deform_cfg = cfg.data.processing.deformation_augmentation_joint
    if deform_cfg.affine.enabled or deform_cfg.non_linear.enabled:
        post.append(_get_deformation_augmentation_transform(cfg, image_keys))
    post.extend(
        [
            mT.EnsureTyped(image_keys, track_meta=False),
            *_train_non_spatial_aug_transforms(cfg, image_keys),
        ]
    )

    train_ds = BatchTransformDataset(
        base_dataset=base_ds,
        pre_transform=None,
        batch_transform=BatchTransformCompose(batch),
        post_transform=mT.Compose(post, lazy=None),
        scipy_lazy=cfg.data.processing.backend.scipy_lazy,
        resolve_io=cfg.data.processing.backend.resolve_io,
    )
    return train_ds


def get_val_ds(cfg, metadata_path, split: Literal["train", "val", "test"]):
    """
    dataset for validation during training of a discriminator
    """
    with Path(metadata_path).open("r") as f:
        metadata = json.load(f)

    base_ds, image_keys = _get_base_ds(cfg, metadata, split=split)

    val_spacing_cfg = cfg.data.processing.spacing.val
    pixdim_choices = np.linspace(
        OmegaConf.to_container(val_spacing_cfg.pixdim_min, resolve=True),
        OmegaConf.to_container(val_spacing_cfg.pixdim_max, resolve=True),
        val_spacing_cfg.num_spacings,
    ).tolist()
    assert cfg.train.effective_val_batch_size % cfg.train.val_patches_per_volume == 0, (
        "effective_val_batch_size must be divisible by val_patches_per_volume"
    )
    volume_batch_size = (
        cfg.train.effective_val_batch_size // cfg.train.val_patches_per_volume
    )
    assert volume_batch_size % val_spacing_cfg.num_spacings == 0, (
        f"validation source-volume batch size must be divisible by the number "
        f"of pixdim choices "
        f"({val_spacing_cfg.num_spacings})"
    )
    volume_group_size = volume_batch_size // val_spacing_cfg.num_spacings

    add_group_idx = AddGroupIndexB(
        key="group_idx",
        group_size=volume_group_size,
    )
    spacing = FixedDiscreteSpacingGroupedB(
        keys=image_keys,
        group_key="group_idx",
        pixdim_choices=pixdim_choices,
        spacing_key="spacing",
        padding_mode=cfg.data.processing.padding.resampling_mode,
        lazy=True,
    )
    patching = AdjacentPatchesB(
        keys=image_keys,
        patch_size=OmegaConf.to_container(
            cfg.data.processing.patch_size,
            resolve=True,
        ),
        count=cfg.train.val_patches_per_volume,
        lazy=True,
    )
    add_neg_indices = AddDerangedNegativeIndicesB(
        key="neg_indices",
        group_key="group_idx",
    )

    batch = [
        add_group_idx,
        spacing,
        patching,
        add_neg_indices,
    ]

    post = [
        mT.ResizeWithPadOrCropd(
            keys=image_keys,
            spatial_size=OmegaConf.to_container(
                cfg.data.processing.patch_size, resolve=True
            ),
            mode=cfg.data.processing.padding.patch_mode,
            constant_values=cfg.data.processing.padding.patch_value,
            lazy=True,
        ),
        mT.EnsureTyped(image_keys, track_meta=False),
    ]

    val_ds = BatchTransformDataset(
        base_dataset=base_ds,
        pre_transform=None,
        batch_transform=BatchTransformCompose(batch),
        post_transform=mT.Compose(post, lazy=None),
        scipy_lazy=cfg.data.processing.backend.scipy_lazy,
        resolve_io=cfg.data.processing.backend.resolve_io,
    )
    return val_ds


def get_cbr_ds(
    cfg,
    metadata_path,
    split: Literal["train", "val", "test"],
    spacing,
):
    """
    dataset for testing mi estimation for content based retrieval
    """
    with Path(metadata_path).open("r") as f:
        metadata = json.load(f)

    base_ds, image_keys = _get_base_ds(cfg, metadata, split=split)

    patch_size = OmegaConf.to_container(
        cfg.data.processing.patch_size,
        resolve=True,
    )
    if cfg.eval.cbr.patch_location_mode == "random":
        patch_crop = mT.RandSpatialCropd(
            keys=image_keys,
            roi_size=patch_size,
            random_size=False,
            lazy=True,
        )
    elif cfg.eval.cbr.patch_location_mode == "center":
        patch_crop = mT.CenterSpatialCropd(
            keys=image_keys,
            roi_size=patch_size,
            lazy=True,
        )
    else:
        raise ValueError(
            f"Unsupported CBR patch location mode: {cfg.eval.cbr.patch_location_mode}"
        )

    pre = [
        mT.Spacingd(
            keys=image_keys,
            pixdim=spacing,
            mode=("trilinear",) * len(image_keys),
            lazy=True,
        ),
        patch_crop,
        mT.ResizeWithPadOrCropd(
            keys=image_keys,
            spatial_size=patch_size,
            lazy=True,
        ),
        mT.EnsureTyped(image_keys, track_meta=False),
    ]

    cbr_ds = BatchTransformDataset(
        base_dataset=base_ds,
        pre_transform=mT.Compose(pre, lazy=None),
        batch_transform=None,
        post_transform=None,
        scipy_lazy=cfg.data.processing.backend.scipy_lazy,
        resolve_io=cfg.data.processing.backend.resolve_io,
    )

    n_samples = cfg.eval.cbr.n_samples
    if n_samples is not None:
        n = min(int(n_samples), len(cbr_ds))
        cbr_ds = Subset(cbr_ds, indices=range(n))

    cbr_ds = RepeatedDataset(cbr_ds, repeats=cfg.eval.cbr.patches_per_sample)
    return cbr_ds


def get_km_ds(cfg, metadata_path, split: Literal["train", "val", "test"]):
    """
    native-resolution dataset for keypoint matching eval.
    deterministic preprocessing crops foreground but does not resample.
    """
    assert (
        cfg.data.processing.precache.crop_foreground.enabled
    ), "KM eval requires data.processing.precache.crop_foreground.enabled=true"
    with Path(metadata_path).open("r") as f:
        metadata = json.load(f)

    base_ds, image_keys = _get_base_ds(cfg, metadata, split=split)
    km_ds = BatchTransformDataset(
        base_dataset=base_ds,
        pre_transform=mT.EnsureTyped(image_keys, track_meta=False),
        batch_transform=None,
        post_transform=None,
        scipy_lazy=cfg.data.processing.backend.scipy_lazy,
        resolve_io=cfg.data.processing.backend.resolve_io,
    )

    n_samples = cfg.eval.km.n_samples
    if n_samples is not None:
        n = min(int(n_samples), len(km_ds))
        km_ds = Subset(km_ds, indices=range(n))

    return km_ds


def get_registration_ds(cfg, metadata_path, split: Literal["train", "val", "test"]):
    """
    dataset for testing mi estimation for registration
    """
    pass  # todo
