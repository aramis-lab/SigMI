import logging
import re
import random
import json
from typing import Literal
from pathlib import Path

import nibabel as nib
from monai.data.dataset import PersistentDataset
import monai.transforms as mT
from omegaconf import OmegaConf
from torch.utils.data import Subset

from monai_npy.dataset import NpyPersistentDataset
from data.wrappers import RepeatedDataset
from data.batch_transform import BatchTransformDataset, SampleTransformDataset
from data.transforms import (
    DuplicateSamplesB,
    AddRandomDerangementIndexB,
    AddRandomPartnerIndexB,
    SpacingB,
    RandomSpacingB,
    RandomSpacingPartneredB,
)

logger = logging.getLogger(__name__)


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
    all_sample_files = sorted(root.glob(cfg.data.sample_glob_pattern))

    modality_name_by_code = {
        modality_cfg.code: modality_cfg.name for modality_cfg in cfg.data.modalities
    }
    category_name_by_code = {
        category_cfg.code: category_cfg.name for category_cfg in cfg.data.categories
    }

    # build sample list
    samples_by_key = {}
    for sample_file in all_sample_files:
        match = sample_regex.fullmatch(sample_file.name)
        assert (
            match is not None
        ), f"Filename does not match sample regex: {sample_file.name}"
        captures = match.groupdict()

        # modality
        modality_code = captures["modality_code"]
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
        orig_index = captures["orig_index"]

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
    filter_partial_modalities=True,
):
    """
    create monai flat list of dict pattern,
    join splits over categories,
    maybe filter samples with missing modalities
    """
    ds_root = Path(cfg.data.root_dir)

    enabled_categories = [c.name for c in cfg.data.categories if c.enabled]
    enabled_modalities = [m.name for m in cfg.data.modalities if m.enabled]
    samples = []

    for c in enabled_categories:
        category_metadata = metadata["categories"][c]

        for s in category_metadata["splits"][split]["samples"]:
            # skip this if missing modalities
            if filter_partial_modalities and not all(
                modality in s["modality_relfiles"] for modality in enabled_modalities
            ):
                continue

            # paths
            sample = {
                mod: ds_root / path
                for mod, path in s["modality_relfiles"].items()
                if mod in enabled_modalities
            }

            # other metadata
            sample["id"] = s["id"]
            sample["orig_id"] = s["orig_id"]
            sample["category"] = s["category"]

            samples.append(sample)

    image_keys = enabled_modalities
    return samples, image_keys


def _get_base_ds(cfg, metadata, split: Literal["train", "val", "test"]):
    """
    dataset cached with deterministic transforms
    """
    ds_data, image_keys = _monai_ds_data(cfg, metadata, split)

    # limit samples if specified
    if cfg.data.limit_samples[split] and cfg.data.limit_samples[split] > 0:
        ds_data = ds_data[: cfg.data.limit_samples[split]]

    # deterministic transforms
    transforms = [
        mT.LoadImaged(image_keys),
        mT.EnsureChannelFirstd(image_keys),
        mT.EnsureTyped(image_keys, track_meta=True),
        mT.Orientationd(image_keys, axcodes="RAS"),
        mT.ScaleIntensityd(image_keys),
    ]

    # cache
    if cfg.data.processing.backend.memmap_dataset:
        ds = NpyPersistentDataset(
            data=ds_data,
            transform=mT.Compose(transforms),
            cache_dir=cfg.data.cache.dir,
            track_meta=True,
            weights_only=False,
        )
    else:
        ds = PersistentDataset(
            data=ds_data,
            transform=mT.Compose(transforms),
            cache_dir=cfg.data.cache.dir,
            track_meta=True,
            weights_only=False,
        )

    return ds, image_keys


def get_train_ds(cfg, metadata_path, split: Literal["train", "val", "test"], base_batch_size: int):
    """
    dataset for training a discriminator
    """

    with Path(metadata_path).open("r") as f:
        metadata = json.load(f)

    base_ds, image_keys = _get_base_ds(cfg, metadata, split=split)

    if cfg.data.processing.pairing.within_volume:
        assert (
            cfg.data.patches_per_volume >= 2
        ), "within_volume pairing requires patches_per_volume >= 2"

    # pair negative samples
    if cfg.data.processing.pairing.mode == "derange":
        add_neg_idx = AddRandomDerangementIndexB(
            key="neg_idx",
            group_key="id" if cfg.data.processing.pairing.within_volume else None,
        )
    elif cfg.data.processing.pairing.mode == "partner":
        add_neg_idx = AddRandomPartnerIndexB(
            key="neg_idx",
            group_key="id" if cfg.data.processing.pairing.within_volume else None,
        )
    else:
        raise ValueError(
            f"Unsupported pairing mode: {cfg.data.processing.pairing.mode}"
        )

    # respacing
    if cfg.data.processing.spacing.mode == "const":
        spacing = SpacingB(
            keys=image_keys,
            pixdim=OmegaConf.to_container(
                cfg.data.processing.spacing.const.pixdim, resolve=True
            ),
            spacing_key="spacing",
            lazy=True,
        )
    elif cfg.data.processing.spacing.mode == "disc":
        if cfg.data.processing.spacing.disc.partners_equal:
            assert (
                cfg.data.processing.pairing.mode == "partner"
            ), "partners_equal requires partner pairing mode"
            spacing = RandomSpacingPartneredB(
                keys=image_keys,
                partner_key="neg_idx",
                pixdim_choices=OmegaConf.to_container(
                    cfg.data.processing.spacing.disc.pixdims, resolve=True
                ),
                spacing_key="spacing",
                lazy=True,
            )
        else:
            spacing = RandomSpacingB(
                keys=image_keys,
                pixdim_choices=OmegaConf.to_container(
                    cfg.data.processing.spacing.disc.pixdims, resolve=True
                ),
                spacing_key="spacing",
                lazy=True,
            )
    elif cfg.data.processing.spacing.mode == "cont":
        raise NotImplementedError("Cont spacing not implemented yet")
    else:
        raise ValueError(
            f"Unsupported spacing mode: {cfg.data.processing.spacing.mode}"
        )

    batch = [
        DuplicateSamplesB(
            repeats=cfg.data.patches_per_volume,
            key="patch_id",
        ),
        add_neg_idx,  # requires when adding neg indices within same scan
        spacing,
    ]

    # post batch sample transform list
    post = [
        mT.RandSpatialCropd(
            keys=image_keys,
            roi_size=OmegaConf.to_container(
                cfg.data.processing.patch_size, resolve=True
            ),
            random_size=False,
            lazy=True,
        ),
        mT.ResizeWithPadOrCropd(
            keys=image_keys,
            spatial_size=OmegaConf.to_container(
                cfg.data.processing.patch_size, resolve=True
            ),
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=cfg.data.processing.train_aug.rand_flip_prob,
            spatial_axis=0,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=cfg.data.processing.train_aug.rand_flip_prob,
            spatial_axis=1,
            lazy=True,
        ),
        mT.RandFlipd(
            keys=image_keys,
            prob=cfg.data.processing.train_aug.rand_flip_prob,
            spatial_axis=2,
            lazy=True,
        ),
        mT.RandRotate90d(
            keys=image_keys,
            prob=cfg.data.processing.train_aug.rand_rotate90_prob,
            max_k=cfg.data.processing.train_aug.rand_rotate90_max_k,
            lazy=True,
        ),
        mT.EnsureTyped(image_keys, track_meta=False),
    ]

    train_ds = BatchTransformDataset(
        base_dataset=base_ds,
        base_batch_size=base_batch_size,
        pre_transform=None,
        batch_transform=mT.Compose(batch, map_items=False, lazy=None),
        post_transform=mT.Compose(post, lazy=None),
        scipy_lazy=cfg.data.processing.backend.scipy_lazy,
    )
    return train_ds


def get_val_ds(cfg, metadata_path, split: Literal["train", "val", "test"], base_batch_size: int):
    """
    dataset for validation during training of a discriminator
    """
    with Path(metadata_path).open("r") as f:
        metadata = json.load(f)

    base_ds, image_keys = _get_base_ds(cfg, metadata, split=split)

    if cfg.data.processing.pairing.within_volume:
        assert (
            cfg.data.patches_per_volume >= 2
        ), "within_volume pairing requires patches_per_volume >= 2"

    # pair negative samples
    if cfg.data.processing.pairing.mode == "derange":
        add_neg_idx = AddRandomDerangementIndexB(
            key="neg_idx",
            group_key="id" if cfg.data.processing.pairing.within_volume else None,
        )
    elif cfg.data.processing.pairing.mode == "partner":
        add_neg_idx = AddRandomPartnerIndexB(
            key="neg_idx",
            group_key="id" if cfg.data.processing.pairing.within_volume else None,
        )
    else:
        raise ValueError(
            f"Unsupported pairing mode: {cfg.data.processing.pairing.mode}"
        )

    # respacing
    if cfg.data.processing.spacing.mode == "const":
        spacing = SpacingB(
            keys=image_keys,
            pixdim=OmegaConf.to_container(
                cfg.data.processing.spacing.const.pixdim, resolve=True
            ),
            spacing_key="spacing",
            lazy=True,
        )
    elif cfg.data.processing.spacing.mode == "disc":
        if cfg.data.processing.spacing.disc.partners_equal:
            assert (
                cfg.data.processing.pairing.mode == "partner"
            ), "partners_equal requires partner pairing mode"
            spacing = RandomSpacingPartneredB(
                keys=image_keys,
                partner_key="neg_idx",
                pixdim_choices=OmegaConf.to_container(
                    cfg.data.processing.spacing.disc.pixdims, resolve=True
                ),
                spacing_key="spacing",
                lazy=True,
            )
        else:
            spacing = RandomSpacingB(
                keys=image_keys,
                pixdim_choices=OmegaConf.to_container(
                    cfg.data.processing.spacing.disc.pixdims, resolve=True
                ),
                spacing_key="spacing",
                lazy=True,
            )
    elif cfg.data.processing.spacing.mode == "cont":
        raise NotImplementedError("Cont spacing not implemented yet")
    else:
        raise ValueError(
            f"Unsupported spacing mode: {cfg.data.processing.spacing.mode}"
        )

    batch = [
        DuplicateSamplesB(
            repeats=cfg.data.patches_per_volume,
            key="patch_id",
        ),
        add_neg_idx,
        spacing,
    ]

    post = [
        mT.ResizeWithPadOrCropd(
            keys=image_keys,
            spatial_size=OmegaConf.to_container(
                cfg.data.processing.patch_size, resolve=True
            ),
            lazy=True,
        ),
        mT.EnsureTyped(image_keys, track_meta=False),
    ]

    val_ds = BatchTransformDataset(
        base_dataset=base_ds,
        base_batch_size=base_batch_size,
        pre_transform=None,
        batch_transform=mT.Compose(batch, map_items=False, lazy=None),
        post_transform=mT.Compose(post, lazy=None),
        scipy_lazy=cfg.data.processing.backend.scipy_lazy,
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

    pre = [
        mT.Spacingd(
            keys=image_keys,
            pixdim=spacing,
            mode=("trilinear",) * len(image_keys),
            lazy=True,
        ),
        mT.RandSpatialCropd(
            keys=image_keys,
            roi_size=OmegaConf.to_container(
                cfg.data.processing.patch_size, resolve=True
            ),
            random_size=False,
            lazy=True,
        ),
        mT.ResizeWithPadOrCropd(
            keys=image_keys,
            spatial_size=OmegaConf.to_container(
                cfg.data.processing.patch_size, resolve=True
            ),
            lazy=True,
        ),
        mT.EnsureTyped(image_keys, track_meta=False),
    ]

    cbr_ds = SampleTransformDataset(
        base_dataset=base_ds,
        transform=mT.Compose(pre, lazy=None),
        scipy_lazy=cfg.data.processing.backend.scipy_lazy,
    )

    n_samples = cfg.eval.cbr.n_samples
    if n_samples is not None:
        n = min(int(n_samples), len(cbr_ds))
        cbr_ds = Subset(cbr_ds, indices=range(n))

    cbr_ds = RepeatedDataset(cbr_ds, repeats=cfg.eval.cbr.patches_per_sample)
    return cbr_ds


def get_registration_ds(cfg, metadata_path, split: Literal["train", "val", "test"]):
    """
    dataset for testing mi estimation for registration
    """
    pass  # todo
