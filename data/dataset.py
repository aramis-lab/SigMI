import re
import random
import json
import shutil
from typing import Literal
from pathlib import Path

from monai.data.dataset import PersistentDataset
import monai.transforms as mT
from omegaconf import OmegaConf

from data.augmentation import RandomMultiScalePatchd


def _write_metadata(cfg):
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
    metadata = {"total_n_samples": len(all_samples), "categories": {}}
    for c, splits in splits_per_category.items():
        metadata["categories"][c] = {
            "category_n_samples": len(samples_by_category[c]),
            "splits": {
                split_name: {"n_samples": len(split_samples), "samples": split_samples}
                for split_name, split_samples in splits.items()
            },
        }
    metadata_file = Path(cfg.data.metadata.file)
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


def get_dataset(cfg, split: Literal["train", "val", "test"]):
    # create and dump metadata
    metadata_path = Path(cfg.data.metadata.file)
    if not metadata_path.exists() or cfg.data.metadata.force_overwrite:
        _write_metadata(cfg)

    cache_dir = Path(cfg.data.cache.dir)
    if cfg.data.cache.force_rebuild:
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # turn metadata into monai data format
    with metadata_path.open("r") as f:
        metadata = json.load(f)
    ds_data, image_keys = _monai_ds_data(cfg, metadata, split)

    # limit samples if specified
    if cfg.data.limit_samples[split] and cfg.data.limit_samples[split] > 0:
        ds_data = ds_data[: cfg.data.limit_samples[split]]

    transforms = [
        mT.LoadImaged(image_keys),
        mT.EnsureChannelFirstd(image_keys),
        mT.EnsureTyped(image_keys, track_meta=True),
        mT.ScaleIntensityd(image_keys),
        RandomMultiScalePatchd(
            keys=image_keys,
            patch_size=OmegaConf.to_container(cfg.data.patch_size, resolve=True),
            pixdim_choices=OmegaConf.to_container(
                cfg.data.pixdim_choices, resolve=True
            ),
        ),
    ]

    if split == "train":
        transforms += [
            mT.RandFlipd(
                keys=image_keys, prob=cfg.data.train_aug.rand_flip_prob, spatial_axis=0
            ),
            mT.RandFlipd(
                keys=image_keys, prob=cfg.data.train_aug.rand_flip_prob, spatial_axis=1
            ),
            mT.RandFlipd(
                keys=image_keys, prob=cfg.data.train_aug.rand_flip_prob, spatial_axis=2
            ),
            mT.RandRotate90d(
                keys=image_keys,
                prob=cfg.data.train_aug.rand_rotate90_prob,
                max_k=cfg.data.train_aug.rand_rotate90_max_k,
            ),
        ]

    transforms += [mT.EnsureTyped(image_keys, track_meta=False)]

    ds = PersistentDataset(
        data=ds_data,
        transform=mT.Compose(transforms),
        cache_dir=cache_dir,
        track_meta=True,
        weights_only=False,
    )

    return ds
