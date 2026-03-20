import re
import random
import json
from pathlib import Path
from monai.data.dataset import CacheDataset

TRAIN = "train"
VAL = "val"
TEST = "test"


def write_metadata(data_cfg):
    """
    split samples by category,
    create ds splits per category,
    write ds metadata file
    """
    root = Path(data_cfg.root_dir)

    sample_regex = re.compile(data_cfg.sample_regex_pattern)
    all_sample_files = sorted(root.glob(data_cfg.sample_glob_pattern))

    modality_name_by_code = {
        modality_cfg.code: modality_cfg.name for modality_cfg in data_cfg.modalities
    }
    category_name_by_code = {
        category_cfg.code: category_cfg.name for category_cfg in data_cfg.categories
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
                len(data_cfg.categories) == 1
            ), "Regex has no category_code but config defines multiple categories"
            category_name = data_cfg.categories[0].name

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
        abs(
            (
                data_cfg.splits.ratios.train
                + data_cfg.splits.ratios.val
                + data_cfg.splits.ratios.test
            )
            - 1.0
        )
        < 1e-8
    ), "Split ratios must sum to 1"
    splits_per_category = {}
    for c, samples in samples_by_category.items():
        random.seed(data_cfg.splits.seed)
        random.shuffle(samples)
        n_samples = len(samples)
        n_train = int(n_samples * data_cfg.splits.ratios.train)
        n_val = int(n_samples * data_cfg.splits.ratios.val)

        splits_per_category[c] = {
            TRAIN: samples[:n_train],
            VAL: samples[n_train : n_train + n_val],
            TEST: samples[n_train + n_val :],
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
    metadata_file = Path(data_cfg.metadata.file)
    with metadata_file.open("w") as f:
        json.dump(metadata, f, indent=4)


def get_file_list(data_cfg, metadata, split, filter_partial_modalities=True):
    """
    create path list for monai datasets,
    join splits over categories,
    maybe filter samples with missing modalities
    """
    ds_root = Path(data_cfg.root_dir)

    enabled_categories = [c.name for c in data_cfg.categories if c.enabled]
    enabled_modalities = [m.name for m in data_cfg.modalities if m.enabled]
    paths = []

    for c in enabled_categories:
        category_metadata = metadata["categories"][c]

        for s in category_metadata["splits"][split]["samples"]:
            # skip this if missing modalities
            if filter_partial_modalities and not all(
                modality in s["modality_relfiles"] for modality in enabled_modalities
            ):
                continue

            sample_paths = {
                mod: ds_root / path
                for mod, path in s["modality_relfiles"].items()
                if mod in enabled_modalities
            }
            paths.append(sample_paths)

    return paths


def get_dataset(data_cfg):
    metadata_path = Path(data_cfg.metadata.file)
    if not metadata_path.exists() or data_cfg.metadata.force_overwrite:
        write_metadata(data_cfg)

    with metadata_path.open("r") as f:
        metadata = json.load(f)

    train_paths = get_file_list(data_cfg, metadata, TRAIN)

    import pprint

    pprint.pprint(train_paths[:5])
