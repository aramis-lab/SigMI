import argparse
import json
import re
from pathlib import Path


_LUMIR_NAME = re.compile(
    r"LUMIRMRI_(?P<subject_id>\d{4})_(?P<modality_id>\d{4})\.nii\.gz"
)
_EVALUATION_TASKS = {
    "LUMIR25_VAL_LUMIR24_Landmark_evaluation_config.json": (
        "in_domain_landmark"
    ),
    "LUMIR25_VAL_LUMIR24_Segmentation_evaluation_config.json": (
        "in_domain_segmentation"
    ),
    "LUMIR25_VAL_HighField_Segmentation_evaluation_config.json": (
        "out_of_domain_segmentation"
    ),
    "LUMIR25_VAL_MultiModal_Segmentation_evaluation_config.json": (
        "multimodal_segmentation"
    ),
}


def _relative_path(value):
    return str(value).removeprefix("./")


def _label_relative_path(image_relative_path):
    return image_relative_path.replace(
        "imagesVal/",
        "simplelabelsVal/",
    )


def _image_identity(relative_path):
    match = _LUMIR_NAME.fullmatch(Path(relative_path).name)
    assert match is not None, f"unexpected LUMIR image name: {relative_path}"
    return match.groupdict()


def _sample(relative_path, sample_id, category, spatial_size, root):
    identity = _image_identity(relative_path)
    modality_relfiles = {"t1": relative_path}
    label_relative_path = _label_relative_path(relative_path)
    if (root / label_relative_path).exists():
        modality_relfiles["simple_labels"] = label_relative_path
    return {
        "id": sample_id,
        "orig_id": identity["subject_id"],
        "category": category,
        "modality_relfiles": modality_relfiles,
        "spatial_size": spatial_size,
    }


def _split(samples):
    return {
        "n_samples": len(samples),
        "samples": samples,
    }


def _evaluation_task_by_sample_id(evaluation_config_dir):
    evaluation_config_dir = Path(evaluation_config_dir)
    task_by_sample_id = {}
    for filename, task in _EVALUATION_TASKS.items():
        config = json.loads((evaluation_config_dir / filename).read_text())
        for pair in config["eval_pairs"]:
            fixed = _image_identity(_relative_path(pair["fixed"]))
            moving = _image_identity(_relative_path(pair["moving"]))
            sample_id = (
                f"{fixed['subject_id']}_{fixed['modality_id']}"
                f"--{moving['subject_id']}_{moving['modality_id']}"
            )
            assert sample_id not in task_by_sample_id
            task_by_sample_id[sample_id] = task
    return task_by_sample_id


def convert_lumir_metadata(source_path, output_path, evaluation_config_dir):
    """translate the official fixed LUMIR index into project metadata."""
    source_path = Path(source_path)
    output_path = Path(output_path)
    root = source_path.parent
    source = json.loads(source_path.read_text())
    spatial_size = [int(value) for value in source["tensorImageShape"]["0"]]

    training_paths = [
        _relative_path(row["image"]) for row in source["training"]
    ]
    assert len(training_paths) == int(source["numTraining"])
    validation_pairs = [
        {
            "fixed": _relative_path(row["fixed"]),
            "moving": _relative_path(row["moving"]),
        }
        for row in source["validation"]
    ]
    assert len(validation_pairs) == int(source["numValidation"])
    evaluation_task_by_sample_id = _evaluation_task_by_sample_id(
        evaluation_config_dir
    )
    validation_paths = list(
        dict.fromkeys(
            path
            for pair in validation_pairs
            for path in (pair["fixed"], pair["moving"])
        )
    )

    train_samples = [
        _sample(
            relative_path=relative_path,
            sample_id=index,
            category="default",
            spatial_size=spatial_size,
            root=root,
        )
        for index, relative_path in enumerate(training_paths)
    ]
    test_samples = [
        _sample(
            relative_path=relative_path,
            sample_id=len(train_samples) + index,
            category="default",
            spatial_size=spatial_size,
            root=root,
        )
        for index, relative_path in enumerate(validation_paths)
    ]

    registration_pairs = []
    for pair_index, pair in enumerate(validation_pairs):
        fixed_identity = _image_identity(pair["fixed"])
        moving_identity = _image_identity(pair["moving"])
        sample_id = (
            f"{fixed_identity['subject_id']}_{fixed_identity['modality_id']}"
            f"--{moving_identity['subject_id']}_{moving_identity['modality_id']}"
        )
        fixed_label = _label_relative_path(pair["fixed"])
        moving_label = _label_relative_path(pair["moving"])
        row = {
            "sample_id": sample_id,
            "orig_id": sample_id,
            "pair_index": pair_index,
            "category": evaluation_task_by_sample_id[sample_id],
            "transform_type": "provided",
            "fixed_relfile": pair["fixed"],
            "moving_relfile": pair["moving"],
            "fixed_subject_id": fixed_identity["subject_id"],
            "moving_subject_id": moving_identity["subject_id"],
            "fixed_modality_id": fixed_identity["modality_id"],
            "moving_modality_id": moving_identity["modality_id"],
        }
        if (root / fixed_label).exists() and (root / moving_label).exists():
            row["fixed_label_map_relfile"] = fixed_label
            row["moving_label_map_relfile"] = moving_label
        registration_pairs.append(row)

    metadata = {
        "source": {
            "format": "lumir_learn2reg_2025",
            "file": source_path.name,
            "name": source["name"],
            "release": source["release"],
        },
        "total_n_samples": len(train_samples) + len(test_samples),
        "size_stats": {
            "min_size": spatial_size,
            "max_size": spatial_size,
        },
        "categories": {
            "default": {
                "category_n_samples": len(train_samples) + len(test_samples),
                "size_stats": {
                    "min_size": spatial_size,
                    "max_size": spatial_size,
                },
                "splits": {
                    "train": _split(train_samples),
                    "val": _split([]),
                    "test": _split(test_samples),
                },
            }
        },
        "registration_pairs": {
            "train": [],
            "val": [],
            "test": registration_pairs,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=4))
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="translate official LUMIR metadata into the fixed project index"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("ds/lumir/LUMIR25_dataset.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ds/lumir/dataset_metadata.json"),
    )
    parser.add_argument(
        "--evaluation-config-dir",
        type=Path,
        default=Path(
            "third_party/LUMIR25_L2R25/"
            "LUMIR25_Evalution_GC/ground-truth"
        ),
    )
    args = parser.parse_args()
    metadata = convert_lumir_metadata(
        args.source,
        args.output,
        args.evaluation_config_dir,
    )
    print(
        f"Wrote {args.output} with "
        f"{metadata['categories']['default']['splits']['train']['n_samples']} "
        f"training images and {len(metadata['registration_pairs']['test'])} "
        f"test pairs"
    )


if __name__ == "__main__":
    main()
