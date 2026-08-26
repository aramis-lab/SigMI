import argparse
import json
import re
from pathlib import Path

import numpy as np


_IMAGE_NAME = re.compile(
    r"ReMIND2Reg_(?P<subject_id>\d{4})_(?P<modality_id>\d{4})\.nii\.gz"
)
_MODALITY_NAMES = {
    "0000": "ius",
    "0001": "cet1",
    "0002": "t2",
}
_PAIR_CATEGORIES = {
    "0001": "cet1",
    "0002": "t2",
}


def _relative_path(value):
    return str(value).removeprefix("./")


def _image_identity(relative_path):
    match = _IMAGE_NAME.fullmatch(Path(relative_path).name)
    assert match is not None, (
        f"unexpected ReMIND2Reg image name: {relative_path}"
    )
    return match.groupdict()


def _landmark_relative_path(image_relative_path):
    return str(
        Path(image_relative_path.replace("imagesTr/", "landmarksTr/"))
        .with_suffix("")
        .with_suffix(".csv")
    )


def _landmarks(root, image_relative_path):
    landmark_relative_path = _landmark_relative_path(image_relative_path)
    values = np.loadtxt(
        root / landmark_relative_path,
        delimiter=",",
        ndmin=2,
    )
    assert values.shape[1] == 3, (
        f"ReMIND2Reg landmarks must be shaped (n,3): "
        f"{landmark_relative_path}"
    )
    return values.tolist()


def _sample(relative_path, sample_id, spatial_size):
    identity = _image_identity(relative_path)
    return {
        "id": sample_id,
        "orig_id": (
            f"{identity['subject_id']}_{identity['modality_id']}"
        ),
        "category": "default",
        "modality_relfiles": {
            _MODALITY_NAMES[identity["modality_id"]]: relative_path,
        },
        "spatial_size": spatial_size,
    }


def _split(samples):
    return {
        "n_samples": len(samples),
        "samples": samples,
    }


def convert_remind2reg_2025_metadata(source_path, output_path):
    """translate the publisher pair config into project metadata."""
    source_path = Path(source_path)
    output_path = Path(output_path)
    root = source_path.parent
    source = json.loads(source_path.read_text())
    assert source["task_name"] == "ReMIND2Reg"
    expected_shape = [int(value) for value in source["expected_shape"]]
    assert len(expected_shape) == 4 and expected_shape[-1] == 3
    spatial_size = expected_shape[:3]

    pairs = [
        {
            "fixed": _relative_path(row["fixed"]),
            "moving": _relative_path(row["moving"]),
        }
        for row in source["eval_pairs"]
    ]
    image_paths = list(
        dict.fromkeys(
            path
            for pair in pairs
            for path in (pair["fixed"], pair["moving"])
        )
    )
    for image_path in image_paths:
        assert (root / image_path).is_file(), (
            f"missing ReMIND2Reg image: {image_path}"
        )
        landmark_path = _landmark_relative_path(image_path)
        assert (root / landmark_path).is_file(), (
            f"missing ReMIND2Reg landmarks: {landmark_path}"
        )

    samples = [
        _sample(
            relative_path=relative_path,
            sample_id=index,
            spatial_size=spatial_size,
        )
        for index, relative_path in enumerate(image_paths)
    ]
    registration_pairs = []
    for pair_index, pair in enumerate(pairs):
        fixed = _image_identity(pair["fixed"])
        moving = _image_identity(pair["moving"])
        assert fixed["subject_id"] == moving["subject_id"]
        assert fixed["modality_id"] == "0000"
        assert moving["modality_id"] in _PAIR_CATEGORIES
        sample_id = (
            f"{fixed['subject_id']}_{fixed['modality_id']}"
            f"--{moving['subject_id']}_{moving['modality_id']}"
        )
        registration_pairs.append(
            {
                "sample_id": sample_id,
                "orig_id": fixed["subject_id"],
                "pair_index": pair_index,
                "category": _PAIR_CATEGORIES[moving["modality_id"]],
                "transform_type": "provided",
                "fixed_relfile": pair["fixed"],
                "moving_relfile": pair["moving"],
                "reference_landmarks": _landmarks(root, pair["fixed"]),
                "target_landmarks": _landmarks(root, pair["moving"]),
                "fixed_subject_id": fixed["subject_id"],
                "moving_subject_id": moving["subject_id"],
                "fixed_modality_id": fixed["modality_id"],
                "moving_modality_id": moving["modality_id"],
            }
        )

    metadata = {
        "source": {
            "format": "remind2reg_2025",
            "file": source_path.name,
            "task_name": source["task_name"],
            "eval_config_version": source["eval_config_version"],
        },
        "total_n_samples": len(samples),
        "size_stats": {
            "min_size": spatial_size,
            "max_size": spatial_size,
        },
        "categories": {
            "default": {
                "category_n_samples": len(samples),
                "size_stats": {
                    "min_size": spatial_size,
                    "max_size": spatial_size,
                },
                "splits": {
                    "train": _split([]),
                    "val": _split([]),
                    "test": _split(samples),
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
    output_path.write_text(json.dumps(metadata, indent=4) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="translate the publisher ReMIND2Reg pair config"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "ds/remind2reg_2025/"
            "ReMIND2Reg_VAL_evaluation_config.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ds/remind2reg_2025/dataset_metadata.json"),
    )
    args = parser.parse_args()
    metadata = convert_remind2reg_2025_metadata(
        source_path=args.source,
        output_path=args.output,
    )
    print(
        f"Wrote {args.output} with "
        f"{len(metadata['registration_pairs']['test'])} test pairs"
    )


if __name__ == "__main__":
    main()
