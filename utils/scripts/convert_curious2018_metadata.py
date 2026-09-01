import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


_CASE_IDS = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    21,
    23,
    24,
    25,
    26,
    27,
)


def _tag_points(tag_path):
    lines = tag_path.read_text().splitlines()
    assert lines[0] == "MNI Tag Point File"
    assert lines[1] == "Volumes = 2;"
    points_index = lines.index("Points =")
    point_lines = [line.strip() for line in lines[points_index + 1 :] if line.strip()]
    assert point_lines[-1].endswith(";")
    point_lines[-1] = point_lines[-1].removesuffix(";").rstrip()
    coordinates = []
    for line in point_lines:
        values = line.split()
        assert len(values) == 7 and values[-1] == '""', (
            f"unexpected CuRIOUS tag point: {line}"
        )
        coordinates.append([float(value) for value in values[:6]])
    points = np.asarray(coordinates, dtype=np.float64)
    assert points.ndim == 2 and points.shape[1] == 6
    return points[:, :3], points[:, 3:]


def _world_to_normalized(points_world, image):
    points_voxel = nib.affines.apply_affine(
        np.linalg.inv(image.affine),
        points_world,
    )
    half_fov = (np.asarray(image.shape, dtype=np.float64) - 1.0) / 2.0
    points_normalized = points_voxel / half_fov - 1.0
    assert np.all(np.abs(points_normalized) <= 1.0), (
        "CuRIOUS landmarks must lie inside the FLAIR grid"
    )
    return points_normalized


def _resample_before_us(source_path, output_path, fixed_image):
    before_us = nib.load(source_path)
    assert len(before_us.shape) == 3
    resampled = resample_from_to(
        before_us,
        (fixed_image.shape, fixed_image.affine),
        order=1,
        mode="constant",
        cval=0.0,
    )
    values = np.asarray(resampled.dataobj, dtype=np.float32)
    header = fixed_image.header.copy()
    header.set_data_dtype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(
        nib.Nifti1Image(values, fixed_image.affine, header=header),
        output_path,
    )
    output = nib.load(output_path)
    assert output.shape == fixed_image.shape
    assert np.allclose(output.affine, fixed_image.affine)


def _split(samples):
    return {
        "n_samples": len(samples),
        "samples": samples,
    }


def convert_curious2018_metadata(root, output_path):
    """materialize the public CuRIOUS MRI-beforeUS training benchmark."""
    root = Path(root)
    output_path = Path(output_path)
    samples = []
    registration_pairs = []
    for sample_index, case_id in enumerate(_CASE_IDS):
        case_name = f"Case{case_id}"
        fixed_relfile = f"RESECT/NIFTI/{case_name}/MRI/{case_name}-FLAIR.nii.gz"
        source_moving_relfile = (
            f"RESECT/NIFTI/{case_name}/US/{case_name}-US-before.nii.gz"
        )
        moving_relfile = (
            f"curious2018_preprocessed/{case_name}/"
            f"{case_name}-US-before-on-FLAIR.nii.gz"
        )
        tag_relfile = (
            f"RESECT/NIFTI/{case_name}/Landmarks/"
            f"{case_name}-MRI-beforeUS.tag"
        )
        fixed_path = root / fixed_relfile
        source_moving_path = root / source_moving_relfile
        tag_path = root / tag_relfile
        assert fixed_path.is_file(), f"missing CuRIOUS FLAIR: {fixed_path}"
        assert source_moving_path.is_file(), (
            f"missing CuRIOUS before-US: {source_moving_path}"
        )
        assert tag_path.is_file(), f"missing CuRIOUS landmarks: {tag_path}"

        fixed_image = nib.load(fixed_path)
        assert len(fixed_image.shape) == 3
        _resample_before_us(
            source_path=source_moving_path,
            output_path=root / moving_relfile,
            fixed_image=fixed_image,
        )
        reference_world, target_world = _tag_points(tag_path)
        reference_normalized = _world_to_normalized(reference_world, fixed_image)
        target_normalized = _world_to_normalized(target_world, fixed_image)

        samples.append(
            {
                "id": sample_index,
                "orig_id": case_name,
                "category": "default",
                "modality_relfiles": {
                    "flair": fixed_relfile,
                    "ius": moving_relfile,
                },
            }
        )
        registration_pairs.append(
            {
                "sample_id": f"{case_name}-FLAIR--{case_name}-US-before",
                "orig_id": case_name,
                "pair_index": sample_index,
                "category": "default",
                "transform_type": "provided",
                "fixed_relfile": fixed_relfile,
                "moving_relfile": moving_relfile,
                "source_moving_relfile": source_moving_relfile,
                "tag_relfile": tag_relfile,
                "reference_landmarks": reference_normalized.tolist(),
                "target_landmarks": target_normalized.tolist(),
                "reference_landmarks_world": reference_world.tolist(),
                "target_landmarks_world": target_world.tolist(),
                "fixed_subject_id": case_name,
                "moving_subject_id": case_name,
                "fixed_modality_id": "FLAIR",
                "moving_modality_id": "US-before",
                "moving_resampled_to_fixed_grid": True,
            }
        )

    metadata = {
        "source": {
            "format": "curious2018",
            "dataset": "RESECT",
            "challenge": "CuRIOUS 2018",
            "landmark_pair": "MRI-beforeUS",
            "fixed_mri_sequence": "FLAIR",
        },
        "total_n_samples": len(samples),
        "categories": {
            "default": {
                "category_n_samples": len(samples),
                "splits": {
                    "train": _split(samples),
                    "val": _split([]),
                    "test": _split([]),
                },
            }
        },
        "registration_pairs": {
            "train": registration_pairs,
            "val": [],
            "test": [],
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metadata, indent=4) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="materialize CuRIOUS 2018 metadata from RESECT"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("ds/resect"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ds/resect/dataset_metadata.json"),
    )
    args = parser.parse_args()
    metadata = convert_curious2018_metadata(
        root=args.root,
        output_path=args.output,
    )
    print(
        f"Wrote {args.output} with "
        f"{len(metadata['registration_pairs']['train'])} training pairs"
    )


if __name__ == "__main__":
    main()
