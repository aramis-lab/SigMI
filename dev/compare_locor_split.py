import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from composable_mapping import DataFormat, from_file

from eval.metrics.locor import LocorMetric
from eval.registration.solvers.multires_svf import (
    register_multires_svf as split_register,
)
from eval.registration.locor_upstream.affine_transformation import (
    AffineTransformationTypeDefinition,
)
from eval.registration.locor_upstream.config_parameters import (
    AffineStageParameters,
    DenseStageParameters,
    FeatureExtractionParameters,
    ImageParameters,
    RegistrationParameters,
    RegularizationParameters,
)
from eval.registration.locor_upstream.registration import (
    register as upstream_register,
)
from eval.registration.locor_upstream.regularization import BendingEnergy


def _write_image(path, shift, spatial_size):
    axis = np.linspace(-1.0, 1.0, spatial_size, dtype=np.float32)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    image = (
        np.exp(-((x - 0.20 - shift[0]) ** 2 + (y + 0.10 - shift[1]) ** 2 + z**2) / 0.18)
        + 0.45
        * np.exp(
            -(
                (x + 0.35 - shift[0]) ** 2
                + (y - 0.25 - shift[1]) ** 2
                + (z + 0.15 - shift[2]) ** 2
            )
            / 0.08
        )
    ).astype(np.float32)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    nib.save(nib.Nifti1Image(image, affine), path)


def _image_parameters(image, multiplier):
    n_dims = len(image.coordinate_system.spatial_shape)
    spacing = image.coordinate_system.grid_spacing_cpu()
    return ImageParameters(
        image_sampling_spacing=multiplier * spacing,
        similarity_sliding_window_stride=[2] * n_dims,
        similarity_sliding_window_std=multiplier * spacing * 0.8,
    )


def _parameters(reference, moving, include_dense, n_iterations):
    reference_spacing = reference.coordinate_system.grid_spacing_cpu()
    feature_parameters = FeatureExtractionParameters(
        n_features=3,
        n_hidden_features=[4, 4],
    )
    dense_stages = []
    if include_dense:
        dense_stages.append(
            DenseStageParameters(
                n_iterations=n_iterations,
                feature_learning_rate=0.01,
                deformation_learning_rate=0.04,
                deformation_sampling_spacing=2.0 * reference_spacing,
                spline_grid_spacing=4.0 * reference_spacing,
                reference_image_parameters=_image_parameters(reference, multiplier=2.0),
                moving_image_parameters=_image_parameters(moving, multiplier=2.0),
                reference_regularization_parameters=RegularizationParameters(
                    weight=1.0,
                    loss=BendingEnergy(),
                ),
                moving_regularization_parameters=None,
            )
        )

    return RegistrationParameters(
        feature_extraction_parameters_reference=feature_parameters,
        feature_extraction_parameters_moving=feature_parameters,
        affine_stage_parameters=AffineStageParameters(
            n_iterations=n_iterations,
            feature_learning_rate=0.01,
            transformation_learning_rate=0.005,
            reference_image_parameters=_image_parameters(reference, multiplier=2.0),
            moving_image_parameters=_image_parameters(moving, multiplier=2.0),
            transformation_type=AffineTransformationTypeDefinition.full(),
        ),
        dense_stage_parameters=dense_stages,
    )


def _load_pair(output_dir, spatial_size):
    output_dir.mkdir(parents=True, exist_ok=True)
    fixed_path = output_dir / "fixed.nii.gz"
    moving_path = output_dir / "moving.nii.gz"
    _write_image(fixed_path, shift=(0.0, 0.0, 0.0), spatial_size=spatial_size)
    _write_image(moving_path, shift=(0.08, -0.05, 0.04), spatial_size=spatial_size)
    reference = from_file(str(fixed_path), dtype=torch.float32)
    moving = from_file(str(moving_path), dtype=torch.float32)
    return fixed_path, moving_path, reference, moving


def _reload_pair(fixed_path, moving_path):
    reference = from_file(str(fixed_path), dtype=torch.float32)
    moving = from_file(str(moving_path), dtype=torch.float32)
    return reference, moving


def _deformation_values(deformation):
    return (
        deformation.sample(data_format=DataFormat.voxel_displacements())
        .generate_values()
        .detach()
        .cpu()
    )


def _case(output_dir, name, include_dense, seed, device, n_iterations):
    spatial_size = 16 if include_dense else 8
    fixed_path, moving_path, reference, moving = _load_pair(
        output_dir / name,
        spatial_size=spatial_size,
    )
    parameters = _parameters(
        reference=reference,
        moving=moving,
        include_dense=include_dense,
        n_iterations=n_iterations,
    )

    torch.manual_seed(seed)
    upstream_deformations = upstream_register(
        reference=reference,
        moving=moving,
        parameters=parameters,
        devices=[device],
    )

    reference, moving = _reload_pair(fixed_path=fixed_path, moving_path=moving_path)
    parameters = _parameters(
        reference=reference,
        moving=moving,
        include_dense=include_dense,
        n_iterations=n_iterations,
    )
    torch.manual_seed(seed)
    split_deformations = split_register(
        reference=reference,
        moving=moving,
        parameters=parameters,
        metric=LocorMetric(cfg=None),
        devices=[device],
    )

    rows = []
    for direction, upstream_deformation, split_deformation in zip(
        ["reference_to_moving", "moving_to_reference"],
        upstream_deformations,
        split_deformations,
    ):
        upstream_values = _deformation_values(upstream_deformation)
        split_values = _deformation_values(split_deformation)
        difference = (upstream_values - split_values).abs()
        rows.append(
            {
                "direction": direction,
                "max_abs": float(difference.max().item()),
                "mean_abs": float(difference.mean().item()),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/deepmi_locor_split_compare"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-iterations", type=int, default=2)
    parser.add_argument(
        "--case",
        choices=["all", "affine", "affine_dense"],
        default="all",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    results = {}
    if args.case in ["all", "affine"]:
        results["affine"] = _case(
            output_dir=args.output_dir,
            name="affine",
            include_dense=False,
            seed=int(args.seed),
            device=device,
            n_iterations=int(args.n_iterations),
        )
    if args.case in ["all", "affine_dense"]:
        results["affine_dense"] = _case(
            output_dir=args.output_dir,
            name="affine_dense",
            include_dense=True,
            seed=int(args.seed),
            device=device,
            n_iterations=int(args.n_iterations),
        )
    output_path = args.output_dir / "comparison.json"
    with output_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
