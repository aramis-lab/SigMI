import argparse
from importlib import import_module
from pathlib import Path
import sys

from composable_mapping import DataFormat
from omegaconf import OmegaConf
import torch

from eval.registration.mapping_utils import (
    axis_aligned_nifti_affine,
    tensor_to_mapping,
)
from eval.metrics.locor import LocorMetric
import eval.metrics.locor as modular_metric
from eval.registration.solvers.multires_svf import register_multires_svf
import eval.registration.solvers.multires_svf as modular_solver
from eval.registration.upstream_parity.common import (
    ComparisonReport,
    checked_out_commit,
    compare_optimizer_records,
    optimizer_recorder,
)


UPSTREAM_COMMIT = "d1b67058ba5e54d09283bb31b9d12d058881188f"


def _metric_cfg():
    return OmegaConf.create(
        {
            "name": "locor",
            "channel_mode": "all",
            "feature_extractor": {
                "n_features": 2,
                "n_hidden_features": [3],
                "learning_rate": 0.01,
            },
            "local_least_squares": {
                "window_std": 0.2,
                "window_stride": 2,
                "window_truncate": 3.0,
                "matrix_solve_epsilon": 1.0e-4,
                "logarithm_epsilon": 1.0e-4,
            },
            "static_feature_extractor_fit": {
                "enabled": False,
                "n_iterations": 0,
                "learning_rate": 0.01,
                "downsample_factor": 2,
                "window_stride": 2,
            },
        }
    )


def _make_pair(spatial_size):
    axis = torch.linspace(-1.0, 1.0, spatial_size)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    fixed = (
        torch.exp(-((x - 0.20) ** 2 + (y + 0.10) ** 2 + z.square()) / 0.18)
        + 0.45
        * torch.exp(
            -(
                (x + 0.35).square()
                + (y - 0.25).square()
                + (z + 0.15).square()
            )
            / 0.08
        )
    )
    moving = (
        torch.exp(
            -(
                (x - 0.28).square()
                + (y + 0.15).square()
                + (z - 0.04).square()
            )
            / 0.18
        )
        + 0.45
        * torch.exp(
            -(
                (x + 0.27).square()
                + (y - 0.30).square()
                + (z + 0.11).square()
            )
            / 0.08
        )
    )
    spacing = torch.ones(3)
    nifti_affine = axis_aligned_nifti_affine(spacing)
    return (
        tensor_to_mapping(fixed[None, None], mask=None, nifti_affine=nifti_affine),
        tensor_to_mapping(moving[None, None], mask=None, nifti_affine=nifti_affine),
    )


def _image_parameters(config_parameters, image):
    spacing = image.coordinate_system.grid_spacing_cpu()
    return config_parameters.ImageParameters(
        image_sampling_spacing=2.0 * spacing,
        similarity_sliding_window_stride=[2, 2, 2],
        similarity_sliding_window_std=0.4 * spacing,
        sampling_coordinates_padding=None,
        matrix_solve_epsilon=1.0e-4,
        similarity_logarithm_epsilon=1.0e-4,
        truncate_sliding_window_at_n_stds=3.0,
        truncate_image_smoothing_at_n_stds=4.0,
    )


def _parameters(
    config_parameters,
    affine_transformation,
    regularization,
    reference,
    moving,
    include_dense,
    n_iterations,
):
    feature_parameters = config_parameters.FeatureExtractionParameters(
        n_features=2,
        n_hidden_features=[3],
    )
    fixed_image_parameters = _image_parameters(
        config_parameters,
        reference,
    )
    moving_image_parameters = _image_parameters(
        config_parameters,
        moving,
    )
    transformation_type = (
        affine_transformation.AffineTransformationTypeDefinition.full()
    )
    affine = config_parameters.AffineStageParameters(
        n_iterations=n_iterations,
        feature_learning_rate=0.01,
        transformation_learning_rate=0.005,
        reference_image_parameters=fixed_image_parameters,
        moving_image_parameters=moving_image_parameters,
        transformation_type=transformation_type,
    )
    dense_stages = []
    if include_dense:
        spacing = reference.coordinate_system.grid_spacing_cpu()
        dense_stages.append(
            config_parameters.DenseStageParameters(
                n_iterations=n_iterations,
                feature_learning_rate=0.01,
                deformation_learning_rate=0.04,
                deformation_sampling_spacing=2.0 * spacing,
                spline_grid_spacing=4.0 * spacing,
                reference_image_parameters=_image_parameters(
                    config_parameters,
                    reference,
                ),
                moving_image_parameters=_image_parameters(
                    config_parameters,
                    moving,
                ),
                reference_regularization_parameters=(
                    config_parameters.RegularizationParameters(
                        weight=1.0,
                        loss=regularization.BendingEnergy(),
                    )
                ),
                moving_regularization_parameters=None,
            )
        )
    return config_parameters.RegistrationParameters(
        feature_extraction_parameters_reference=feature_parameters,
        feature_extraction_parameters_moving=feature_parameters,
        affine_stage_parameters=affine,
        dense_stage_parameters=dense_stages,
    )


def _solver_cfg(include_dense, n_iterations):
    dense_stages = []
    if include_dense:
        dense_stages.append(
            {
                "n_iterations": n_iterations,
                "regularization_weight_multiplier": 1.0,
                "deformation_learning_rate_multiplier": 1.0,
                "deformation_sampling_spacing_multiplier": 2.0,
                "spline_grid_spacing_multiplier": 4.0,
                "image_sampling_spacing_multiplier": 2.0,
                "sampling_coordinates_padding": None,
            }
        )
    return OmegaConf.create(
        {
            "learning_rate_multiplier": 1.0,
            "base_dense_learning_rate": 0.04,
            "regularization_base_weight": 0.25,
            "regularization": {
                "loss": "bending_energy",
                "scale_weight_by_image_sampling_spacing_squared": True,
            },
            "n_scalings_and_squarings": 6,
            "image_smoothing_truncate": 4.0,
            "initial": {
                "enabled": True,
                "transformation_type": "affine",
                "n_iterations": n_iterations,
                "transformation_learning_rate": 0.005,
                "image_sampling_spacing_multiplier": 2.0,
                "sampling_coordinates_padding": None,
            },
            "dense_stages": dense_stages,
        }
    )


def _deformation_values(deformation):
    return (
        deformation.sample(data_format=DataFormat.voxel_displacements())
        .generate_values()
        .detach()
        .cpu()
    )


def _run_upstream(modules, spatial_size, include_dense, seed, n_iterations):
    reference, moving = _make_pair(spatial_size)
    parameters = _parameters(
        config_parameters=modules["config"],
        affine_transformation=modules["affine"],
        regularization=modules["regularization"],
        reference=reference,
        moving=moving,
        include_dense=include_dense,
        n_iterations=n_iterations,
    )
    records = []
    original_adam = modules["registration"].Adam
    modules["registration"].Adam = optimizer_recorder(original_adam, records)
    torch.manual_seed(seed)
    output = modules["registration"].register(
        reference=reference,
        moving=moving,
        parameters=parameters,
        devices=[torch.device("cpu")],
    )
    modules["registration"].Adam = original_adam
    return output, records


def _run_modular(spatial_size, include_dense, seed, n_iterations):
    reference, moving = _make_pair(spatial_size)
    records = []
    original_solver_adam = modular_solver.Adam
    original_metric_adam = modular_metric.Adam
    recording_adam = optimizer_recorder(original_solver_adam, records)
    modular_solver.Adam = recording_adam
    modular_metric.Adam = recording_adam
    torch.manual_seed(seed)
    output, _, _ = register_multires_svf(
        fixed=reference,
        moving=moving,
        solver_cfg=_solver_cfg(include_dense, n_iterations),
        metric=LocorMetric(_metric_cfg()),
        bidirectional_for_symmetric_metrics=False,
        debug_steps=set(),
        devices=[torch.device("cpu")],
    )
    modular_solver.Adam = original_solver_adam
    modular_metric.Adam = original_metric_adam
    return output, records


def _compare_case(report, name, modules, include_dense, n_iterations):
    spatial_size = 16 if include_dense else 10
    seed = 1337
    upstream_output, upstream_optimizers = _run_upstream(
        modules,
        spatial_size,
        include_dense,
        seed,
        n_iterations,
    )
    modular_output, modular_optimizers = _run_modular(
        spatial_size,
        include_dense,
        seed,
        n_iterations,
    )
    compare_optimizer_records(
        report,
        modular_optimizers,
        upstream_optimizers,
        prefix=f"{name}/adam",
        atol=1.0e-4,
        rtol=1.0e-5,
    )
    assert len(modular_output) == len(upstream_output) == 2
    for direction, modular_deformation, upstream_deformation in zip(
        ("fixed_to_moving", "moving_to_fixed"),
        modular_output,
        upstream_output,
    ):
        report.close(
            f"{name}/final_deformation/{direction}",
            _deformation_values(modular_deformation),
            _deformation_values(upstream_deformation),
            atol=2.0e-4,
            rtol=1.0e-5,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--upstream-root",
        type=Path,
        default=Path(__file__).parent / ".upstream" / "locor",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results" / "locor.json",
    )
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument(
        "--case",
        choices=("all", "affine", "affine_dense"),
        default="all",
    )
    args = parser.parse_args()
    commit = checked_out_commit(args.upstream_root, UPSTREAM_COMMIT)
    sys.path.insert(0, str(args.upstream_root / "src"))
    modules = {
        "registration": import_module("locor.registration"),
        "config": import_module("locor.config_parameters"),
        "affine": import_module("locor.affine_transformation"),
        "regularization": import_module("locor.regularization"),
    }
    report = ComparisonReport("LoCoR metric + MultiResSVF solver upstream parity")
    cases = (
        (("affine", False), ("affine_dense", True))
        if args.case == "all"
        else ((args.case, args.case == "affine_dense"),)
    )
    for name, include_dense in cases:
        _compare_case(report, name, modules, include_dense, int(args.iterations))
    report.write(
        args.output,
        {
            "upstream_repository": "https://github.com/honkamj/locor",
            "upstream_commit": commit,
            "device": "cpu",
            "iterations_per_stage": int(args.iterations),
            "cases": [name for name, _ in cases],
        },
    )


if __name__ == "__main__":
    main()
