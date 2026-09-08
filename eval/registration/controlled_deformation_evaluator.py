import logging

import numpy as np
import torch
from scipy.stats import rankdata
from tqdm import tqdm

from monai_npy.backend import ScipyLazyBackend
from eval.registration.controlled_deformation_dataset import (
    build_native_positive_patch_dataset,
)
from eval.registration.controlled_deformation_visualization import (
    save_aggregate_curves,
    save_deformation_montage,
    save_sample_curves,
    save_strength_sequence,
)
from eval.registration.controlled_deformations import (
    AXIS_NAMES,
    axis_index,
    dense_bspline_displacement,
    direction_sign,
    locor_bending_energy,
    materialize_lazy_patch,
    sample_control_point_directions,
    sample_single_control_point_directions,
)
from eval.metrics.factory import build_metric
from eval.registration.mapping_utils import (
    axis_aligned_nifti_affine,
    identity_mapping_filter,
    tensor_to_mapping,
)
from utils.offline_logging import write_csv, write_json


logger = logging.getLogger(__name__)


def _strictly_increasing(values, name):
    values = [float(value) for value in values]
    assert len(values) >= 2, f"{name} needs at least two strengths"
    assert values[0] == 0.0, f"{name} strengths must start at zero"
    assert all(
        current > previous for previous, current in zip(values, values[1:])
    ), f"{name} strengths must be strictly increasing"
    return values


def _score(metric, fixed, moving, spacing_xyz):
    moving_mapping = tensor_to_mapping(
        image=moving,
        mask=None,
        nifti_affine=axis_aligned_nifti_affine(spacing_xyz),
    )
    moving_mapping = metric.preprocess(
        moving_mapping,
        role="moving",
        mapping_filter=identity_mapping_filter,
    )
    loss = metric.loss(fixed=fixed, warped_moving=moving_mapping, cache_key=0)
    return float(loss.detach().cpu().item())


def _curve_summary(rows, monotonic_tolerance):
    rows = sorted(rows, key=lambda row: row["step_index"])
    x_values = np.asarray(
        [row["deformation_strength"] for row in rows],
        dtype=np.float64,
    )
    scores = np.asarray([row["score"] for row in rows], dtype=np.float64)
    assert np.all(np.isfinite(x_values)), (
        f"deformation strengths must be finite, got {x_values.tolist()}"
    )
    assert np.all(np.isfinite(scores)), (
        f"metric scores must be finite, got {scores.tolist()}"
    )
    x_range = float(x_values[-1] - x_values[0])
    assert x_range > 0.0, (
        f"deformation strengths must span a nonzero range, got {x_values.tolist()}"
    )
    normalized_x = (x_values - x_values[0]) / x_range
    centered_x = normalized_x - normalized_x.mean()
    centered_scores = scores - scores.mean()
    normalized_slope = float(
        np.dot(centered_x, centered_scores) / np.dot(centered_x, centered_x)
    )
    slope = normalized_slope / x_range
    predicted = scores.mean() + normalized_slope * centered_x
    score_variance = np.square(scores - scores.mean()).sum()
    residual_variance = np.square(scores - predicted).sum()
    linear_r2 = (
        0.0
        if score_variance == 0.0
        else 1.0 - residual_variance / score_variance
    )
    pearson_r = (
        0.0
        if score_variance == 0.0
        else float(np.corrcoef(x_values, scores)[0, 1])
    )
    strength_ranks = rankdata(x_values)
    score_ranks = rankdata(scores)
    spearman_r = (
        0.0
        if score_variance == 0.0
        else float(np.corrcoef(strength_ranks, score_ranks)[0, 1])
    )
    score_differences = np.diff(scores)
    monotonic_steps = score_differences >= -float(monotonic_tolerance)
    monotonic_step_fraction = float(np.mean(monotonic_steps))
    monotonically_increasing = bool(np.all(monotonic_steps))
    mean_excess_score = float(
        np.trapz(scores - scores[0], x_values)
        / (x_values[-1] - x_values[0])
    )
    return {
        "slope_score_per_strength": slope,
        "linear_r2": float(linear_r2),
        "pearson_r": pearson_r,
        "spearman_r": spearman_r,
        "directed_linearity": float(max(pearson_r, 0.0) ** 2),
        "monotonic_step_fraction": monotonic_step_fraction,
        "monotonically_increasing": monotonically_increasing,
        "endpoint_score_delta": float(scores[-1] - scores[0]),
        "mean_excess_score": mean_excess_score,
    }


def _aggregate_summaries(sample_summaries):
    metric_names = [
        "slope_score_per_strength",
        "linear_r2",
        "pearson_r",
        "spearman_r",
        "directed_linearity",
        "monotonic_step_fraction",
        "endpoint_score_delta",
        "mean_excess_score",
    ]
    results = {}
    for deformation_type in list(
        dict.fromkeys(row["deformation_type"] for row in sample_summaries)
    ):
        deformation_rows = [
            row
            for row in sample_summaries
            if row["deformation_type"] == deformation_type
        ]
        results[deformation_type] = {
            "num_samples": len(deformation_rows),
            "fraction_monotonically_increasing": float(
                np.mean(
                    [
                        row["monotonically_increasing"]
                        for row in deformation_rows
                    ]
                )
            ),
        }
        for metric_name in metric_names:
            values = [row[metric_name] for row in deformation_rows]
            results[deformation_type][f"mean_{metric_name}"] = float(np.mean(values))
            results[deformation_type][f"median_{metric_name}"] = float(
                np.median(values)
            )
    return results


def _evaluate_translation(
    metric,
    fixed,
    baseline_moving,
    moving_volume,
    crop_start,
    patch_size,
    spacing_xyz,
    cfg,
    rng,
):
    offsets = _strictly_increasing(cfg.offsets_voxels, "translation")
    axis = axis_index(cfg.axis, rng)
    sign = direction_sign(cfg.direction, rng)
    rows = []
    moving_patches = []
    for step_index, offset in enumerate(offsets):
        translate_params = [0.0, 0.0, 0.0]
        translate_params[axis] = sign * offset
        deformed_patch = (
            baseline_moving[0].detach().cpu()
            if offset == 0.0
            else materialize_lazy_patch(
                volume=moving_volume,
                crop_start=crop_start,
                patch_size=patch_size,
                deformation_type="translation",
                deformation_parameters=translate_params,
                interpolation_mode=cfg.interpolation_mode,
                padding_mode=cfg.padding_mode,
            )
        )
        deformed = deformed_patch.unsqueeze(0).to(fixed.device)
        score = _score(metric, fixed, deformed, spacing_xyz)
        rows.append(
            {
                "step_index": step_index,
                "deformation_strength": offset,
                "nominal_strength": offset,
                "score": score,
                "axis": AXIS_NAMES[axis],
                "direction_sign": sign,
            }
        )
        moving_patches.append(deformed_patch)
    return rows, moving_patches


def _evaluate_rotation(
    metric,
    fixed,
    baseline_moving,
    moving_volume,
    crop_start,
    patch_size,
    spacing_xyz,
    cfg,
    rng,
):
    angles = _strictly_increasing(cfg.angles_degrees, "rotation")
    axis = axis_index(cfg.axis, rng)
    sign = direction_sign(cfg.direction, rng)
    rows = []
    moving_patches = []
    for step_index, angle in enumerate(angles):
        rotate_params = [0.0, 0.0, 0.0]
        rotate_params[axis] = sign * angle * np.pi / 180.0
        deformed_patch = (
            baseline_moving[0].detach().cpu()
            if angle == 0.0
            else materialize_lazy_patch(
                volume=moving_volume,
                crop_start=crop_start,
                patch_size=patch_size,
                deformation_type="rotation",
                deformation_parameters=rotate_params,
                interpolation_mode=cfg.interpolation_mode,
                padding_mode=cfg.padding_mode,
            )
        )
        deformed = deformed_patch.unsqueeze(0).to(fixed.device)
        score = _score(metric, fixed, deformed, spacing_xyz)
        rows.append(
            {
                "step_index": step_index,
                "deformation_strength": angle,
                "nominal_strength": angle,
                "score": score,
                "axis": AXIS_NAMES[axis],
                "direction_sign": sign,
            }
        )
        moving_patches.append(deformed_patch)
    return rows, moving_patches


def _evaluate_nonlinear_curve(
    metric,
    fixed,
    baseline_moving,
    moving_volume,
    crop_start,
    patch_size,
    spacing_xyz,
    cfg,
    magnitudes,
    directions,
    deformation_type,
):
    unit_displacement = dense_bspline_displacement(
        control_points=directions,
        spatial_shape=patch_size,
        device=fixed.device,
    )
    rows = []
    moving_patches = []
    for step_index, magnitude in enumerate(magnitudes):
        displacement = float(magnitude) * unit_displacement
        control_points = float(magnitude) * directions
        dense_vector_magnitudes = torch.linalg.vector_norm(
            displacement,
            dim=0,
        )
        dense_displacement_rms = float(
            torch.sqrt(torch.square(dense_vector_magnitudes).mean())
            .detach()
            .cpu()
            .item()
        )
        dense_displacement_max = float(
            dense_vector_magnitudes.max().detach().cpu().item()
        )
        deformed_patch = (
            baseline_moving[0].detach().cpu()
            if magnitude == 0.0
            else materialize_lazy_patch(
                volume=moving_volume,
                crop_start=crop_start,
                patch_size=patch_size,
                deformation_type=deformation_type,
                deformation_parameters=control_points,
                interpolation_mode=cfg.interpolation_mode,
                padding_mode=cfg.padding_mode,
            )
        )
        deformed = deformed_patch.unsqueeze(0).to(fixed.device)
        bending_energy = float(
            locor_bending_energy(
                displacement,
                spacing_xyz=spacing_xyz,
            )
            .detach()
            .cpu()
            .item()
        )
        score = _score(metric, fixed, deformed, spacing_xyz)
        rows.append(
            {
                "step_index": step_index,
                "deformation_strength": bending_energy,
                "nominal_strength": magnitude,
                "control_point_magnitude_voxels": magnitude,
                "dense_displacement_rms_voxels": dense_displacement_rms,
                "dense_displacement_max_voxels": dense_displacement_max,
                "score": score,
                "axis": deformation_type,
                "direction_sign": 1.0,
            }
        )
        moving_patches.append(deformed_patch)
    return rows, moving_patches


def _evaluate_nonlinear(
    metric,
    fixed,
    baseline_moving,
    moving_volume,
    crop_start,
    patch_size,
    spacing_xyz,
    cfg,
    rng,
):
    control_grid_shape = tuple(int(v) for v in cfg.control_grid_shape)
    assert len(control_grid_shape) == 3, "nonlinear control grid must be 3d"
    assert all(v >= 4 for v in control_grid_shape), (
        "cubic B-spline interpolation needs at least four control points per axis"
    )
    directions = sample_control_point_directions(control_grid_shape, rng)
    magnitudes = _strictly_increasing(
        cfg.control_point_magnitudes_voxels,
        "nonlinear",
    )
    return _evaluate_nonlinear_curve(
        metric=metric,
        fixed=fixed,
        baseline_moving=baseline_moving,
        moving_volume=moving_volume,
        crop_start=crop_start,
        patch_size=patch_size,
        spacing_xyz=spacing_xyz,
        cfg=cfg,
        magnitudes=magnitudes,
        directions=directions,
        deformation_type="nonlinear",
    )


def _evaluate_nonlinear_single(
    metric,
    fixed,
    baseline_moving,
    moving_volume,
    crop_start,
    patch_size,
    spacing_xyz,
    cfg,
    rng,
):
    directions = sample_single_control_point_directions(rng)
    magnitudes = _strictly_increasing(
        cfg.midpoint_offset_magnitudes_voxels,
        "nonlinear_single",
    )
    return _evaluate_nonlinear_curve(
        metric=metric,
        fixed=fixed,
        baseline_moving=baseline_moving,
        moving_volume=moving_volume,
        crop_start=crop_start,
        patch_size=patch_size,
        spacing_xyz=spacing_xyz,
        cfg=cfg,
        magnitudes=magnitudes,
        directions=directions,
        deformation_type="nonlinear_single",
    )


def _enabled_evaluators(controlled_cfg):
    evaluators = []
    deformation_cfg = controlled_cfg.deformations
    if deformation_cfg.translation.enabled:
        evaluators.append(
            ("translation", _evaluate_translation, deformation_cfg.translation)
        )
    if deformation_cfg.rotation.enabled:
        evaluators.append(("rotation", _evaluate_rotation, deformation_cfg.rotation))
    if deformation_cfg.nonlinear.enabled:
        evaluators.append(
            ("nonlinear", _evaluate_nonlinear, deformation_cfg.nonlinear)
        )
    if deformation_cfg.nonlinear_single.enabled:
        evaluators.append(
            (
                "nonlinear_single",
                _evaluate_nonlinear_single,
                deformation_cfg.nonlinear_single,
            )
        )
    assert evaluators, "at least one controlled deformation type must be enabled"
    return evaluators


def evaluate_controlled_deformations(
    dataset,
    controlled_cfg,
    seed,
    device,
    model,
    output_dir,
):
    """score reusable positive-pair deformation curves and write local artifacts."""
    model_training = None if model is None else model.training
    metric = build_metric(controlled_cfg.metric, model=model)
    assert metric.name != "locor", (
        "LoCoR learns its metric inside a registration solve and cannot score "
        "standalone patch pairs; select ssd or deepmi"
    )
    evaluators = _enabled_evaluators(controlled_cfg)
    device = torch.device(device)
    point_rows = []
    sample_summaries = []
    max_visualized_samples = int(controlled_cfg.visualization.max_samples)

    for sample_index in tqdm(
        range(len(dataset)),
        desc="controlled deformation samples",
        leave=True,
    ):
        with ScipyLazyBackend(resolve_io=controlled_cfg.lazy_backend.resolve_io):
            sample = dataset[sample_index]
            fixed_patch = materialize_lazy_patch(
                volume=sample["fixed_volume"],
                crop_start=sample["patch_start_xyz"],
                patch_size=sample["patch_size_xyz"],
                deformation_type="identity",
                deformation_parameters=None,
                interpolation_mode="bilinear",
                padding_mode="border",
            )
            moving_patch = materialize_lazy_patch(
                volume=sample["moving_volume"],
                crop_start=sample["patch_start_xyz"],
                patch_size=sample["patch_size_xyz"],
                deformation_type="identity",
                deformation_parameters=None,
                interpolation_mode="bilinear",
                padding_mode="border",
            )
            fixed = fixed_patch.unsqueeze(0).to(device)
            baseline_moving = moving_patch.unsqueeze(0).to(device)
            fixed = metric.preprocess(
                tensor_to_mapping(
                    image=fixed,
                    mask=None,
                    nifti_affine=axis_aligned_nifti_affine(
                        sample["spacing_xyz"]
                    ),
                ),
                role="fixed",
                mapping_filter=identity_mapping_filter,
            )
            initial_moving = metric.preprocess(
                tensor_to_mapping(
                    image=baseline_moving,
                    mask=None,
                    nifti_affine=axis_aligned_nifti_affine(
                        sample["spacing_xyz"]
                    ),
                ),
                role="moving",
                mapping_filter=identity_mapping_filter,
            )
            metric.initialize_pair(fixed=fixed, moving=initial_moving)
            metric.initialize_fixed_cache(fixed)
            sample_rows = []
            deformation_sequences = {}
            for deformation_index, (
                deformation_type,
                evaluator,
                deformation_cfg,
            ) in enumerate(evaluators):
                rng = np.random.default_rng(
                    int(seed) + 100_000 * (sample_index + 1) + deformation_index
                )
                curve_rows, moving_patches = evaluator(
                    metric=metric,
                    fixed=fixed,
                    baseline_moving=baseline_moving,
                    moving_volume=sample["moving_volume"],
                    crop_start=sample["patch_start_xyz"],
                    patch_size=sample["patch_size_xyz"],
                    spacing_xyz=sample["spacing_xyz"],
                    cfg=deformation_cfg,
                    rng=rng,
                )
                for row in curve_rows:
                    row.update(
                        {
                            "sample_id": sample["sample_id"],
                            "orig_id": sample["orig_id"],
                            "category": sample["category"],
                            "variant": sample["variant"],
                            "modality_c1": sample["modality_c1"],
                            "modality_c2": sample["modality_c2"],
                            "patch_foreground_fraction": sample[
                                "patch_foreground_fraction"
                            ],
                            "deformation_type": deformation_type,
                            "metric": metric.name,
                        }
                    )
                point_rows.extend(curve_rows)
                sample_rows.extend(curve_rows)
                curve_summary = _curve_summary(
                    curve_rows,
                    monotonic_tolerance=controlled_cfg.quantification.monotonic_tolerance,
                )
                sample_summaries.append(
                    {
                        "sample_id": sample["sample_id"],
                        "orig_id": sample["orig_id"],
                        "deformation_type": deformation_type,
                        "metric": metric.name,
                        "patch_foreground_fraction": sample[
                            "patch_foreground_fraction"
                        ],
                        **curve_summary,
                    }
                )
                deformation_sequences[deformation_type] = moving_patches

            if output_dir is not None and sample_index < max_visualized_samples:
                sample_dir = output_dir / "visualizations" / sample["sample_id"]
                save_sample_curves(
                    sample_dir / "response_curves.png",
                    rows=sample_rows,
                    sample_id=sample["sample_id"],
                )
                strongest_deformations = {
                    deformation_type: moving_patches[-1]
                    for deformation_type, moving_patches in deformation_sequences.items()
                }
                save_deformation_montage(
                    sample_dir / "deformation_montage.png",
                    sample={"fixed": fixed_patch, "moving": moving_patch},
                    strongest_deformations=strongest_deformations,
                )
                for deformation_type, moving_patches in deformation_sequences.items():
                    deformation_rows = [
                        row
                        for row in sample_rows
                        if row["deformation_type"] == deformation_type
                    ]
                    save_strength_sequence(
                        sample_dir / f"{deformation_type}_strengths.png",
                        fixed=fixed_patch,
                        deformation_type=deformation_type,
                        rows=deformation_rows,
                        moving_patches=moving_patches,
                    )
                write_json(
                    sample_dir / "sample.json",
                    {
                        key: value
                        for key, value in sample.items()
                        if key not in ("fixed_volume", "moving_volume")
                    },
                )

    aggregate = _aggregate_summaries(sample_summaries)
    results = {
        "metric": metric.name,
        "score_semantics": "loss_lower_is_better",
        "num_samples": len(dataset),
        "mean_patch_foreground_fraction": float(
            np.mean(
                [
                    row["patch_foreground_fraction"]
                    for row in sample_summaries
                ]
            )
        ),
        "deformations": aggregate,
    }
    logger.info(
        f"Controlled deformation summary metric={metric.name} "
        f"samples={len(dataset)} "
        f"directed_linearity="
        f"{ {name: values['mean_directed_linearity'] for name, values in aggregate.items()} }"
    )
    if output_dir is not None:
        write_json(output_dir / "results.json", results)
        write_csv(
            output_dir / "points.csv",
            point_rows,
            columns=list(
                dict.fromkeys(
                    key for row in point_rows for key in row
                )
            ),
        )
        write_csv(
            output_dir / "sample_summaries.csv",
            sample_summaries,
            columns=list(
                dict.fromkeys(
                    key for row in sample_summaries for key in row
                )
            ),
        )
        save_aggregate_curves(
            output_dir / "aggregate_response_curves.png",
            rows=point_rows,
        )
    if model is not None:
        model.train(model_training)
    return results


def run_controlled_deformation_eval(
    controlled_cfg,
    data_cfg,
    seed,
    device,
    model,
    output_dir,
):
    """build the native validation patches and run the reusable evaluator."""
    dataset = build_native_positive_patch_dataset(
        data_cfg=data_cfg,
        selection_cfg=controlled_cfg.dataset,
        seed=seed,
    )
    with torch.inference_mode():
        return evaluate_controlled_deformations(
            dataset=dataset,
            controlled_cfg=controlled_cfg,
            seed=seed,
            device=device,
            model=model,
            output_dir=output_dir,
        )
