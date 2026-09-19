import logging
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from eval.registration.datasets import RegistrationDataset
from eval.registration.evaluations import (
    aggregate_identity_metric,
    aggregate_registration_metrics,
    evaluate_registration,
    missing_registration_annotations,
    registration_curve_metric,
)
from eval.registration.exports import export_registration_solution
from eval.metrics.factory import build_metric
from eval.registration.solvers.factory import build_solver, validate_solver_metric
from eval.registration.slicer_export import export_slicer_project
from eval.registration.visualization import (
    save_loss_curve,
    save_registration_slice,
    save_step_slices,
    should_log_sample,
)
from utils.offline_logging import write_csv, write_json

logger = logging.getLogger(__name__)


def _validate_history(history):
    assert len(history) > 0, "registration solvers must return a non-empty history"
    for row in history:
        assert "step" in row, "registration history rows must include step"
        assert "stage" in row, "registration history rows must include stage"
        assert "stage_step" in row, (
            "registration history rows must include stage_step"
        )
        assert "loss" in row, "registration history rows must include loss"


def _validate_debug_warped(debug_warped):
    for row in debug_warped:
        assert "step" in row, "registration debug rows must include step"
        assert "warped_moving" in row, "registration debug rows must include warped_moving"
        assert "displacement" in row, (
            "registration debug rows must include displacement for metric evaluation"
        )
        assert isinstance(row["displacement"], torch.Tensor), (
            "registration debug displacement must be a tensor"
        )


def _validate_displacement(displacement, fixed_spatial_size):
    assert isinstance(displacement, torch.Tensor), (
        "registration displacement must be a tensor"
    )
    assert displacement.dtype == torch.float32, (
        "registration displacement must use float32"
    )
    assert displacement.device.type == "cpu", (
        "registration displacement must be on CPU"
    )
    assert displacement.ndim == 4 and displacement.shape[0] == 3, (
        "registration displacement must be shaped (3,x,y,z)"
    )
    expected_shape = (3, *(int(value) for value in fixed_spatial_size))
    assert tuple(displacement.shape) == expected_shape, (
        f"registration displacement shape must match the fixed image: "
        f"expected={expected_shape}, actual={tuple(displacement.shape)}"
    )


def _aggregate_runtime(rows):
    assert len(rows) > 0, "registration eval needs at least one sample"
    registration_runtimes = [row["registration_runtime_seconds"] for row in rows]
    return {
        "num_samples": len(rows),
        "registration_runtime_mean_seconds": float(np.mean(registration_runtimes)),
        "registration_runtime_std_seconds": float(np.std(registration_runtimes)),
        "registration_runtime_median_seconds": float(np.median(registration_runtimes)),
        "registration_runtime_total_seconds": sum(registration_runtimes),
    }


def _evaluate_registration_metrics(evaluation_cfg, sample, displacement):
    missing_annotations = missing_registration_annotations(
        evaluation_format=evaluation_cfg.format,
        sample=sample,
    )
    if len(missing_annotations) > 0:
        assert evaluation_cfg.skip_missing_annotations, (
            f"registration evaluation is missing required annotations: "
            f"format={evaluation_cfg.format}, "
            f"sample_id={sample['sample_id']}, "
            f"missing={missing_annotations}"
        )
        logger.info(
            f"Skipping local registration metrics sample={sample['sample_id']} "
            f"format={evaluation_cfg.format} "
            f"missing_annotations={missing_annotations}"
        )
        return {
            "local_metrics_computed": False,
            "missing_evaluation_annotations": missing_annotations,
        }
    return {
        "local_metrics_computed": True,
        "missing_evaluation_annotations": [],
        **evaluate_registration(
            evaluation_format=evaluation_cfg.format,
            sample=sample,
            displacement=displacement,
        ),
    }


def _write_debug_metrics(
    visualization_dir,
    registration_cfg,
    sample,
    metric_name,
    solver_name,
    history,
    debug_warped,
):
    """evaluate and write one metric sidecar for every rendered optimizer state."""
    history_by_step = {int(row["step"]): row for row in history}
    assert len(history_by_step) == len(history), (
        "registration history steps must be unique"
    )
    rows = []
    for snapshot in debug_warped:
        step = int(snapshot["step"])
        assert step in history_by_step, (
            f"registration debug step is missing from history: step={step}"
        )
        history_row = history_by_step[step]
        row = {
            "sample_id": sample["sample_id"],
            "step": step,
            "stage": history_row["stage"],
            "stage_step": history_row["stage_step"],
            "metric": metric_name,
            "solver": solver_name,
        }
        row.update(
            _evaluate_registration_metrics(
                evaluation_cfg=registration_cfg.evaluation,
                sample=sample,
                displacement=snapshot["displacement"],
            )
        )
        rows.append(row)
        write_json(
            visualization_dir
            / "optimization_steps"
            / f"step_{step:04d}_metrics.json",
            row,
        )
    return rows


def _maybe_synchronize_registration_device(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _maybe_prepare_registration_model(model):
    if model is None:
        return None
    state = {
        "training": model.training,
        "requires_grad": [parameter.requires_grad for parameter in model.parameters()],
    }
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return state


def _maybe_restore_registration_model(model, state):
    if model is None:
        return
    for parameter, requires_grad in zip(model.parameters(), state["requires_grad"]):
        parameter.requires_grad_(requires_grad)
    model.train(state["training"])


def _run_registration_eval(
    registration_cfg,
    data_cfg,
    seed,
    device,
    model,
    output_dir,
):
    validate_solver_metric(registration_cfg)
    dataset = RegistrationDataset(
        data_cfg=data_cfg,
        selection_cfg=registration_cfg.dataset,
        seed=seed,
    )
    model_state = _maybe_prepare_registration_model(model)
    metric = (
        None if registration_cfg.metric is None
        else build_metric(registration_cfg.metric, model=model)
    )
    metric_name = None if metric is None else metric.name
    solver = build_solver(
        registration_cfg=registration_cfg,
        device=device,
        model=model,
    )
    local_dir = output_dir

    rows = []
    for sample_index in tqdm(range(len(dataset)), desc="registration samples", leave=True):
        sample = dataset[sample_index]
        sample_id = str(sample["sample_id"])
        visualize_sample = local_dir is not None and should_log_sample(
            registration_cfg,
            sample_index,
        )
        visualization_dir = (
            local_dir / "visualizations" / sample_id if visualize_sample else None
        )
        logger.info(
            f"Registering sample={sample['sample_id']} metric={metric_name} solver={solver.name}"
        )
        _maybe_synchronize_registration_device(device)
        registration_start = perf_counter()
        solution = solver.register(
            metric=metric,
            sample=sample,
            sample_dir=visualization_dir,
        )
        _maybe_synchronize_registration_device(device)
        registration_runtime_seconds = perf_counter() - registration_start
        history = solution["history"]
        debug_warped = solution["debug_warped"]
        _validate_history(history)
        _validate_debug_warped(debug_warped)
        _validate_displacement(
            solution["displacement"],
            sample["fixed"].shape[2:],
        )
        for snapshot in debug_warped:
            _validate_displacement(
                snapshot["displacement"],
                sample["fixed"].shape[2:],
            )
        logger.info(
            f"Registration loss sample={sample['sample_id']} "
            f"progress={sample_index + 1}/{len(dataset)} "
            f"metric={metric_name} solver={solver.name} "
            f"unregistered={history[0]['loss']} final={history[-1]['loss']} "
            f"runtime_seconds={registration_runtime_seconds:.3f}"
        )
        row = {
            "sample_id": sample["sample_id"],
            "orig_id": sample["orig_id"],
            "category": sample["category"],
            "transform_type": sample["transform_type"],
            "metric": metric_name,
            "solver": solver.name,
            "registration_runtime_seconds": registration_runtime_seconds,
            "final_loss": solution["history"][-1]["loss"],
        }
        row.update(
            _evaluate_registration_metrics(
                evaluation_cfg=registration_cfg.evaluation,
                sample=sample,
                displacement=solution["displacement"],
            )
        )
        if row["local_metrics_computed"]:
            curve_metric = registration_curve_metric(registration_cfg.evaluation.format)
            identity_metrics = evaluate_registration(
                evaluation_format=registration_cfg.evaluation.format,
                sample=sample,
                displacement=torch.zeros_like(solution["displacement"]),
            )
            row[f"identity_{curve_metric}"] = identity_metrics[curve_metric]
        rows.append(row)
        if local_dir is not None:
            write_json(local_dir / "metrics" / f"{sample_id}.json", row)
            export_registration_solution(
                exports_cfg=registration_cfg.exports,
                artifact_dir=local_dir,
                sample=sample,
                solution=solution,
            )

        if visualization_dir is not None:
            write_json(visualization_dir / "metrics.json", row)
            save_registration_slice(
                visualization_dir / "registration_slices.png",
                sample=sample,
                warped_moving=solution["warped_moving"],
                displacement=solution["displacement"],
            )
            save_step_slices(
                sample_dir=visualization_dir,
                sample=sample,
                debug_warped=debug_warped,
            )
            debug_metrics = _write_debug_metrics(
                visualization_dir=visualization_dir,
                registration_cfg=registration_cfg,
                sample=sample,
                metric_name=metric_name,
                solver_name=solver.name,
                history=history,
                debug_warped=debug_warped,
            )
            export_slicer_project(
                visualization_dir=visualization_dir,
                sample=sample,
                solution=solution,
                history=history,
                debug_warped=debug_warped,
                debug_metrics=debug_metrics,
                final_metrics=row,
                evaluation_format=registration_cfg.evaluation.format,
                slicer_cfg=registration_cfg.visualization.slicer,
            )
            save_loss_curve(
                visualization_dir / "loss_perf_curve.png",
                history=solution["history"],
                debug_metrics=debug_metrics,
                curve_metric=registration_curve_metric(
                    registration_cfg.evaluation.format
                ),
            )
            write_json(visualization_dir / "history.json", solution["history"])

    evaluated_rows = [
        row for row in rows
        if row["local_metrics_computed"]
    ]
    results = {
        **_aggregate_runtime(rows),
        "num_local_metric_samples": len(evaluated_rows),
        "num_skipped_local_metric_samples": len(rows) - len(evaluated_rows),
    }
    if len(evaluated_rows) > 0:
        results.update(
            aggregate_registration_metrics(
                evaluation_format=registration_cfg.evaluation.format,
                rows=evaluated_rows,
            )
        )
        results.update(
            aggregate_identity_metric(
                evaluation_format=registration_cfg.evaluation.format,
                rows=evaluated_rows,
            )
        )
    logger.info(f"Registration summary: {results}")
    if local_dir is not None:
        write_json(local_dir / "results.json", results)
        write_json(
            local_dir / "scalars.json",
            {f"eval_registration/{k}": v for k, v in results.items()},
        )
        columns = list(
            dict.fromkeys(
                key
                for row in rows
                for key in row
            )
        )
        write_csv(local_dir / "sample_metrics.csv", rows, columns=columns)
    _maybe_restore_registration_model(model, model_state)
    return results


def run_registration_eval(
    registration_cfg,
    data_cfg,
    seed,
    device,
    model,
    output_dir,
):
    """run one registration benchmark from an explicit reusable config subtree."""
    with torch.inference_mode(False), torch.enable_grad():
        return _run_registration_eval(
            registration_cfg=registration_cfg,
            data_cfg=data_cfg,
            seed=seed,
            device=device,
            model=model,
            output_dir=output_dir,
        )
