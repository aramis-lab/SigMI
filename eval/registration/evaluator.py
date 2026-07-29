import logging
from statistics import median
from time import perf_counter

import torch
from tqdm import tqdm

from eval.registration.datasets import RegistrationDataset
from eval.registration.evaluations import (
    aggregate_registration_metrics,
    evaluate_registration,
)
from eval.registration.exports import export_registration_solution
from eval.registration.metrics import build_metric
from eval.registration.solvers import build_solver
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
        assert "loss" in row, "registration history rows must include loss"


def _validate_debug_warped(debug_warped):
    for row in debug_warped:
        assert "step" in row, "registration debug rows must include step"
        assert "warped_moving" in row, "registration debug rows must include warped_moving"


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
    expected_shape = (
        3,
        int(fixed_spatial_size[2]),
        int(fixed_spatial_size[1]),
        int(fixed_spatial_size[0]),
    )
    assert tuple(displacement.shape) == expected_shape, (
        f"registration displacement shape must match the fixed image: "
        f"expected={expected_shape}, actual={tuple(displacement.shape)}"
    )


def _aggregate_runtime(rows):
    assert len(rows) > 0, "registration eval needs at least one sample"
    registration_runtimes = [row["registration_runtime_seconds"] for row in rows]
    patch_counts = [row["mean_original_resolution_patch_count"] for row in rows]
    return {
        "num_samples": len(rows),
        "registration_runtime_mean_seconds": sum(registration_runtimes) / len(rows),
        "registration_runtime_median_seconds": median(registration_runtimes),
        "registration_runtime_total_seconds": sum(registration_runtimes),
        "macro_mean_original_resolution_patch_count": (
            sum(patch_counts) / len(patch_counts)
        ),
    }


def _synchronize_registration_device(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _prepare_registration_model(model):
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


def _restore_registration_model(model, state):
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
    dataset = RegistrationDataset(
        data_cfg=data_cfg,
        selection_cfg=registration_cfg.dataset,
        seed=seed,
    )
    model_state = _prepare_registration_model(model)
    metric = build_metric(registration_cfg.metric, model=model)
    solver = build_solver(registration_cfg=registration_cfg, device=device)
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
            f"Registering sample={sample['sample_id']} metric={metric.name} solver={solver.name}"
        )
        _synchronize_registration_device(device)
        registration_start = perf_counter()
        solution = solver.register(
            metric=metric,
            sample=sample,
            sample_dir=visualization_dir,
        )
        _synchronize_registration_device(device)
        registration_runtime_seconds = perf_counter() - registration_start
        history = solution["history"]
        debug_warped = solution["debug_warped"]
        _validate_history(history)
        _validate_debug_warped(debug_warped)
        _validate_displacement(
            solution["displacement"],
            sample["fixed"].shape[2:],
        )
        logger.info(
            f"Registration loss sample={sample['sample_id']} "
            f"progress={sample_index + 1}/{len(dataset)} "
            f"metric={metric.name} solver={solver.name} "
            f"unregistered={history[0]['loss']:.6f} final={history[-1]['loss']:.6f} "
            f"runtime_seconds={registration_runtime_seconds:.3f} "
            f"mean_original_resolution_patch_count="
            f"{solution['mean_original_resolution_patch_count']:.3f}"
        )
        row = {
            "sample_id": sample["sample_id"],
            "orig_id": sample["orig_id"],
            "category": sample["category"],
            "transform_type": sample["transform_type"],
            "metric": metric.name,
            "solver": solver.name,
            "registration_runtime_seconds": registration_runtime_seconds,
            "final_loss": solution["history"][-1]["loss"],
            "mean_original_resolution_patch_count": solution[
                "mean_original_resolution_patch_count"
            ],
        }
        row.update(
            evaluate_registration(
                evaluation_format=registration_cfg.evaluation.format,
                sample=sample,
                displacement=solution["displacement"],
            )
        )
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
            )
            save_loss_curve(
                visualization_dir / "loss_curve.png",
                solution["history"],
            )
            save_step_slices(
                sample_dir=visualization_dir,
                sample=sample,
                debug_warped=debug_warped,
            )
            write_json(visualization_dir / "history.json", solution["history"])

    results = {
        **_aggregate_runtime(rows),
        **aggregate_registration_metrics(
            evaluation_format=registration_cfg.evaluation.format,
            rows=rows,
        ),
    }
    logger.info(f"Registration summary: {results}")
    if local_dir is not None:
        write_json(local_dir / "results.json", results)
        write_json(
            local_dir / "scalars.json",
            {f"eval_registration/{k}": v for k, v in results.items()},
        )
        write_csv(local_dir / "sample_metrics.csv", rows, columns=list(rows[0].keys()))
    _restore_registration_model(model, model_state)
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
