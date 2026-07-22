import logging
from statistics import median
from time import perf_counter

import torch
from tqdm import tqdm

from data.registration import ensure_registration_dataset
from eval.registration.datasets import RegistrationManifestDataset
from eval.registration.metrics import build_metric
from eval.registration.solvers import build_solver
from data.registration_transforms import transform_points, tre_mm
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


def evaluate_solution(sample, affine):
    if "estimated_landmarks" in sample:
        estimated = sample["estimated_landmarks"]
    else:
        estimated = transform_points(sample["reference_landmarks"], affine)
    target = sample["target_landmarks"]
    tre = tre_mm(
        estimated_points=estimated,
        target_points=target,
        spacing_xyz=sample["spacing_xyz"],
        spatial_size=sample["fixed"].shape[2:],
    )
    return {
        "tre_mean_mm": float(tre.mean().item()),
        "tre_median_mm": float(tre.median().item()),
        "n_landmarks": int(tre.numel()),
    }


def _aggregate(rows):
    assert len(rows) > 0, "registration eval needs at least one sample"
    registration_runtimes = [row["registration_runtime_seconds"] for row in rows]
    results = {
        "num_samples": len(rows),
        "initial_tre_mean_mm": sum(row["initial_tre_mean_mm"] for row in rows)
        / len(rows),
        "initial_tre_median_mm": sum(row["initial_tre_median_mm"] for row in rows)
        / len(rows),
        "tre_mean_mm": sum(row["tre_mean_mm"] for row in rows) / len(rows),
        "tre_median_mm": sum(row["tre_median_mm"] for row in rows) / len(rows),
        "tre_mean_improvement_mm": sum(row["tre_mean_improvement_mm"] for row in rows)
        / len(rows),
        "tre_median_improvement_mm": sum(
            row["tre_median_improvement_mm"] for row in rows
        )
        / len(rows),
        "registration_runtime_mean_seconds": sum(registration_runtimes) / len(rows),
        "registration_runtime_median_seconds": median(registration_runtimes),
        "registration_runtime_total_seconds": sum(registration_runtimes),
    }
    patch_counts = [row["mean_original_resolution_patch_count"] for row in rows]
    results["macro_mean_original_resolution_patch_count"] = sum(
        patch_counts
    ) / len(patch_counts)
    return results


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
    dataset_path = ensure_registration_dataset(
        data_cfg,
        seed=seed,
        split=registration_cfg.dataset.split,
    )
    dataset = RegistrationManifestDataset(dataset_path, registration_cfg.dataset)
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
        logger.info(
            f"Registration loss sample={sample['sample_id']} "
            f"progress={sample_index + 1}/{len(dataset)} "
            f"metric={metric.name} solver={solver.name} "
            f"unregistered={history[0]['loss']:.6f} final={history[-1]['loss']:.6f} "
            f"runtime_seconds={registration_runtime_seconds:.3f} "
            f"mean_original_resolution_patch_count="
            f"{solution['mean_original_resolution_patch_count']:.3f}"
        )
        metric_sample = dict(sample)
        if "estimated_landmarks" in solution:
            metric_sample["estimated_landmarks"] = solution["estimated_landmarks"]
        initial_metrics = evaluate_solution(
            sample=sample,
            affine=sample["initial_affine"],
        )
        metrics = evaluate_solution(sample=metric_sample, affine=solution["affine"])
        row = {
            "sample_id": sample["sample_id"],
            "orig_id": sample["orig_id"],
            "category": sample["category"],
            "transform_type": sample["transform_type"],
            "metric": metric.name,
            "solver": solver.name,
            "registration_runtime_seconds": registration_runtime_seconds,
            "initial_tre_mean_mm": initial_metrics["tre_mean_mm"],
            "initial_tre_median_mm": initial_metrics["tre_median_mm"],
            **metrics,
            "tre_mean_improvement_mm": initial_metrics["tre_mean_mm"]
            - metrics["tre_mean_mm"],
            "tre_median_improvement_mm": initial_metrics["tre_median_mm"]
            - metrics["tre_median_mm"],
            "final_loss": solution["history"][-1]["loss"],
            "mean_original_resolution_patch_count": solution[
                "mean_original_resolution_patch_count"
            ],
        }
        rows.append(row)
        if local_dir is not None:
            write_json(local_dir / "metrics" / f"{sample_id}.json", row)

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

    results = _aggregate(rows)
    logger.info(
        f"Registration summary samples={results['num_samples']} "
        f"tre_mean_mm={results['tre_mean_mm']:.6f} "
        f"runtime_mean_seconds={results['registration_runtime_mean_seconds']:.3f} "
        f"macro_mean_original_resolution_patch_count="
        f"{results['macro_mean_original_resolution_patch_count']:.3f}"
    )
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
