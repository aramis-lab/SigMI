import logging

from tqdm import tqdm

from eval.registration.datasets import RegistrationManifestDataset
from eval.registration.metrics import build_metric
from eval.registration.solvers import build_solver
from eval.registration.transforms import transform_points, tre_mm
from eval.registration.visualization import (
    save_loss_curve,
    save_registration_slice,
    save_step_slices,
    should_log_sample,
)
from utils.offline_logging import write_csv, write_json

logger = logging.getLogger(__name__)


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
        "tre30": float((tre < 30.0).float().mean().item()),
        "n_landmarks": int(tre.numel()),
    }


def _aggregate(rows):
    assert len(rows) > 0, "registration eval needs at least one sample"
    return {
        "num_samples": len(rows),
        "tre_mean_mm": sum(row["tre_mean_mm"] for row in rows) / len(rows),
        "tre_median_mm": sum(row["tre_median_mm"] for row in rows) / len(rows),
        "tre30": sum(row["tre30"] for row in rows) / len(rows),
    }


def run_registration_eval(cfg, model, output_dir):
    dataset = RegistrationManifestDataset(cfg)
    metric = build_metric(cfg, model=model)
    solver = build_solver(cfg)
    local_dir = (
        output_dir / cfg.local_logging.registration.dir
        if cfg.local_logging.registration.enabled
        else None
    )

    rows = []
    for sample_index in tqdm(range(len(dataset)), desc="registration samples", leave=True):
        sample = dataset[sample_index]
        sample_dir = local_dir / "samples" / str(sample["sample_id"]) if local_dir else None
        logger.info(
            f"Registering sample={sample['sample_id']} metric={metric.name} solver={solver.name}"
        )
        solution = solver.register(
            cfg=cfg,
            metric=metric,
            sample=sample,
            sample_dir=sample_dir,
        )
        metric_sample = dict(sample)
        if "estimated_landmarks" in solution:
            metric_sample["estimated_landmarks"] = solution["estimated_landmarks"]
        metrics = evaluate_solution(sample=metric_sample, affine=solution["affine"])
        row = {
            "sample_id": sample["sample_id"],
            "orig_id": sample["orig_id"],
            "category": sample["category"],
            "transform_type": sample["transform_type"],
            "metric": metric.name,
            "solver": solver.name,
            **metrics,
            "final_loss": solution["history"][-1]["loss"],
        }
        rows.append(row)

        if local_dir is not None and should_log_sample(cfg, sample_index):
            save_registration_slice(
                sample_dir / "registration_slices.png",
                sample=sample,
                warped_moving=solution["warped_moving"],
            )
            save_loss_curve(sample_dir / "loss_curve.png", solution["history"])
            save_step_slices(
                sample_dir=sample_dir,
                sample=sample,
                debug_warped=solution.get("debug_warped", []),
            )
            write_json(sample_dir / "history.json", solution["history"])
            write_json(sample_dir / "metrics.json", row)

    results = _aggregate(rows)
    if local_dir is not None:
        write_json(local_dir / "results.json", results)
        write_json(
            local_dir / "scalars.json",
            {f"eval_registration/{k}": v for k, v in results.items()},
        )
        write_csv(local_dir / "sample_metrics.csv", rows, columns=list(rows[0].keys()))
    return results
