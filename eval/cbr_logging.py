import logging
from pathlib import Path

import matplotlib.pyplot as plt
import wandb
from tabulate import tabulate

from train.log import _build_pair_figure
from utils.offline_logging import save_figure, write_csv, write_json


logger = logging.getLogger(__name__)


def _first_patch_indices(dataset):
    seen_orig_ids = set()
    indices = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        orig_id = str(sample["orig_id"])
        if orig_id in seen_orig_ids:
            continue
        seen_orig_ids.add(orig_id)
        indices.append(idx)
    return indices


def _limit_indices(indices, max_samples):
    if max_samples is None:
        return indices
    return indices[:max_samples]


def _local_table_dir(local_dir, table_key):
    key_parts = table_key.split("/")
    assert key_parts[0] == "eval_cbr", "CBR table keys should start with eval_cbr"
    assert len(key_parts) == 3, "CBR table keys should be eval_cbr/spacing/table"
    return Path(local_dir) / key_parts[1] / key_parts[2]


def log_query_table(
    wandb_run,
    table_key: str,
    per_query_12,
    per_query_21,
    dataset,
    sample_indices,
    local_dir,
):
    columns = [
        "query_index",
        "sample_id",
        "orig_id",
        "category",
        "patch_id",
        "positive_rank_c1_to_c2",
        "positive_rank_c2_to_c1",
        "pred_p_paired_gt",
        "visualization",
    ]
    per_query_12_by_index = {int(row["query_index"]): row for row in per_query_12}
    per_query_21_by_index = {int(row["query_index"]): row for row in per_query_21}

    table = wandb.Table(columns=columns)
    local_rows = []
    local_table_dir = None
    if local_dir is not None:
        local_table_dir = _local_table_dir(local_dir, table_key)
    for query_idx in sample_indices:
        row_12 = per_query_12_by_index[query_idx]
        row_21 = per_query_21_by_index[query_idx]
        meta = dataset[query_idx]

        fig = _build_pair_figure(
            meta["c1"],
            meta["c2"],
            example_idx=query_idx,
        )
        image = wandb.Image(fig)
        local_image_path = None
        if local_table_dir is not None:
            local_image_path = (
                local_table_dir / "images" / f"query_{query_idx:06d}.png"
            )
            save_figure(fig, local_image_path)
        plt.close(fig)

        table_row = [
            int(query_idx),
            int(meta["id"]),
            str(meta["orig_id"]),
            str(meta["category"]),
            int(meta["patch_id"]),
            int(row_12["positive_rank"]),
            int(row_21["positive_rank"]),
            float(row_12["pred_p_paired"]),
            image,
        ]
        table.add_data(*table_row)
        local_row = table_row.copy()
        local_row[columns.index("visualization")] = (
            str(local_image_path.relative_to(local_table_dir))
            if local_image_path is not None
            else None
        )
        local_rows.append(local_row)

    wandb_run.log({table_key: table})
    if local_table_dir is not None:
        write_csv(local_table_dir / "table.csv", local_rows, columns)


def log_pair_table(
    wandb_run,
    table_key: str,
    ranked_indices,
    score_matrix,
    dataset,
    query_key: str,
    cand_key: str,
    direction: str,
    sample_indices,
    allowed_candidate_indices,
    local_dir,
):
    columns = [
        "direction",
        "query_index",
        "query_orig_id",
        "query_patch_id",
        "rank",
        "candidate_index",
        "candidate_orig_id",
        "candidate_patch_id",
        "score",
        "is_positive_match",
        "gt_candidate_index",
        "gt_candidate_orig_id",
        "gt_candidate_patch_id",
        "gt_score",
        "retrieved_visualization",
        "gt_visualization",
    ]
    table = wandb.Table(columns=columns)
    local_rows = []
    local_table_dir = None
    if local_dir is not None:
        local_table_dir = _local_table_dir(local_dir, table_key)

    for query_idx in sample_indices:
        query_sample = dataset[query_idx]
        rank_pos = 0
        selected_cand_idx = None
        for cand_idx_t in ranked_indices[query_idx]:
            cand_idx = int(cand_idx_t.item())
            if cand_idx not in allowed_candidate_indices:
                continue
            rank_pos += 1
            selected_cand_idx = cand_idx
            break

        if selected_cand_idx is None:
            continue

        cand_sample = dataset[selected_cand_idx]
        score = float(score_matrix[query_idx, selected_cand_idx].item())
        gt_sample = dataset[query_idx]
        gt_score = float(score_matrix[query_idx, query_idx].item())

        retrieved_fig = _build_pair_figure(
            query_sample[query_key],
            cand_sample[cand_key],
            example_idx=query_idx,
        )
        gt_fig = _build_pair_figure(
            query_sample[query_key],
            gt_sample[cand_key],
            example_idx=query_idx,
        )
        retrieved_image = wandb.Image(retrieved_fig)
        gt_image = wandb.Image(gt_fig)
        local_retrieved_image_path = None
        local_gt_image_path = None
        if local_table_dir is not None:
            local_retrieved_image_path = (
                local_table_dir
                / "images"
                / f"query_{query_idx:06d}_candidate_{selected_cand_idx:06d}.png"
            )
            local_gt_image_path = (
                local_table_dir
                / "images"
                / f"query_{query_idx:06d}_gt_candidate_{query_idx:06d}.png"
            )
            save_figure(retrieved_fig, local_retrieved_image_path)
            save_figure(gt_fig, local_gt_image_path)
        plt.close(retrieved_fig)
        plt.close(gt_fig)

        table_row = [
            direction,
            int(query_idx),
            str(query_sample["orig_id"]),
            int(query_sample["patch_id"]),
            int(rank_pos),
            int(selected_cand_idx),
            str(cand_sample["orig_id"]),
            int(cand_sample["patch_id"]),
            score,
            float(selected_cand_idx == query_idx),
            int(query_idx),
            str(gt_sample["orig_id"]),
            int(gt_sample["patch_id"]),
            gt_score,
            retrieved_image,
            gt_image,
        ]
        table.add_data(*table_row)
        local_row = table_row.copy()
        local_row[columns.index("retrieved_visualization")] = (
            str(local_retrieved_image_path.relative_to(local_table_dir))
            if local_retrieved_image_path is not None
            else None
        )
        local_row[columns.index("gt_visualization")] = (
            str(local_gt_image_path.relative_to(local_table_dir))
            if local_gt_image_path is not None
            else None
        )
        local_rows.append(local_row)

    wandb_run.log({table_key: table})
    if local_table_dir is not None:
        write_csv(local_table_dir / "table.csv", local_rows, columns)


def log_single_spacing(cfg, spacing_name, eval_outputs, wandb_run, local_dir):
    dataset = eval_outputs["dataset"]
    pred_p_paired_12 = eval_outputs["pred_p_paired_12"]
    pred_p_paired_21 = eval_outputs["pred_p_paired_21"]
    per_query_12 = eval_outputs["per_query_12"]
    per_query_21 = eval_outputs["per_query_21"]
    ranked_12 = eval_outputs["ranked_12"]
    ranked_21 = eval_outputs["ranked_21"]
    results = eval_outputs["results"]

    metrics_12 = results["c1_to_c2"]
    metrics_21 = results["c2_to_c1"]
    avg_metrics = results["avg"]

    # dataset repeats if multiple patches per sample, we only log sample-wise for one patch per sample
    first_patch_indices = _first_patch_indices(dataset)
    query_metric_indices = _limit_indices(
        first_patch_indices,
        cfg.eval.cbr.query_table_max_samples,
    )
    pair_table_indices = _limit_indices(
        first_patch_indices,
        cfg.eval.cbr.retrieved_table_max_samples,
    )
    pair_candidate_indices = set(pair_table_indices)

    log_scalars = {
        f"eval_cbr/{spacing_name}/num_queries": avg_metrics["num_queries"],
        f"eval_cbr/{spacing_name}/mean_rank": avg_metrics["mean_rank"],
    }
    for top_k in cfg.eval.cbr.top_ks:
        log_scalars[f"eval_cbr/{spacing_name}/c1_to_c2/recall@{top_k}"] = metrics_12[
            f"recall@{top_k}"
        ]
        log_scalars[f"eval_cbr/{spacing_name}/c2_to_c1/recall@{top_k}"] = metrics_21[
            f"recall@{top_k}"
        ]
        log_scalars[f"eval_cbr/{spacing_name}/avg/recall@{top_k}"] = avg_metrics[
            f"recall@{top_k}"
        ]
    wandb_run.log(log_scalars)
    if local_dir is not None:
        spacing_dir = Path(local_dir) / spacing_name
        write_json(spacing_dir / "scalars.json", log_scalars)
        write_json(spacing_dir / "results.json", results)

    log_query_table(
        wandb_run=wandb_run,
        table_key=f"eval_cbr/{spacing_name}/query_metrics",
        per_query_12=per_query_12,
        per_query_21=per_query_21,
        dataset=dataset,
        sample_indices=query_metric_indices,
        local_dir=local_dir,
    )

    log_pair_table(
        wandb_run=wandb_run,
        table_key=f"eval_cbr/{spacing_name}/retrieved_pairs_c1_to_c2",
        ranked_indices=ranked_12,
        score_matrix=pred_p_paired_12,
        dataset=dataset,
        query_key="c1",
        cand_key="c2",
        direction="c1_to_c2",
        sample_indices=pair_table_indices,
        allowed_candidate_indices=pair_candidate_indices,
        local_dir=local_dir,
    )
    log_pair_table(
        wandb_run=wandb_run,
        table_key=f"eval_cbr/{spacing_name}/retrieved_pairs_c2_to_c1",
        ranked_indices=ranked_21,
        score_matrix=pred_p_paired_21,
        dataset=dataset,
        query_key="c2",
        cand_key="c1",
        direction="c2_to_c1",
        sample_indices=pair_table_indices,
        allowed_candidate_indices=pair_candidate_indices,
        local_dir=local_dir,
    )

    return results


def log_summary(cfg, all_results, wandb_run, local_dir):
    summary_log = {}
    for spacing_name, results in all_results.items():
        for top_k in cfg.eval.cbr.top_ks:
            summary_log[f"eval_cbr_summary/{spacing_name}/avg/recall@{top_k}"] = (
                results["avg"][f"recall@{top_k}"]
            )
        summary_log[f"eval_cbr_summary/{spacing_name}/avg/mean_rank"] = results["avg"][
            "mean_rank"
        ]
    wandb_run.log(summary_log)
    if local_dir is not None:
        write_json(Path(local_dir) / "summary" / "scalars.json", summary_log)

    columns = ["spacing", "num_queries", "mean_rank"] + [
        f"recall@{top_k}" for top_k in cfg.eval.cbr.top_ks
    ]
    table = wandb.Table(columns=columns)
    terminal_rows = []
    local_rows = []

    for spacing_name, results in all_results.items():
        avg_metrics = results["avg"]
        row = [
            spacing_name,
            int(avg_metrics["num_queries"]),
            float(avg_metrics["mean_rank"]),
        ]
        row.extend(
            float(avg_metrics[f"recall@{top_k}"]) for top_k in cfg.eval.cbr.top_ks
        )

        table.add_data(*row)
        local_rows.append(row)
        terminal_rows.append(
            [
                str(row[0]),
                int(row[1]),
                f"{row[2]:.6f}",
                *[f"{value:.6f}" for value in row[3:]],
            ]
        )

    wandb_run.log({"eval_cbr_summary/avg_table": table})
    if local_dir is not None:
        write_csv(Path(local_dir) / "summary" / "avg_table.csv", local_rows, columns)

    terminal_table = tabulate(
        terminal_rows,
        headers=columns,
        tablefmt="rounded_outline",
        stralign="right",
        numalign="right",
    )
    logger.log(logging.INFO, f"CBR averaged summary table:\n{terminal_table}")
