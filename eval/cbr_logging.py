import matplotlib.pyplot as plt
import wandb

from train.log import _build_pair_figure


def log_query_table(wandb_run, table_key: str, per_query, dataset, direction: str):
    columns = [
        "direction",
        "query_index",
        "sample_id",
        "orig_id",
        "category",
        "patch_id",
        "positive_rank",
        "pred_p_paired",
    ]
    table = wandb.Table(columns=columns)
    for row in per_query:
        meta = dataset[row["query_index"]]
        table_row = [
            direction,
            int(row["query_index"]),
            int(meta["id"]),
            str(meta["orig_id"]),
            str(meta["category"]),
            int(meta["patch_id"]),
            int(row["positive_rank"]),
            float(row["pred_p_paired"]),
        ]
        table.add_data(*table_row)

    wandb_run.log({table_key: table})


def log_pair_table(
    wandb_run,
    table_key: str,
    ranked_indices,
    score_matrix,
    dataset,
    query_key: str,
    cand_key: str,
    direction: str,
    max_top_k: int,
    max_queries: int,
    include_images: bool,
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
        "visualization",
    ]
    table = wandb.Table(columns=columns)

    n_queries = min(max_queries, ranked_indices.shape[0])
    for query_idx in range(n_queries):
        query_sample = dataset[query_idx]
        for rank_pos in range(max_top_k):
            cand_idx = int(ranked_indices[query_idx, rank_pos].item())
            cand_sample = dataset[cand_idx]
            score = float(score_matrix[query_idx, cand_idx].item())

            image = None
            if include_images:
                fig = _build_pair_figure(
                    query_sample[query_key],
                    cand_sample[cand_key],
                    example_idx=query_idx,
                )
                image = wandb.Image(fig)
                plt.close(fig)

            table.add_data(
                direction,
                int(query_idx),
                str(query_sample["orig_id"]),
                int(query_sample["patch_id"]),
                int(rank_pos + 1),
                int(cand_idx),
                str(cand_sample["orig_id"]),
                int(cand_sample["patch_id"]),
                score,
                float(cand_idx == query_idx),
                image,
            )

    wandb_run.log({table_key: table})


def log_single_spacing(cfg, spacing_name, eval_outputs, wandb_run):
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

    log_query_table(
        wandb_run=wandb_run,
        table_key=f"eval_cbr/{spacing_name}/query_metrics_c1_to_c2",
        per_query=per_query_12,
        dataset=dataset,
        direction="c1_to_c2",
    )
    log_query_table(
        wandb_run=wandb_run,
        table_key=f"eval_cbr/{spacing_name}/query_metrics_c2_to_c1",
        per_query=per_query_21,
        dataset=dataset,
        direction="c2_to_c1",
    )

    max_top_k = min(max(cfg.eval.cbr.top_ks), pred_p_paired_12.shape[1])
    log_pair_table(
        wandb_run=wandb_run,
        table_key=f"eval_cbr/{spacing_name}/retrieved_pairs_c1_to_c2",
        ranked_indices=ranked_12,
        score_matrix=pred_p_paired_12,
        dataset=dataset,
        query_key="c1",
        cand_key="c2",
        direction="c1_to_c2",
        max_top_k=max_top_k,
        max_queries=cfg.eval.cbr.log_table_max_queries,
        include_images=cfg.eval.cbr.log_pair_images,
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
        max_top_k=max_top_k,
        max_queries=cfg.eval.cbr.log_table_max_queries,
        include_images=cfg.eval.cbr.log_pair_images,
    )

    return results


def log_summary(cfg, all_results, wandb_run):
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
