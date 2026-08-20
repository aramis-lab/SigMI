import logging

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from eval.datasets import get_cbr_dataset
from eval.cbr_logging import log_single_spacing, log_summary
from utils.determinism import (
    make_torch_generator,
    make_worker_init_fn,
    seed_dataset_transforms,
)
from utils.spacing import spacing_to_name

logger = logging.getLogger(__name__)


def _batch_value(batch, key, idx):
    value = batch[key]
    if torch.is_tensor(value):
        return int(value[idx].item())
    return value[idx]


def _batch_samples(batch):
    c1 = batch["c1"].detach().cpu()
    c2 = batch["c2"].detach().cpu()
    samples = []
    for idx in range(c1.shape[0]):
        samples.append(
            {
                "c1": c1[idx],
                "c2": c2[idx],
                "id": _batch_value(batch, "id", idx),
                "orig_id": _batch_value(batch, "orig_id", idx),
                "category": _batch_value(batch, "category", idx),
                "patch_id": _batch_value(batch, "patch_id", idx),
            }
        )
    return samples


def _encode_dataset(
    metric,
    dataset,
    device,
    seed: int,
    batch_size: int,
    num_workers: int,
    spacing_name: str,
):
    """
    compute a list of embeddings per modality,
    list order matches dataset
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=make_torch_generator(seed, offset=300),
        worker_init_fn=make_worker_init_fn(),
    )

    emb_c1_list = []
    emb_c2_list = []
    samples = []
    with torch.no_grad():
        for batch in tqdm(
            loader,
            total=len(loader),
            desc=f"{spacing_name} | encode",
            leave=False,
        ):
            batch_samples = _batch_samples(batch)
            samples.extend(batch_samples)
            c1 = torch.stack([sample["c1"] for sample in batch_samples]).to(device)
            c2 = torch.stack([sample["c2"] for sample in batch_samples]).to(device)

            encodings = metric.encode(torch.cat([c1, c2], dim=0))
            emb_c1, emb_c2 = encodings.split(c1.shape[0], dim=0)
            emb_c1 = emb_c1.detach().cpu()
            emb_c2 = emb_c2.detach().cpu()

            emb_c1_list.append(emb_c1)
            emb_c2_list.append(emb_c2)

    emb_c1 = torch.cat(emb_c1_list, dim=0)
    emb_c2 = torch.cat(emb_c2_list, dim=0)

    return emb_c1, emb_c2, samples


def _compare_blockwise(
    metric,
    feats_q: torch.Tensor,
    feats_k: torch.Tensor,
    device,
    block_size: int,
    spacing_name: str,
):
    n_queries = feats_q.shape[0]
    n_candidates = feats_k.shape[0]
    encoding_shape = feats_q.shape[1:]
    assert feats_k.shape[1:] == encoding_shape

    feats_q = feats_q.to(device)
    feats_k = feats_k.to(device)
    score_matrix = torch.empty((n_queries, n_candidates), dtype=torch.float32)

    query_block_starts = list(range(0, n_queries, block_size))
    for qs in tqdm(
        query_block_starts,
        total=len(query_block_starts),
        desc=f"{spacing_name} | compare",
        leave=False,
    ):
        qe = min(qs + block_size, n_queries)
        query_block_feats = feats_q[qs:qe]

        pred_chunks = []
        for cs in range(0, n_candidates, block_size):
            ce = min(cs + block_size, n_candidates)
            cand_block_feats = feats_k[cs:ce]

            q = query_block_feats.shape[0]
            k = cand_block_feats.shape[0]

            query_expanded = query_block_feats[:, None].expand(
                q,
                k,
                *encoding_shape,
            )
            cand_expanded = cand_block_feats[None, :].expand(
                q,
                k,
                *encoding_shape,
            )

            pair_query = query_expanded.reshape(q * k, *encoding_shape)
            pair_cand = cand_expanded.reshape(q * k, *encoding_shape)

            with torch.no_grad():
                scores = metric.compare(pair_query, pair_cand)
            pred_chunks.append(scores.reshape(q, k).detach().cpu())

        score_matrix[qs:qe] = torch.cat(pred_chunks, dim=1)

    return score_matrix


def _retrieval_metrics_for_score_matrix(score_matrix: torch.Tensor, top_ks):
    n_queries = score_matrix.shape[0]
    ranked = torch.argsort(score_matrix, dim=1, descending=True)

    positive_ranks = []
    per_query = []
    for query_idx in range(n_queries):
        rank = int(
            (ranked[query_idx] == query_idx).nonzero(as_tuple=True)[0].item() + 1
        )
        positive_ranks.append(rank)

        positive_score = float(score_matrix[query_idx, query_idx].item())

        row = {
            "query_index": query_idx,
            "positive_rank": rank,
            "positive_score": positive_score,
        }
        per_query.append(row)

    metrics = {
        "num_queries": n_queries,
        "mean_rank": sum(positive_ranks) / n_queries,
    }

    for top_k in top_ks:
        metrics[f"recall@{top_k}"] = (
            sum(rank <= top_k for rank in positive_ranks) / n_queries
        )

    return metrics, per_query, ranked


def _evaluate_single_spacing(cfg, metric, spacing):
    spacing_name = spacing_to_name(spacing)
    dataset = get_cbr_dataset(
        cfg=cfg.eval.cbr,
        seed=cfg.seed,
        split=cfg.eval.split,
        spacing=spacing,
    )
    seed_dataset_transforms(dataset, seed=cfg.seed + 3000)

    logger.info(f"Encoding for spacing={spacing_name}")
    embs_c1, embs_c2, samples = _encode_dataset(
        metric=metric,
        dataset=dataset,
        device=torch.device(cfg.device),
        seed=cfg.seed,
        batch_size=cfg.eval.cbr.batch_size_extract,
        num_workers=cfg.eval.cbr.num_workers,
        spacing_name=spacing_name,
    )

    logger.info(f"Comparing pairs for spacing={spacing_name}")
    scores_12 = _compare_blockwise(
        metric=metric,
        feats_q=embs_c1,
        feats_k=embs_c2,
        device=torch.device(cfg.device),
        block_size=cfg.eval.cbr.block_size,
        spacing_name=spacing_name,
    )
    scores_21 = (
        scores_12.t().contiguous()
        if metric.is_symmetric
        else _compare_blockwise(
            metric=metric,
            feats_q=embs_c2,
            feats_k=embs_c1,
            device=torch.device(cfg.device),
            block_size=cfg.eval.cbr.block_size,
            spacing_name=spacing_name,
        )
    )

    metrics_12, per_query_12, ranked_12 = _retrieval_metrics_for_score_matrix(
        scores_12, cfg.eval.cbr.top_ks
    )
    metrics_21, per_query_21, ranked_21 = _retrieval_metrics_for_score_matrix(
        scores_21, cfg.eval.cbr.top_ks
    )

    avg_metrics = {
        "num_queries": metrics_12["num_queries"],
        "mean_rank": 0.5 * (metrics_12["mean_rank"] + metrics_21["mean_rank"]),
    }
    for top_k in cfg.eval.cbr.top_ks:
        avg_metrics[f"recall@{top_k}"] = 0.5 * (
            metrics_12[f"recall@{top_k}"] + metrics_21[f"recall@{top_k}"]
        )

    results = {
        "spacing": list(spacing),
        "c1_to_c2": metrics_12,
        "c2_to_c1": metrics_21,
        "avg": avg_metrics,
    }

    return {
        "samples": samples,
        "scores_12": scores_12,
        "scores_21": scores_21,
        "per_query_12": per_query_12,
        "per_query_21": per_query_21,
        "ranked_12": ranked_12,
        "ranked_21": ranked_21,
        "results": results,
    }


def run_cbr_eval(cfg, metric, wandb_run, output_dir):
    all_results = {}
    local_dir = (
        output_dir / cfg.local_logging.cbr.dir
        if cfg.local_logging.cbr.enabled
        else None
    )
    spacing_iter = tqdm(
        cfg.eval.cbr.spacings,
        desc="CBR spacings",
        leave=True,
    )
    for spacing in spacing_iter:
        spacing_name = spacing_to_name(spacing)
        spacing_iter.set_postfix_str(spacing_name)
        logger.info(f"Running CBR eval at spacing={spacing}")
        eval_outputs = _evaluate_single_spacing(
            cfg=cfg,
            metric=metric,
            spacing=spacing,
        )
        logger.info(f"Logging metrics for spacing={spacing_name}")
        spacing_results = log_single_spacing(
            cfg=cfg,
            spacing_name=spacing_name,
            eval_outputs=eval_outputs,
            wandb_run=wandb_run,
            local_dir=local_dir,
        )
        all_results[spacing_name] = spacing_results
        logger.info(f"Finished spacing={spacing_name}")
    log_summary(
        cfg=cfg,
        all_results=all_results,
        wandb_run=wandb_run,
        local_dir=local_dir,
    )
    return all_results
