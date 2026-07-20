import logging

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import get_cbr_ds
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


def _encode_embedding_dataset(
    model,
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

            emb_c1, emb_c2 = model.encode_multiple([c1, c2])
            emb_c1 = emb_c1.detach().cpu()
            emb_c2 = emb_c2.detach().cpu()

            emb_c1_list.append(emb_c1)
            emb_c2_list.append(emb_c2)

    emb_c1 = torch.cat(emb_c1_list, dim=0)
    emb_c2 = torch.cat(emb_c2_list, dim=0)

    return emb_c1, emb_c2, samples  # embeddings are (n_samples, emb_dim) each


def _extract_dataset_modalities(
    dataset,
    seed: int,
    batch_size: int,
    num_workers: int,
    spacing_name: str,
):
    """
    collect raw modality tensors for direct pair-scoring models.
    block_size controls gpu memory later during the cross-product compare.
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

    c1_list = []
    c2_list = []
    samples = []
    for batch in tqdm(
        loader,
        total=len(loader),
        desc=f"{spacing_name} | extract",
        leave=False,
    ):
        batch_samples = _batch_samples(batch)
        samples.extend(batch_samples)
        c1_list.append(torch.stack([sample["c1"] for sample in batch_samples]))
        c2_list.append(torch.stack([sample["c2"] for sample in batch_samples]))

    c1 = torch.cat(c1_list, dim=0)
    c2 = torch.cat(c2_list, dim=0)
    return c1, c2, samples


def _discriminate_blockwise(
    model,
    feats_q: torch.Tensor,
    feats_k: torch.Tensor,
    device,
    block_size: int,
    spacing_name: str,
):
    model.eval()

    n_queries, emb_dim = feats_q.shape
    n_candidates = feats_k.shape[0]

    feats_q = feats_q.to(device)
    feats_k = feats_k.to(device)
    probs = torch.empty((n_queries, n_candidates), dtype=torch.float32)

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

            query_expanded = query_block_feats[:, None, :].expand(q, k, emb_dim)
            cand_expanded = cand_block_feats[None, :, :].expand(q, k, emb_dim)

            pair_query = query_expanded.reshape(q * k, emb_dim)
            pair_cand = cand_expanded.reshape(q * k, emb_dim)

            with torch.no_grad():
                pred_p_paired = model.discriminate(pair_query, pair_cand)
            pred_p_paired = pred_p_paired.reshape(q, k).detach().cpu()
            pred_chunks.append(pred_p_paired)

        probs[qs:qe] = torch.cat(pred_chunks, dim=1)

    return probs  # (n_queries, n_candidates)


def _discriminate_images_blockwise(
    model,
    imgs_q: torch.Tensor,
    imgs_k: torch.Tensor,
    device,
    block_size: int,
    spacing_name: str,
):
    model.eval()

    n_queries = imgs_q.shape[0]
    n_candidates = imgs_k.shape[0]
    img_shape = imgs_q.shape[1:]
    probs = torch.empty((n_queries, n_candidates), dtype=torch.float32)

    query_block_starts = list(range(0, n_queries, block_size))
    for qs in tqdm(
        query_block_starts,
        total=len(query_block_starts),
        desc=f"{spacing_name} | compare",
        leave=False,
    ):
        qe = min(qs + block_size, n_queries)
        query_block_imgs = imgs_q[qs:qe].to(device)

        pred_chunks = []
        for cs in range(0, n_candidates, block_size):
            ce = min(cs + block_size, n_candidates)
            cand_block_imgs = imgs_k[cs:ce].to(device)

            q = query_block_imgs.shape[0]
            k = cand_block_imgs.shape[0]

            query_expanded = query_block_imgs[:, None].expand(q, k, *img_shape)
            cand_expanded = cand_block_imgs[None, :].expand(q, k, *img_shape)

            pair_query = query_expanded.reshape(q * k, *img_shape)
            pair_cand = cand_expanded.reshape(q * k, *img_shape)

            with torch.no_grad():
                pred_p_paired = model.discriminate(pair_query, pair_cand)
            pred_p_paired = pred_p_paired.reshape(q, k).detach().cpu()
            pred_chunks.append(pred_p_paired)

        probs[qs:qe] = torch.cat(pred_chunks, dim=1)

    return probs  # (n_queries, n_candidates)


def _retrieval_metrics_for_probs_matrix(probs_matrix: torch.Tensor, top_ks):
    n_queries = probs_matrix.shape[0]
    ranked = torch.argsort(probs_matrix, dim=1, descending=True)

    positive_ranks = []
    per_query = []
    for query_idx in range(n_queries):
        rank = int(
            (ranked[query_idx] == query_idx).nonzero(as_tuple=True)[0].item() + 1
        )
        positive_ranks.append(rank)

        pred_p_paired = float(probs_matrix[query_idx, query_idx].item())

        row = {
            "query_index": query_idx,
            "positive_rank": rank,
            "pred_p_paired": pred_p_paired,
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


def _evaluate_single_spacing(cfg, model, metadata_path, spacing):
    spacing_name = spacing_to_name(spacing)
    dataset = get_cbr_ds(
        cfg=cfg.eval.cbr,
        metadata_path=metadata_path,
        split=cfg.eval.split,
        spacing=spacing,
    )
    seed_dataset_transforms(dataset, seed=cfg.seed + 3000)

    if model.architecture in [
        "shared_embedding",
        "mlp_head",
        "clip",
        "siglip",
    ]:  # shared_embedding to load legacy models of type mlp_head
        logger.info(f"Encoding for spacing={spacing_name}")
        embs_c1, embs_c2, samples = _encode_embedding_dataset(
            model=model,
            dataset=dataset,
            device=torch.device(cfg.device),
            seed=cfg.seed,
            batch_size=cfg.eval.cbr.batch_size_extract,
            num_workers=cfg.eval.cbr.num_workers,
            spacing_name=spacing_name,
        )

        logger.info(f"Comparing pairs for spacing={spacing_name}")
        probs_12 = _discriminate_blockwise(
            model=model,
            feats_q=embs_c1,
            feats_k=embs_c2,
            device=torch.device(cfg.device),
            block_size=cfg.eval.cbr.block_size,
            spacing_name=spacing_name,
        )
    elif model.architecture == "paired_channel":
        logger.info(f"Extracting modality volumes for spacing={spacing_name}")
        imgs_c1, imgs_c2, samples = _extract_dataset_modalities(
            dataset=dataset,
            seed=cfg.seed,
            batch_size=cfg.eval.cbr.batch_size_extract,
            num_workers=cfg.eval.cbr.num_workers,
            spacing_name=spacing_name,
        )

        logger.info(f"Comparing image pairs for spacing={spacing_name}")
        probs_12 = _discriminate_images_blockwise(
            model=model,
            imgs_q=imgs_c1,
            imgs_k=imgs_c2,
            device=torch.device(cfg.device),
            block_size=cfg.eval.cbr.block_size,
            spacing_name=spacing_name,
        )
    else:
        raise ValueError(
            f"Unsupported discriminator architecture: {model.architecture}"
        )
    probs_21 = probs_12.t().contiguous()

    metrics_12, per_query_12, ranked_12 = _retrieval_metrics_for_probs_matrix(
        probs_12, cfg.eval.cbr.top_ks
    )
    metrics_21, per_query_21, ranked_21 = _retrieval_metrics_for_probs_matrix(
        probs_21, cfg.eval.cbr.top_ks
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
        "pred_p_paired_12": probs_12,
        "pred_p_paired_21": probs_21,
        "per_query_12": per_query_12,
        "per_query_21": per_query_21,
        "ranked_12": ranked_12,
        "ranked_21": ranked_21,
        "results": results,
    }


def run_cbr_eval(cfg, model, metadata_path, wandb_run, output_dir):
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
            model=model,
            metadata_path=metadata_path,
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
