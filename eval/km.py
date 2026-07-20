import logging

from monai.data.utils import dense_patch_slices, iter_patch_slices
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import get_km_ds
from eval.cbr import _discriminate_blockwise, _discriminate_images_blockwise
from utils.determinism import make_torch_generator, make_worker_init_fn
from utils.offline_logging import write_csv, write_json

logger = logging.getLogger(__name__)


def _sample_value(sample, key):
    value = sample[key]
    if torch.is_tensor(value):
        if value.numel() == 1:
            return int(value.item())
        return value.detach().cpu().tolist()
    return value


def _patch_grid_slices(spatial_shape, patch_size, include_edge_patches):
    """create monai grid slices for one cropped volume."""
    assert len(spatial_shape) == 3, "keypoint matching expects 3d volumes"
    assert len(patch_size) == 3, "keypoint matching expects a 3d patch size"
    if include_edge_patches:
        return dense_patch_slices(
            image_size=spatial_shape,
            patch_size=patch_size,
            scan_interval=patch_size,
        )

    return list(
        iter_patch_slices(
            image_size=spatial_shape,
            patch_size=patch_size,
            padded=False,
        )
    )


def _crop_pad_patch(image, patch_slices, patch_size):
    assert len(patch_size) == 3, "keypoint matching expects a 3d patch size"
    assert image.ndim == 4, "image tensors must be (c, h, w, d)"
    assert len(patch_slices) == 3, "patch slices must cover 3 spatial dims"
    crop = image[(slice(None), *patch_slices)]
    pad_h = patch_size[0] - crop.shape[1]
    pad_w = patch_size[1] - crop.shape[2]
    pad_d = patch_size[2] - crop.shape[3]
    assert pad_h >= 0 and pad_w >= 0 and pad_d >= 0, "patch crop exceeded patch size"
    if pad_h > 0 or pad_w > 0 or pad_d > 0:
        crop = F.pad(crop, (0, pad_d, 0, pad_w, 0, pad_h))
    assert tuple(crop.shape[1:]) == tuple(
        patch_size
    ), "patch shape must match patch_size"
    return crop


def extract_patch_grid(image, patch_size, include_edge_patches):
    """split one native-resolution cropped image into model-sized patches."""
    patch_slices = _patch_grid_slices(
        spatial_shape=tuple(int(v) for v in image.shape[1:]),
        patch_size=patch_size,
        include_edge_patches=include_edge_patches,
    )
    patches = torch.stack(
        [_crop_pad_patch(image, slices, patch_size) for slices in patch_slices],
        dim=0,
    )
    return patches, patch_slices


def _encode_patches(model, patches_c1, patches_c2, device, batch_size, sample_name):
    emb_c1_chunks = []
    emb_c2_chunks = []
    with torch.no_grad():
        for start in tqdm(
            range(0, patches_c1.shape[0], batch_size),
            total=(patches_c1.shape[0] + batch_size - 1) // batch_size,
            desc=f"{sample_name} | encode",
            leave=False,
        ):
            end = min(start + batch_size, patches_c1.shape[0])
            c1 = patches_c1[start:end].to(device)
            c2 = patches_c2[start:end].to(device)
            emb_c1, emb_c2 = model.encode_multiple([c1, c2])
            emb_c1_chunks.append(emb_c1.detach().cpu())
            emb_c2_chunks.append(emb_c2.detach().cpu())

    return torch.cat(emb_c1_chunks, dim=0), torch.cat(emb_c2_chunks, dim=0)


def _positive_ranks(probs_matrix):
    n_queries, n_candidates = probs_matrix.shape
    n_matchable = min(n_queries, n_candidates)
    assert n_matchable > 0, "matching requires at least one keypoint per image"
    ranked = torch.argsort(probs_matrix, dim=1, descending=True)
    ranks = []
    for query_idx in range(n_matchable):
        rank = int(
            (ranked[query_idx] == query_idx).nonzero(as_tuple=True)[0].item() + 1
        )
        ranks.append(rank)
    return ranks


def direction_metrics_from_ranks(ranks, top_ks, n_keypoints_c1, n_keypoints_c2):
    """compute cbr-style recall plus the per-pair matching score."""
    n_matchable = min(n_keypoints_c1, n_keypoints_c2)
    assert len(ranks) == n_matchable, "rank count must match keypoint denominator"
    metrics = {
        "num_queries": n_matchable,
        "mean_rank": sum(ranks) / n_matchable,
        "matching_score": sum(rank == 1 for rank in ranks) / n_matchable,
    }
    for top_k in top_ks:
        metrics[f"recall@{top_k}"] = sum(rank <= top_k for rank in ranks) / n_matchable
    return metrics


def _mean(values):
    assert len(values) > 0, "cannot average an empty metric list"
    return sum(values) / len(values)


def aggregate_pair_metrics(pair_rows, top_ks):
    """aggregate patch matching metrics across all image pairs."""
    total_queries_12 = sum(row["c1_to_c2_num_queries"] for row in pair_rows)
    total_queries_21 = sum(row["c2_to_c1_num_queries"] for row in pair_rows)
    assert total_queries_12 > 0, "c1_to_c2 must have queries"
    assert total_queries_21 > 0, "c2_to_c1 must have queries"

    metrics_12 = {
        "num_queries": total_queries_12,
        "mean_rank": (
            sum(
                row["c1_to_c2_mean_rank"] * row["c1_to_c2_num_queries"]
                for row in pair_rows
            )
            / total_queries_12
        ),
        "matching_score": _mean([row["c1_to_c2_matching_score"] for row in pair_rows]),
    }
    metrics_21 = {
        "num_queries": total_queries_21,
        "mean_rank": (
            sum(
                row["c2_to_c1_mean_rank"] * row["c2_to_c1_num_queries"]
                for row in pair_rows
            )
            / total_queries_21
        ),
        "matching_score": _mean([row["c2_to_c1_matching_score"] for row in pair_rows]),
    }
    for top_k in top_ks:
        metrics_12[f"recall@{top_k}"] = (
            sum(
                row[f"c1_to_c2_recall@{top_k}"] * row["c1_to_c2_num_queries"]
                for row in pair_rows
            )
            / total_queries_12
        )
        metrics_21[f"recall@{top_k}"] = (
            sum(
                row[f"c2_to_c1_recall@{top_k}"] * row["c2_to_c1_num_queries"]
                for row in pair_rows
            )
            / total_queries_21
        )

    avg_metrics = {
        "num_queries": 0.5 * (total_queries_12 + total_queries_21),
        "mean_rank": 0.5 * (metrics_12["mean_rank"] + metrics_21["mean_rank"]),
        "matching_score": 0.5
        * (metrics_12["matching_score"] + metrics_21["matching_score"]),
    }
    for top_k in top_ks:
        avg_metrics[f"recall@{top_k}"] = 0.5 * (
            metrics_12[f"recall@{top_k}"] + metrics_21[f"recall@{top_k}"]
        )

    return {
        "num_pairs": len(pair_rows),
        "c1_to_c2": metrics_12,
        "c2_to_c1": metrics_21,
        "avg": avg_metrics,
    }


def _score_patch_pair(cfg, model, patches_c1, patches_c2, sample_name):
    device = torch.device(cfg.device)
    if model.architecture in ["shared_embedding", "mlp_head", "clip", "siglip"]:
        embs_c1, embs_c2 = _encode_patches(
            model=model,
            patches_c1=patches_c1,
            patches_c2=patches_c2,
            device=device,
            batch_size=cfg.eval.km.batch_size_extract,
            sample_name=sample_name,
        )
        return _discriminate_blockwise(
            model=model,
            feats_q=embs_c1,
            feats_k=embs_c2,
            device=device,
            block_size=cfg.eval.km.block_size,
            spacing_name=sample_name,
        )

    if model.architecture == "paired_channel":
        return _discriminate_images_blockwise(
            model=model,
            imgs_q=patches_c1,
            imgs_k=patches_c2,
            device=device,
            block_size=cfg.eval.km.block_size,
            spacing_name=sample_name,
        )

    raise ValueError(f"Unsupported discriminator architecture: {model.architecture}")


def _pair_row(cfg, model, sample):
    patch_size = tuple(int(v) for v in cfg.eval.km.data.processing.patch_size)
    patches_c1, slices_c1 = extract_patch_grid(
        image=sample["c1"],
        patch_size=patch_size,
        include_edge_patches=cfg.eval.km.include_edge_patches,
    )
    patches_c2, slices_c2 = extract_patch_grid(
        image=sample["c2"],
        patch_size=patch_size,
        include_edge_patches=cfg.eval.km.include_edge_patches,
    )
    assert slices_c1 == slices_c2, "paired modalities must share grid slices"

    sample_name = f"pair_{_sample_value(sample, 'id')}"
    probs_12 = _score_patch_pair(
        cfg=cfg,
        model=model,
        patches_c1=patches_c1,
        patches_c2=patches_c2,
        sample_name=sample_name,
    )
    probs_21 = probs_12.t().contiguous()

    ranks_12 = _positive_ranks(probs_12)
    ranks_21 = _positive_ranks(probs_21)
    metrics_12 = direction_metrics_from_ranks(
        ranks=ranks_12,
        top_ks=cfg.eval.km.top_ks,
        n_keypoints_c1=patches_c1.shape[0],
        n_keypoints_c2=patches_c2.shape[0],
    )
    metrics_21 = direction_metrics_from_ranks(
        ranks=ranks_21,
        top_ks=cfg.eval.km.top_ks,
        n_keypoints_c1=patches_c2.shape[0],
        n_keypoints_c2=patches_c1.shape[0],
    )

    row = {
        "id": _sample_value(sample, "id"),
        "orig_id": _sample_value(sample, "orig_id"),
        "category": _sample_value(sample, "category"),
        "n_patches": min(patches_c1.shape[0], patches_c2.shape[0]),
        "n_keypoints_c1": patches_c1.shape[0],
        "n_keypoints_c2": patches_c2.shape[0],
    }
    for metric_name, metric_value in metrics_12.items():
        row[f"c1_to_c2_{metric_name}"] = metric_value
    for metric_name, metric_value in metrics_21.items():
        row[f"c2_to_c1_{metric_name}"] = metric_value
    row["avg_mean_rank"] = 0.5 * (
        metrics_12["mean_rank"] + metrics_21["mean_rank"]
    )
    row["avg_matching_score"] = 0.5 * (
        metrics_12["matching_score"] + metrics_21["matching_score"]
    )
    for top_k in cfg.eval.km.top_ks:
        row[f"avg_recall@{top_k}"] = 0.5 * (
            metrics_12[f"recall@{top_k}"] + metrics_21[f"recall@{top_k}"]
        )
    return row


def _log_results(cfg, results, pair_rows, wandb_run, local_dir):
    log_scalars = {}
    for direction in ["c1_to_c2", "c2_to_c1", "avg"]:
        metrics = results[direction]
        log_scalars[f"eval_km/{direction}/mean_rank"] = metrics["mean_rank"]
        log_scalars[f"eval_km/{direction}/matching_score"] = metrics["matching_score"]
        for top_k in cfg.eval.km.top_ks:
            log_scalars[f"eval_km/{direction}/recall@{top_k}"] = metrics[
                f"recall@{top_k}"
            ]
    log_scalars["eval_km/num_pairs"] = results["num_pairs"]

    if wandb_run is not None:
        wandb_run.log(log_scalars)

    if local_dir is not None:
        write_json(local_dir / "scalars.json", log_scalars)
        write_json(local_dir / "results.json", results)
        columns = list(pair_rows[0].keys())
        write_csv(local_dir / "sample_metrics.csv", pair_rows, columns=columns)
        write_csv(local_dir / "pairs.csv", pair_rows, columns=columns)


def run_km_eval(cfg, model, metadata_path, wandb_run, output_dir):
    dataset = get_km_ds(
        cfg=cfg.eval.km,
        metadata_path=metadata_path,
        split=cfg.eval.split,
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=cfg.eval.km.num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=make_torch_generator(cfg.seed, offset=400),
        worker_init_fn=make_worker_init_fn(),
    )

    pair_rows = []
    with torch.no_grad():
        for sample in tqdm(loader, total=len(dataset), desc="KM pairs", leave=True):
            pair_rows.append(_pair_row(cfg=cfg, model=model, sample=sample))

    results = aggregate_pair_metrics(pair_rows=pair_rows, top_ks=cfg.eval.km.top_ks)
    local_dir = (
        output_dir / cfg.local_logging.km.dir if cfg.local_logging.km.enabled else None
    )
    _log_results(
        cfg=cfg,
        results=results,
        pair_rows=pair_rows,
        wandb_run=wandb_run,
        local_dir=local_dir,
    )
    return results
