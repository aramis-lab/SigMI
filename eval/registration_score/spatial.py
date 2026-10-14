import itertools

import numpy as np
import torch
import torch.nn.functional as F

from data.registration_transforms import _xyz_to_grid_sample_coordinates
from eval.metrics.utils import minmax_normalize_values


def warp_volume(values, displacement):
    """apply the evaluator's fixed-to-moving xyz pull field without clipping."""
    assert values.ndim == 5 and values.shape[:2] == (1, 1)
    shape = values.shape[2:]
    assert displacement.shape == (3, *shape)
    axes = [torch.arange(n, device=values.device, dtype=torch.float32) for n in shape]
    coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    coordinates = coordinates + displacement.permute(1, 2, 3, 0)
    grid = coordinates / values.new_tensor([n - 1 for n in shape]) * 2 - 1
    return F.grid_sample(values, _xyz_to_grid_sample_coordinates(grid)[None], align_corners=True, padding_mode="zeros")


def prepared_pair(sample, displacement, device, tolerance):
    """normalize whole images once, then warp image values and acquisition support."""
    assert torch.allclose(sample["fixed_nifti_affine"], sample["moving_nifti_affine"])
    fixed = minmax_normalize_values(sample["fixed"].to(device))
    moving = minmax_normalize_values(sample["moving"].to(device))
    field = displacement.to(device)
    warped = warp_volume(moving, field)
    fixed_support = sample["fixed_mask"].to(device)
    moving_support = sample["moving_mask"].to(device)
    warped_support = warp_volume(moving_support.float(), field) >= 1 - tolerance
    return fixed, moving, warped, fixed_support & moving_support, fixed_support & warped_support


def window_fraction(mask, size):
    """compute exact box support counts using an integral volume."""
    integral = F.pad(mask.to(torch.int64).cumsum(2).cumsum(3).cumsum(4), (1, 0, 1, 0, 1, 0))
    result = torch.zeros_like(mask[:, :, :mask.shape[2] - size + 1, :mask.shape[3] - size + 1, :mask.shape[4] - size + 1], dtype=torch.int64)
    for bits in itertools.product((0, 1), repeat=3):
        slices = tuple(slice(size, None) if bit else slice(None, -size) for bit in bits)
        result += (-1) ** (3 - sum(bits)) * integral[(slice(None), slice(None), *slices)]
    return result.float() / size ** 3


def landmark_centers(sample, evaluation_format):
    """express annotated fixed landmarks as subvoxel xyz image coordinates."""
    if evaluation_format == "curious2018":
        world = torch.tensor(sample["metadata"]["reference_landmarks_world"], dtype=torch.float64)
    elif evaluation_format == "trusted":
        world = torch.tensor(sample["metadata"]["ct_landmarks_world"][:1], dtype=torch.float64)
    else:
        assert evaluation_format in ("lumir_learn2reg_2025", "learn2reg_abdomen_mrct_2021")
        return torch.empty((0, 3), dtype=torch.float32)
    homogeneous = torch.cat((world, torch.ones_like(world[:, :1])), dim=1)
    return (homogeneous @ torch.linalg.inv(sample["fixed_nifti_affine"]).T)[:, :3].float()


def annotation_roi(sample, evaluation_format, receptive_field):
    """keep fixed foreground labels or a union of landmark-centered patches."""
    centers = landmark_centers(sample, evaluation_format)
    if evaluation_format != "curious2018":
        labels = sample["fixed_label_map"][0, 0].numpy().copy()
        return labels, centers
    labels = np.zeros(sample["fixed"].shape[2:], dtype=np.int16)
    radius = receptive_field // 2
    for center in centers.numpy():
        start = np.maximum(0, np.ceil(center - radius).astype(int))
        stop = np.minimum(labels.shape, np.floor(center + radius).astype(int) + 1)
        labels[tuple(slice(a, b) for a, b in zip(start, stop))] = 1
    return labels, centers



@torch.inference_mode()
def dense_scores(metric, fixed, moving, support, labels, cfg):
    """score the whole image densely, with zero padding at image boundaries."""
    radius = metric.model.receptive_field // 2
    padding = (radius,) * 6
    first = metric._encode_values(F.pad(fixed, padding), stride=1)
    second = metric._encode_values(F.pad(moving, padding), stride=1)
    score = metric._similarity(first, second)[0, 0].float().cpu().numpy()
    assert score.shape == labels.shape
    fraction = window_fraction(F.pad(support, padding), metric.model.receptive_field)[0, 0].cpu().numpy()
    return {
        "score": score, "valid": np.ones(labels.shape, dtype=bool),
        "support_fraction": fraction, "labels": labels,
        "crop_start_xyz": np.zeros(3, dtype=np.int64),
    }


def centered_patches(values, centers, size):
    """sample exact subvoxel-centered patches in project xyz order."""
    radius = size // 2
    axis = torch.arange(-radius, radius + 1, device=values.device, dtype=torch.float32)
    offsets = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
    positions = centers.to(values.device)[:, None, None, None] + offsets
    grid = positions / values.new_tensor([n - 1 for n in values.shape[2:]]) * 2 - 1
    return F.grid_sample(values.expand(len(centers), -1, -1, -1, -1), _xyz_to_grid_sample_coordinates(grid), align_corners=True, padding_mode="zeros")


@torch.inference_mode()
def landmark_scores(metric, fixed, moving, support, centers, cfg):
    """score one receptive-field patch per fixed landmark, without spatial pooling."""
    records = []
    for start in range(0, len(centers), int(cfg.patch_batch_size)):
        points = centers[start:start + int(cfg.patch_batch_size)]
        first = centered_patches(fixed, points, metric.model.receptive_field)
        second = centered_patches(moving, points, metric.model.receptive_field)
        mask = centered_patches(support.float(), points, metric.model.receptive_field)
        coverage = (mask >= 1 - float(cfg.support_tolerance)).float().flatten(1).mean(1)
        scores = metric._similarity(metric._encode_values(first, 1), metric._encode_values(second, 1)).flatten(1)
        assert scores.shape[1] == 1
        for index in range(len(points)):
            records.append({
                "landmark_index": start + index,
                "center_voxel_xyz": points[index].tolist(),
                "score": float(scores[index, 0]),
                "support_fraction": float(coverage[index]),
                "valid": True,
            })
    return records


def distribution(values, quantiles):
    """retain empty support explicitly rather than inventing a score."""
    assert np.isfinite(values).all()
    if values.size == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None, "quantiles": {str(float(q)): None for q in quantiles}}
    return {
        "count": int(values.size), "mean": float(values.mean()), "std": float(values.std()),
        "min": float(values.min()), "max": float(values.max()),
        "quantiles": {str(float(q)): float(np.quantile(values, float(q))) for q in quantiles},
    }


def map_summary(maps, mask, quantiles):
    """summarize scores and support against a fixed annotation denominator."""
    assert mask.any()
    selected = mask & maps["valid"]
    return {
        **distribution(maps["score"][selected], quantiles),
        "roi_count": int(mask.sum()), "coverage": float(selected.sum() / mask.sum()),
    }
