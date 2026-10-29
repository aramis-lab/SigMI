import numpy as np
import torch
import torch.nn.functional as F


def voxel_to_world(points, affine):
    """map xyz voxel centers to physical ras millimetres."""
    return points @ affine[:3, :3].T + affine[:3, 3]


def world_to_voxel(points, affine):
    return voxel_to_world(points, np.linalg.inv(affine))


def sample_features(features, xyz):
    """interpolate xyz features with the grid-sample axis conversion isolated here."""
    shape = torch.tensor(features.shape[2:], dtype=xyz.dtype, device=xyz.device)
    assert bool(((xyz >= 0) & (xyz <= shape - 1)).all())
    grid = (2 * xyz / (shape - 1) - 1).flip(-1).reshape(1, -1, 1, 1, 3)
    return F.grid_sample(features, grid, align_corners=True).reshape(features.shape[1], -1).T


def matching_scores(query, candidates, method, model):
    """keep descriptor magnitudes for l2 and use the frozen sigmoid pmi definition."""
    if method == 'sigmi':
        return model.pmi(model.logit_matrix(query[:, :, None, None, None], candidates[:, :, None, None, None])).flatten(2).squeeze(-1)
    assert method in ('mind_ssc', 'anatomix')
    return -torch.cdist(query, candidates, p=2, compute_mode='donot_use_mm_for_euclid_dist')


def summarize(errors, thresholds):
    """pool landmark errors, retaining an explicit population standard deviation."""
    errors = np.asarray(errors, dtype=np.float64)
    assert errors.size > 0 and np.isfinite(errors).all()
    return dict(num_landmarks=len(errors), tre_mean_mm=float(errors.mean()), tre_std_mm=float(errors.std(ddof=0)), tre_median_mm=float(np.median(errors)), **{f'sdr_le_{t:g}_mm_percent': float(100 * (errors <= t).mean()) for t in thresholds})


def ranked_topk(scores, indices, k):
    """rank descending scores, breaking exact ties by ascending xyz flat index."""
    order = torch.argsort(indices, dim=1, stable=True)
    scores, indices = scores.gather(1, order), indices.gather(1, order)
    order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    return scores.gather(1, order), indices.gather(1, order)


def oracle_topk(errors, ks, thresholds):
    """evaluate the closest truth among ranked voxels without changing predictions."""
    return {str(k): summarize(errors[:, :k].min(axis=1), thresholds) for k in ks}
