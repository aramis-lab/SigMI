import numpy as np
import pytest

from eval.registration.lumir_learn2reg_2025_upstream.surface_distance.metrics import (
    compute_robust_hausdorff,
    compute_surface_distances,
)


@pytest.mark.parametrize("gt_present,pred_present", [(True, False), (False, True), (False, False), (True, True)])
def test_empty_surface_distances(gt_present, pred_present):
    """empty labels retain infinite distance under numpy 2."""
    gt = np.zeros((5, 6, 7), dtype=bool)
    pred = np.zeros_like(gt)
    gt[1:3, 1:3, 1:3] = gt_present
    pred[1:3, 1:3, 1:3] = pred_present
    distances = compute_surface_distances(gt, pred, (1.0, 1.0, 1.0))
    hd95 = compute_robust_hausdorff(distances, 95)
    if gt_present and pred_present:
        assert hd95 == 0.0
    else:
        assert np.isposinf(hd95)
