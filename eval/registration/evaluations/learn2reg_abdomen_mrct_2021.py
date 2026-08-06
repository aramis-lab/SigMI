import numpy as np
from scipy.ndimage import map_coordinates


REQUIRED_SAMPLE_KEYS = (
    "fixed_label_map",
    "moving_label_map",
)
CURVE_METRIC = "learn2reg_abdomen_mrct_dice"


def _label_map_xyz(label_map):
    """convert the internal zyx tensor to the dataset's native xyz grid."""
    assert label_map.ndim == 5 and label_map.shape[:2] == (1, 1), (
        "Learn2Reg AbdomenMRCT label maps must be shaped (1,1,z,y,x)"
    )
    return label_map[0, 0].permute(2, 1, 0).detach().cpu().numpy()


def _warp_label_map(moving, displacement_xyz):
    """warp labels with the same fixed-to-moving sampling field as the solver."""
    identity = np.meshgrid(
        np.arange(moving.shape[0]),
        np.arange(moving.shape[1]),
        np.arange(moving.shape[2]),
        indexing="ij",
    )
    return map_coordinates(
        moving,
        identity + displacement_xyz,
        order=0,
        mode="constant",
        cval=0,
    )


def _macro_fixed_label_dice(fixed, warped_moving):
    """match Anatomix's macro F1 over foreground labels in the fixed map."""
    labels = [int(label) for label in np.unique(fixed) if label != 0]
    assert len(labels) > 0, "Learn2Reg fixed labels contain no foreground"
    dice_by_label = {}
    for label in labels:
        fixed_mask = fixed == label
        warped_mask = warped_moving == label
        denominator = fixed_mask.sum() + warped_mask.sum()
        dice_by_label[str(label)] = float(
            2.0 * np.logical_and(fixed_mask, warped_mask).sum() / denominator
        )
    return float(np.mean(list(dice_by_label.values()))), dice_by_label


def _folds_percent(displacement_xyz):
    """compute the Anatomix negative-Jacobian voxel percentage."""
    spatial_shape = displacement_xyz.shape[1:]
    x, y, z = np.meshgrid(
        np.arange(spatial_shape[0]),
        np.arange(spatial_shape[1]),
        np.arange(spatial_shape[2]),
        indexing="ij",
    )
    identity_zyx = np.stack([z, y, x], axis=-1)
    transformation_zyx = (
        identity_zyx
        + displacement_xyz[::-1].transpose(1, 2, 3, 0)
    )
    dy = (
        transformation_zyx[1:, :-1, :-1]
        - transformation_zyx[:-1, :-1, :-1]
    )
    dx = (
        transformation_zyx[:-1, 1:, :-1]
        - transformation_zyx[:-1, :-1, :-1]
    )
    dz = (
        transformation_zyx[:-1, :-1, 1:]
        - transformation_zyx[:-1, :-1, :-1]
    )
    jacobian_determinant = (
        dx[..., 0]
        * (dy[..., 1] * dz[..., 2] - dy[..., 2] * dz[..., 1])
        - dx[..., 1]
        * (dy[..., 0] * dz[..., 2] - dy[..., 2] * dz[..., 0])
        + dx[..., 2]
        * (dy[..., 0] * dz[..., 1] - dy[..., 1] * dz[..., 0])
    )
    return float(100.0 * np.mean(jacobian_determinant < 0))


def evaluate(sample, displacement):
    """evaluate one paired MR-to-CT field with the Anatomix protocol."""
    displacement_xyz = displacement.detach().cpu().float().numpy()
    assert displacement_xyz.shape[0] == 3, (
        "Learn2Reg displacement must be shaped (3,x,y,z)"
    )
    fixed = _label_map_xyz(sample["fixed_label_map"])
    moving = _label_map_xyz(sample["moving_label_map"])
    warped_moving = _warp_label_map(moving, displacement_xyz)
    dice, dice_by_label = _macro_fixed_label_dice(fixed, warped_moving)
    initial_dice, _ = _macro_fixed_label_dice(fixed, moving)
    return {
        "learn2reg_abdomen_mrct_dice": dice,
        "learn2reg_abdomen_mrct_initial_dice": initial_dice,
        "learn2reg_abdomen_mrct_dice_by_label": dice_by_label,
        "learn2reg_abdomen_mrct_n_fixed_labels": len(dice_by_label),
        "learn2reg_abdomen_mrct_folds_percent": _folds_percent(
            displacement_xyz
        ),
    }


def aggregate(rows):
    """report paper-comparable subject-level Dice and folding statistics."""
    assert len(rows) > 0, "Learn2Reg AbdomenMRCT evaluation needs samples"
    metric_names = (
        "learn2reg_abdomen_mrct_dice",
        "learn2reg_abdomen_mrct_initial_dice",
        "learn2reg_abdomen_mrct_folds_percent",
    )
    results = {}
    for metric_name in metric_names:
        values = np.asarray([row[metric_name] for row in rows])
        results[f"{metric_name}_mean"] = float(values.mean())
        results[f"{metric_name}_median"] = float(np.median(values))
        results[f"{metric_name}_std"] = float(values.std())
    return results
