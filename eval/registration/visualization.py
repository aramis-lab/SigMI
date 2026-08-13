import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from matplotlib.lines import Line2D

from data.registration_transforms import warp_label_map_with_voxel_displacement
from utils.offline_logging import save_figure


def _reorient_to_ras(image_xyz, nifti_affine):
    """reorient a native-grid tensor to canonical ras viewer coordinates."""
    assert image_xyz.ndim == 3, "registration visualization expects a 3d image"
    image_xyz = image_xyz.numpy()
    native_orientation = nib.orientations.io_orientation(
        np.asarray(nifti_affine, dtype=np.float64)
    )
    ras_orientation = nib.orientations.axcodes2ornt(("R", "A", "S"))
    native_to_ras = nib.orientations.ornt_transform(
        native_orientation,
        ras_orientation,
    )
    return nib.orientations.apply_orientation(image_xyz, native_to_ras)


def _viewer_mid_slices(image_xyz):
    """take canonical anatomical slices with x horizontal and superior at top."""
    return [
        ("axial", image_xyz[:, :, image_xyz.shape[2] // 2].T),
        ("coronal", image_xyz[:, image_xyz.shape[1] // 2, :].T),
        ("sagittal", image_xyz[image_xyz.shape[0] // 2, :, :].T),
    ]


def _foreground_contours(ax, label_slice, color, linestyle):
    for label in np.unique(label_slice):
        if label == 0:
            continue
        mask = label_slice == label
        if mask.any() and not mask.all():
            ax.contour(
                mask.astype(np.float32),
                levels=[0.5],
                colors=[color],
                linewidths=1.2,
                linestyles=linestyle,
                origin="lower",
            )


def _segmentation_overlays(
    sample,
    displacement,
    fixed_nifti_affine,
    moving_nifti_affine,
):
    has_fixed = "fixed_label_map" in sample
    has_moving = "moving_label_map" in sample
    assert has_fixed == has_moving, (
        "registration visualization needs both fixed and moving label maps"
    )
    if not has_fixed:
        return None
    assert displacement is not None, (
        "segmentation visualization needs the corresponding displacement"
    )
    fixed = _reorient_to_ras(
        sample["fixed_label_map"][0, 0].detach().cpu(),
        fixed_nifti_affine,
    )
    moving = _reorient_to_ras(
        sample["moving_label_map"][0, 0].detach().cpu(),
        moving_nifti_affine,
    )
    warped_moving = warp_label_map_with_voxel_displacement(
        sample["moving_label_map"].detach().cpu(),
        displacement.detach().cpu().float(),
    )
    warped_moving = _reorient_to_ras(
        warped_moving[0, 0],
        fixed_nifti_affine,
    )
    return {
        "fixed": fixed,
        "moving": moving,
        "warped": warped_moving,
    }


def save_registration_slice(path, sample, warped_moving, displacement=None):
    """save registration mid-slices with optional GT and label overlays."""
    fixed_nifti_affine = sample["fixed_nifti_affine"]
    moving_nifti_affine = sample["moving_nifti_affine"]
    fixed = _reorient_to_ras(
        sample["fixed"][0, 0].detach().cpu(),
        fixed_nifti_affine,
    )
    moving = _reorient_to_ras(
        sample["moving"][0, 0].detach().cpu(),
        moving_nifti_affine,
    )
    warped = _reorient_to_ras(
        warped_moving[0, 0].detach().cpu(),
        fixed_nifti_affine,
    )

    images = [
        ("fixed", fixed),
        ("moving", moving),
        ("warped", warped),
    ]
    ground_truth_moving = sample.get("ground_truth_moving")
    if ground_truth_moving is not None:
        ground_truth = _reorient_to_ras(
            ground_truth_moving[0, 0].detach().cpu(),
            fixed_nifti_affine,
        )
        images.append(("GT moving", ground_truth))
    viewer_slices = [_viewer_mid_slices(image) for _, image in images]
    segmentations = _segmentation_overlays(
        sample=sample,
        displacement=displacement,
        fixed_nifti_affine=fixed_nifti_affine,
        moving_nifti_affine=moving_nifti_affine,
    )
    segmentation_slices = (
        None
        if segmentations is None
        else {
            name: _viewer_mid_slices(label_map)
            for name, label_map in segmentations.items()
        }
    )

    n_columns = len(images)
    fig, axes = plt.subplots(
        3,
        n_columns,
        figsize=(3 * n_columns, 9),
        squeeze=False,
    )
    for row_idx, axis_name in enumerate(("axial", "coronal", "sagittal")):
        for col_idx, (image_name, _) in enumerate(images):
            ax = axes[row_idx, col_idx]
            slice_name, image_slice = viewer_slices[col_idx][row_idx]
            assert slice_name == axis_name
            ax.imshow(image_slice, cmap="gray", origin="lower")
            if segmentation_slices is not None:
                if image_name in ("fixed", "warped", "GT moving"):
                    _, fixed_labels = segmentation_slices["fixed"][row_idx]
                    _foreground_contours(
                        ax,
                        fixed_labels,
                        color="#00e5ff",
                        linestyle="solid",
                    )
                if image_name in ("moving", "warped"):
                    moving_label_key = (
                        "warped" if image_name == "warped" else "moving"
                    )
                    _, moving_labels = segmentation_slices[moving_label_key][row_idx]
                    _foreground_contours(
                        ax,
                        moving_labels,
                        color="#ff2bd6",
                        linestyle="dashed",
                    )
            if row_idx == 0:
                ax.set_title(image_name)
            if col_idx == 0:
                ax.set_ylabel(axis_name)
            ax.axis("off")
    if segmentation_slices is not None:
        fig.legend(
            handles=[
                Line2D([0], [0], color="#00e5ff", lw=1.5, label="fixed segmentation"),
                Line2D(
                    [0],
                    [0],
                    color="#ff2bd6",
                    lw=1.5,
                    linestyle="dashed",
                    label="moving segmentation",
                ),
            ],
            loc="lower center",
            ncol=2,
            frameon=False,
        )
    fig.tight_layout(rect=(0, 0.05, 1, 1) if segmentation_slices is not None else None)
    save_figure(fig, path)
    plt.close(fig)


def save_loss_curve(path, history, debug_metrics, curve_metric):
    if len(history) == 0:
        return
    steps = [row["step"] for row in history]
    losses = [row["loss"] for row in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    loss_line = ax.plot(steps, losses, linewidth=1.5, label="loss")[0]
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.3)
    metric_rows = [
        row for row in debug_metrics
        if row["local_metrics_computed"]
    ]
    if len(metric_rows) > 0:
        metric_ax = ax.twinx()
        metric_line = metric_ax.plot(
            [row["step"] for row in metric_rows],
            [row[curve_metric] for row in metric_rows],
            color="tab:orange",
            marker="o",
            linewidth=1.5,
            label=curve_metric,
        )[0]
        metric_ax.set_ylabel(curve_metric)
        ax.legend(handles=[loss_line, metric_line], loc="best")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def save_step_slices(sample_dir, sample, debug_warped):
    """write per-step registration slices for selected optimizer steps."""
    for snapshot in debug_warped:
        step = int(snapshot["step"])
        save_registration_slice(
            sample_dir / "optimization_steps" / f"step_{step:04d}.png",
            sample=sample,
            warped_moving=snapshot["warped_moving"],
            displacement=snapshot.get("displacement"),
        )


def should_log_sample(registration_cfg, sample_index):
    return sample_index < int(registration_cfg.visualization.max_samples)
