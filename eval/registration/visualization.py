import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

from utils.offline_logging import save_figure


def _reorient_to_ras(image_dhw, nifti_affine):
    """reorient a native-grid tensor to canonical ras viewer coordinates."""
    assert image_dhw.ndim == 3, "registration visualization expects a 3d image"
    image_xyz = image_dhw.permute(2, 1, 0).numpy()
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


def save_registration_slice(path, sample, warped_moving):
    """save fixed, generated moving, warped moving, and aligned moving mid-slices."""
    nifti_affine = sample["fixed_nifti_affine"]
    fixed = _reorient_to_ras(sample["fixed"][0, 0].detach().cpu(), nifti_affine)
    moving = _reorient_to_ras(sample["moving"][0, 0].detach().cpu(), nifti_affine)
    warped = _reorient_to_ras(warped_moving[0, 0].detach().cpu(), nifti_affine)
    aligned = _reorient_to_ras(
        sample["aligned_moving"][0, 0].detach().cpu(),
        nifti_affine,
    )

    images = [
        ("fixed", fixed),
        ("moving", moving),
        ("warped", warped),
        ("aligned moving", aligned),
    ]
    viewer_slices = [_viewer_mid_slices(image) for _, image in images]

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row_idx, axis_name in enumerate(("axial", "coronal", "sagittal")):
        for col_idx, (image_name, _) in enumerate(images):
            ax = axes[row_idx, col_idx]
            slice_name, image_slice = viewer_slices[col_idx][row_idx]
            assert slice_name == axis_name
            ax.imshow(image_slice, cmap="gray", origin="lower")
            if row_idx == 0:
                ax.set_title(image_name)
            if col_idx == 0:
                ax.set_ylabel(axis_name)
            ax.axis("off")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def save_loss_curve(path, history):
    if len(history) == 0:
        return
    steps = [row["step"] for row in history]
    losses = [row["loss"] for row in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(steps, losses, linewidth=1.5)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.3)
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
        )


def should_log_sample(registration_cfg, sample_index):
    return sample_index < int(registration_cfg.visualization.max_samples)
