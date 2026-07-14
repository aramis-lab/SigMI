import matplotlib.pyplot as plt
import torch

from utils.offline_logging import save_figure


def save_registration_slice(path, sample, warped_moving):
    """save fixed, generated moving, warped moving, and aligned moving mid-slices."""
    fixed = sample["fixed"][0, 0].detach().cpu()
    moving = sample["moving"][0, 0].detach().cpu()
    warped = warped_moving[0, 0].detach().cpu()
    aligned = sample["aligned_moving"][0, 0].detach().cpu()

    images = [
        ("fixed", fixed),
        ("moving", moving),
        ("warped", warped),
        ("aligned moving", aligned),
    ]
    axis_slices = [
        ("axial", lambda image: image[image.shape[0] // 2]),
        ("coronal", lambda image: image[:, image.shape[1] // 2, :]),
        ("sagittal", lambda image: image[:, :, image.shape[2] // 2]),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row_idx, (axis_name, slicer) in enumerate(axis_slices):
        for col_idx, (image_name, image) in enumerate(images):
            ax = axes[row_idx, col_idx]
            ax.imshow(slicer(image), cmap="gray")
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


def should_log_sample(cfg, sample_index):
    return sample_index < int(cfg.eval.registration.visualization.max_samples)
