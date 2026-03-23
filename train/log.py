from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb


def _mid_slices(volume):
    x_mid = volume.shape[0] // 2
    y_mid = volume.shape[1] // 2
    z_mid = volume.shape[2] // 2

    sagittal = volume[x_mid, :, :]
    coronal = volume[:, y_mid, :]
    axial = volume[:, :, z_mid]

    return [sagittal, coronal, axial]


def _build_pair_figure(volume_1, volume_2, example_idx):
    v1 = volume_1.detach().cpu().numpy()
    v2 = volume_2.detach().cpu().numpy()

    if v1.ndim == 4:
        v1 = v1[0]
    if v2.ndim == 4:
        v2 = v2[0]

    vmin = min(float(v1.min()), float(v2.min()))
    vmax = max(float(v1.max()), float(v2.max()))

    slices_1 = _mid_slices(v1)
    slices_2 = _mid_slices(v2)

    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 3)

    view_titles = [
        "Sagittal (mid Left-Right)",
        "Coronal (mid Anterior-Posterior)",
        "Axial (mid Superior-Inferior)",
    ]
    axis_labels = [
        ("Anterior-Posterior", "Superior-Inferior"),
        ("Left-Right", "Superior-Inferior"),
        ("Left-Right", "Anterior-Posterior"),
    ]

    for row_idx, slices in enumerate([slices_1, slices_2]):
        for col_idx, slice_img in enumerate(slices):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.imshow(slice_img, cmap="gray", vmin=vmin, vmax=vmax)
            ax.set_title(view_titles[col_idx], fontsize=10)
            ax.set_xlabel(axis_labels[col_idx][0], fontsize=8)
            ax.set_ylabel(axis_labels[col_idx][1], fontsize=8)
            ax.tick_params(labelsize=7)
            if col_idx == 0:
                ax.text(
                    -0.35,
                    0.5,
                    "Volume 1" if row_idx == 0 else "Volume 2",
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=10,
                    fontweight="bold",
                )

    fig.suptitle(f"Volume Pair {example_idx}", fontsize=12)
    fig.tight_layout()
    return fig


def _log_volume_pairs_table(
    volume_pairs: Sequence[tuple[object, object]],
    sample_metrics: Sequence[dict[str, torch.Tensor]],
    table_key: str,
    step: int | None = None,
):
    """
    Log paired-volume midslice visualizations and samplewise metrics as a wandb table.

    Args:
            volume_pairs: List of tuples as (volume_1, volume_2).
            sample_metrics: Per-row metric dictionaries.
            table_key: Key used in wandb.log for the produced table.
            step: Optional global step for wandb logging.
    """
    assert len(volume_pairs) == len(sample_metrics), "Pairs and metrics must align"

    metric_keys = sorted(
        {metric_key for metrics in sample_metrics for metric_key in metrics.keys()}
    )

    columns = ["visualization", *metric_keys]
    table = wandb.Table(columns=columns)

    for idx, ((volume_1, volume_2), metrics) in enumerate(
        zip(volume_pairs, sample_metrics)
    ):
        fig = _build_pair_figure(volume_1, volume_2, idx)
        image = wandb.Image(fig)
        plt.close(fig)

        row = [image]
        for metric_key in metric_keys:
            value = metrics.get(metric_key, None)
            if value is None:
                row.append(None)
            else:
                assert isinstance(value, torch.Tensor), "Expected tensor metric values"
                assert value.numel() == 1, "Metric values must be scalar"
                row.append(float(value.detach().cpu().item()))
        table.add_data(*row)

    wandb.log({table_key: table}, step=step)


def log_training_batch_viz(samplewise_info, batch, global_step):
    c1_batch = batch["c1"].detach().cpu()
    c2_batch = batch["c2"].detach().cpu()

    indices_1 = samplewise_info["indices_1"]
    indices_2 = samplewise_info["indices_2"]
    metrics = samplewise_info["metrics"]

    n_pairs = indices_1.shape[0]
    volume_pairs = []
    sample_metrics = []
    for pair_idx in range(n_pairs):
        idx_1 = int(indices_1[pair_idx].item())
        idx_2 = int(indices_2[pair_idx].item())
        volume_pairs.append((c1_batch[idx_1], c2_batch[idx_2]))
        sample_metrics.append(
            {
                key: (value if value.ndim == 0 else value[pair_idx])
                for key, value in metrics.items()
            }
        )

    _log_volume_pairs_table(
        volume_pairs=volume_pairs,
        sample_metrics=sample_metrics,
        table_key="train_epoch/first_batch_viz",
        step=global_step,
    )
