from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from utils.offline_logging import save_figure, write_json


def _mid_slices(volume):
    x_mid = volume.shape[0] // 2
    y_mid = volume.shape[1] // 2
    z_mid = volume.shape[2] // 2

    sagittal = volume[x_mid, :, :]
    coronal = volume[:, y_mid, :]
    axial = volume[:, :, z_mid]

    return [sagittal, coronal, axial]


def _prepare_volume(volume):
    out = volume.detach().cpu().numpy()
    if out.ndim == 4:
        out = out[0]
    assert out.ndim == 3, "Expected 3D volume after channel selection"
    return out


def _build_pair_figure(volume_1, volume_2, example_idx):
    v1 = _prepare_volume(volume_1)
    v2 = _prepare_volume(volume_2)

    slices_1 = _mid_slices(v1)
    slices_2 = _mid_slices(v2)
    display_ranges = [(0.0, 1.0), (0.0, 1.0)]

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
            vmin, vmax = display_ranges[row_idx]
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


def _build_gt_reconstruction_figure(
    gt_1,
    reconstruction_1,
    gt_2,
    reconstruction_2,
    example_idx,
):
    """
    compare each target volume against its reconstruction.
    every slice uses one shared intensity range for its target and prediction.
    """
    volume_rows = [
        ("Volume 1", _prepare_volume(gt_1), _prepare_volume(reconstruction_1)),
        ("Volume 2", _prepare_volume(gt_2), _prepare_volume(reconstruction_2)),
    ]

    fig = plt.figure(figsize=(14, 6))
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

    for row_idx, (volume_label, gt, reconstruction) in enumerate(volume_rows):
        gt_slices = _mid_slices(gt)
        reconstruction_slices = _mid_slices(reconstruction)
        vmin = float(min(gt.min(), reconstruction.min()))
        vmax = float(max(gt.max(), reconstruction.max()))

        for col_idx, (gt_slice, reconstruction_slice) in enumerate(
            zip(gt_slices, reconstruction_slices)
        ):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            slice_img = np.concatenate([gt_slice, reconstruction_slice], axis=1)
            ax.imshow(slice_img, cmap="gray", vmin=vmin, vmax=vmax)
            ax.axvline(gt_slice.shape[1] - 0.5, color="white", linewidth=0.75)
            ax.set_title(f"{view_titles[col_idx]}\nGT | Reconstruction", fontsize=10)
            ax.set_xlabel(axis_labels[col_idx][0], fontsize=8)
            ax.set_ylabel(axis_labels[col_idx][1], fontsize=8)
            ax.tick_params(labelsize=7)
            if col_idx == 0:
                ax.text(
                    -0.28,
                    0.5,
                    volume_label,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=10,
                    fontweight="bold",
                )

    fig.suptitle(f"Reconstruction Pair {example_idx}", fontsize=12)
    fig.tight_layout()
    return fig


def _format_spacing(spacing_batch, idx):
    if spacing_batch is None:
        return None
    spacing = spacing_batch[idx]
    return ",".join(f"{float(v):.2f}" for v in spacing.tolist())


def log_batch_viz(
    samplewise_info,
    batch,
    key_prefix,
    wandb_run,
    global_step,
    iteration,
    max_samples,
    local_dir,
):
    c1_batch = batch["c1"].detach().cpu()
    c2_batch = batch["c2"].detach().cpu()
    ids = batch["id"].detach().cpu() if "id" in batch else None
    spacing = batch["spacing"].detach().cpu() if "spacing" in batch else None

    indices_1 = samplewise_info["indices_1"].detach().cpu()
    indices_2 = samplewise_info["indices_2"].detach().cpu()
    metrics = samplewise_info["metrics"]
    reconstructions = samplewise_info.get("reconstructions")
    reconstruction_targets = samplewise_info.get("reconstruction_targets")

    n_pairs = int(indices_1.shape[0])
    batch_size = int(c1_batch.shape[0])
    assert n_pairs > batch_size, "Expected pair tensor to contain positive and negative samples"

    if max_samples is None or max_samples <= 0:
        pair_indices = list(range(n_pairs))
    else:
        n_examples = min(int(max_samples), batch_size)
        n_negative_examples = min(int(max_samples), n_pairs - batch_size)
        pair_indices = list(range(n_examples)) + list(
            range(batch_size, batch_size + n_negative_examples)
        )

    metric_keys = sorted(metrics.keys())

    columns = [
        "pair_id",
        "idx_1",
        "idx_2",
        "sample_id_1",
        "sample_id_2",
        "spacing_1",
        "spacing_2",
        "pair_type",
        "visualization",
        "reconstruction_visualization",
        *metric_keys,
    ]
    table = wandb.Table(columns=columns) if wandb_run is not None else None
    if local_dir is not None:
        local_call_dir = (
            Path(local_dir)
            / key_prefix.split("/")[0]
            / f"step_{global_step:06d}_iter_{iteration:06d}"
        )
        local_call_dir.mkdir(parents=True, exist_ok=True)

    for row_idx, pair_idx in enumerate(pair_indices):
        idx_1 = int(indices_1[pair_idx].item())
        idx_2 = int(indices_2[pair_idx].item())
        pair_id = f"pair_{row_idx:02d}"
        pair_type = "positive" if idx_1 == idx_2 else "negative"

        fig = _build_pair_figure(c1_batch[idx_1], c2_batch[idx_2], row_idx)
        image = wandb.Image(fig) if wandb_run is not None else None
        if reconstructions is None:
            reconstruction_visualization = None
            reconstruction_fig = None
        else:
            assert (
                reconstruction_targets is not None
            ), "Reconstruction visualizations need ground truth targets"
            c1_recon = reconstructions["c1"].detach().cpu()
            c2_recon = reconstructions["c2"].detach().cpu()
            c1_gt = reconstruction_targets["c1"].detach().cpu()
            c2_gt = reconstruction_targets["c2"].detach().cpu()
            reconstruction_fig = _build_gt_reconstruction_figure(
                c1_gt[idx_1],
                c1_recon[idx_1],
                c2_gt[idx_2],
                c2_recon[idx_2],
                row_idx,
            )
            reconstruction_visualization = (
                wandb.Image(reconstruction_fig) if wandb_run is not None else None
            )

        sample_id_1 = int(ids[idx_1].item()) if ids is not None else None
        sample_id_2 = int(ids[idx_2].item()) if ids is not None else None
        spacing_1 = _format_spacing(spacing, idx_1)
        spacing_2 = _format_spacing(spacing, idx_2)

        row = [
            pair_id,
            idx_1,
            idx_2,
            sample_id_1,
            sample_id_2,
            spacing_1,
            spacing_2,
            pair_type,
            image,
            reconstruction_visualization,
        ]
        for metric_key in metric_keys:
            value = metrics[metric_key]
            if value is None:
                row.append(None)
            else:
                assert isinstance(value, torch.Tensor), "Expected tensor metric values"
                value_at_pair = value if value.ndim == 0 else value[pair_idx]
                assert value_at_pair.numel() == 1, "Metric values must be scalar"
                row.append(float(value_at_pair.detach().cpu().item()))

        if table is not None:
            table.add_data(*row)
        if local_dir is not None:
            local_stem = f"{pair_id}_{pair_type}"
            save_figure(fig, local_call_dir / f"{local_stem}.png")
            if reconstruction_fig is not None:
                save_figure(
                    reconstruction_fig,
                    local_call_dir / f"{local_stem}_reconstruction.png",
                )
            metadata = {
                "global_step": int(global_step),
                "iteration": int(iteration),
                "pair_id": pair_id,
                "idx_1": idx_1,
                "idx_2": idx_2,
                "sample_id_1": sample_id_1,
                "sample_id_2": sample_id_2,
                "spacing_1": spacing_1,
                "spacing_2": spacing_2,
                "pair_type": pair_type,
            }
            for metric_key in metric_keys:
                metadata[metric_key] = row[columns.index(metric_key)]
            write_json(local_call_dir / f"{local_stem}.json", metadata)

        plt.close(fig)
        if reconstruction_fig is not None:
            plt.close(reconstruction_fig)

    if wandb_run is not None:
        # how to display in wandb: https://github.com/wandb/wandb/issues/6286#issuecomment-2734616342
        wandb_run.log(
            {
                f"{key_prefix}/pair_table": table,
                f"{key_prefix}/iteration": iteration,
                "trainer/global_step": global_step,
            }
        )
