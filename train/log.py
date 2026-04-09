import matplotlib.pyplot as plt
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
            ax.imshow(slice_img, cmap="gray", vmin=0.0, vmax=1.0)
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


def _to_3d_numpy(volume):
    out = volume.detach().cpu()
    if out.ndim == 4:
        out = out[0]
    assert out.ndim == 3, "Expected 3D volume after channel selection"
    return out.numpy()


def _build_slice_grid_figure(volumes, title):
    n_volumes = len(volumes)
    fig, axes = plt.subplots(n_volumes, 3, figsize=(10, 2.8 * n_volumes))
    if n_volumes == 1:
        axes = axes[None, :]

    view_titles = [
        "Sagittal (mid Left-Right)",
        "Coronal (mid Anterior-Posterior)",
        "Axial (mid Superior-Inferior)",
    ]

    for row_idx, volume in enumerate(volumes):
        volume_np = _to_3d_numpy(volume)
        slices = _mid_slices(volume_np)
        for col_idx, slice_img in enumerate(slices):
            ax = axes[row_idx, col_idx]
            ax.imshow(slice_img, cmap="gray", vmin=0.0, vmax=1.0)
            if row_idx == 0:
                ax.set_title(view_titles[col_idx], fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(f"sample {row_idx}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def _build_pair_grid_figure(pairs, pair_types, title):
    n_rows = len(pairs)
    label_fontsize = 15
    fig, axes = plt.subplots(n_rows, 6, figsize=(18, 2.8 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    view_titles = [
        "Sagittal (mid Left-Right)",
        "Coronal (mid Anterior-Posterior)",
        "Axial (mid Superior-Inferior)",
    ]
    col_titles = [
        "c1 x",
        "c1 y",
        "c1 z",
        "c2 x",
        "c2 y",
        "c2 z",
    ]

    for col_idx, title_text in enumerate(col_titles):
        axes[0, col_idx].set_title(title_text, fontsize=label_fontsize)

    for row_idx, ((volume_1, volume_2), pair_type) in enumerate(zip(pairs, pair_types)):
        slices_1 = _mid_slices(_to_3d_numpy(volume_1))
        slices_2 = _mid_slices(_to_3d_numpy(volume_2))
        for slice_idx, slice_img in enumerate(slices_1):
            ax = axes[row_idx, slice_idx]
            ax.imshow(slice_img, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
        for slice_idx, slice_img in enumerate(slices_2):
            ax = axes[row_idx, 3 + slice_idx]
            ax.imshow(slice_img, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row_idx, 0].text(
            -0.25,
            0.5,
            pair_type,
            transform=axes[row_idx, 0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=label_fontsize,
            fontweight="bold",
        )

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def compute_batch_intensity_stats(batch):
    c1 = batch["c1"].detach()
    c2 = batch["c2"].detach()

    assert c1.shape == c2.shape, "Expected c1 and c2 to have identical shapes"

    n_per_tensor = c1.numel()
    total_n = 2 * n_per_tensor
    assert total_n > 1, "Need at least 2 values to compute unbiased std"

    c1_sum = c1.sum()
    c2_sum = c2.sum()
    total_sum = c1_sum + c2_sum

    c1_sumsq = (c1 * c1).sum()
    c2_sumsq = (c2 * c2).sum()
    total_sumsq = c1_sumsq + c2_sumsq

    all_mean = total_sum / total_n
    all_var = (total_sumsq - (total_sum * total_sum) / total_n) / (total_n - 1)
    all_std = torch.sqrt(all_var)

    return {
        "c1_mean": c1.mean(),
        "c1_std": c1.std(),
        "c1_min": c1.min(),
        "c1_max": c1.max(),
        "c2_mean": c2.mean(),
        "c2_std": c2.std(),
        "c2_min": c2.min(),
        "c2_max": c2.max(),
        "all_mean": all_mean,
        "all_std": all_std,
        "all_min": torch.minimum(c1.min(), c2.min()),
        "all_max": torch.maximum(c1.max(), c2.max()),
    }


def log_batch_sanity_images(
    batch,
    key_prefix,
    max_samples,
    wandb_run,
    global_step,
    iteration,
):
    c1_batch = batch["c1"].detach().cpu()
    c2_batch = batch["c2"].detach().cpu()
    batch_size = c1_batch.shape[0]

    if max_samples is None or max_samples <= 0:
        n_pairs = batch_size
    else:
        n_pairs = min(max_samples, batch_size)

    positive_pairs = [(c1_batch[idx], c2_batch[idx]) for idx in range(n_pairs)]
    if "neg_idx" in batch:
        negative_indices = batch["neg_idx"].detach().cpu().tolist()[:n_pairs]
    else:
        negative_indices = [(idx + 1) % batch_size for idx in range(n_pairs)]
    negative_pairs = [
        (c1_batch[idx], c2_batch[negative_indices[idx]]) for idx in range(n_pairs)
    ]
    pairs = positive_pairs + negative_pairs
    pair_types = ["1"] * n_pairs + ["0"] * n_pairs

    pair_fig = _build_pair_grid_figure(
        pairs,
        pair_types,
        title=f"batch sanity pairs | iter={iteration}",
    )

    wandb_run.log(
        {
            f"{key_prefix}/pair_grid": wandb.Image(pair_fig),
            f"{key_prefix}/iteration": iteration,
            "trainer/global_step": global_step,
        }
    )

    plt.close(pair_fig)


def log_batch_viz(samplewise_info, batch, key, wandb_run, global_step):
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

    metric_keys = sorted(
        {metric_key for metrics in sample_metrics for metric_key in metrics.keys()}
    )

    columns = ["pair_id", "idx_1", "idx_2", "pair_type", "visualization", *metric_keys]
    table = wandb.Table(columns=columns)

    for idx, ((volume_1, volume_2), metrics) in enumerate(
        zip(volume_pairs, sample_metrics)
    ):
        idx_1 = int(indices_1[idx].item())
        idx_2 = int(indices_2[idx].item())
        pair_id = f"pair_{idx:02d}"
        pair_type = "positive" if idx_1 == idx_2 else "negative"

        fig = _build_pair_figure(volume_1, volume_2, idx)
        image = wandb.Image(fig)
        plt.close(fig)

        row = [pair_id, idx_1, idx_2, pair_type, image]
        for metric_key in metric_keys:
            value = metrics.get(metric_key, None)
            if value is None:
                row.append(None)
            else:
                assert isinstance(value, torch.Tensor), "Expected tensor metric values"
                assert value.numel() == 1, "Metric values must be scalar"
                row.append(float(value.detach().cpu().item()))

        table.add_data(*row)

    # how to display in wandb: https://github.com/wandb/wandb/issues/6286#issuecomment-2734616342
    wandb_run.log({key: table, "trainer/global_step": global_step})
