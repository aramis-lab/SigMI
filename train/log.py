from pathlib import Path

import matplotlib.pyplot as plt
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


def _build_pair_figure(
    volume_1,
    volume_2,
    example_idx,
    pair_type,
    volume_1_deformed,
    volume_2_deformed,
):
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
                volume_deformed = (
                    volume_1_deformed if row_idx == 0 else volume_2_deformed
                )
                volume_label = f"Volume {row_idx + 1}"
                if volume_deformed:
                    volume_label = f"{volume_label} (deformed)"
                ax.text(
                    -0.35,
                    0.5,
                    volume_label,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=10,
                    fontweight="bold",
                )

    pair_type_label = pair_type.replace("_", " ").title()
    fig.suptitle(f"Volume Pair {example_idx}: {pair_type_label}", fontsize=12)
    fig.tight_layout()
    return fig


def _format_spacing(spacing_batch, idx):
    if spacing_batch is None:
        return None
    spacing = spacing_batch[idx]
    return ",".join(f"{float(v):.2f}" for v in spacing.tolist())


def _deformation_info(batch, idx):
    if "deform_sigma" not in batch:
        assert "deform_key_idx" not in batch
        return None, None

    sigma = float(batch["deform_sigma"][idx].item())
    key_idx = int(batch["deform_key_idx"][idx].item())
    if sigma == 0.0:
        return sigma, None
    assert key_idx in (0, 1), f"Unexpected deformed key index: {key_idx}"
    return sigma, ("c1", "c2")[key_idx]


def _mask_info(batch, idx, key):
    if "mask_scenario" not in batch:
        assert "mask_applied_to" not in batch
        assert "mask_valid_fraction_c1" not in batch
        assert "mask_valid_fraction_c2" not in batch
        return False, None, 1.0

    scenario_idx = int(batch["mask_scenario"][idx].item())
    scenario = {
        -1: None,
        0: "same_both",
        1: "one",
        2: "different_both",
    }[scenario_idx]
    applied_to = int(batch["mask_applied_to"][idx].item())
    key_bit = {"c1": 1, "c2": 2}[key]
    applied = bool(applied_to & key_bit)
    valid_fraction = float(batch[f"mask_valid_fraction_{key}"][idx].item())
    return applied, scenario if applied else None, valid_fraction


def _pair_type(label, idx_1, idx_2):
    """name a cell in the pair target matrix."""
    assert 0.0 <= label <= 1.0, f"Expected pair label in [0, 1], got {label}"
    if 0.0 < label < 1.0:
        return "mixed"
    if label == 1.0:
        return "positive" if idx_1 == idx_2 else "mixed"
    return "mixed" if idx_1 == idx_2 else "negative"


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
    ids = batch["id"].detach().cpu() if "id" in batch else None
    spacing = batch["spacing"].detach().cpu() if "spacing" in batch else None
    variants_c1 = batch.get("variant_c1", batch["variant"])
    variants_c2 = batch.get("variant_c2", batch["variant"])
    modalities_c1 = batch["modality_c1"]
    modalities_c2 = batch["modality_c2"]

    indices_1 = samplewise_info["indices_1"].detach().cpu()
    indices_2 = samplewise_info["indices_2"].detach().cpu()
    pair_c2 = samplewise_info["pair_c2"].detach().cpu()
    metrics = samplewise_info["metrics"]
    n_pairs = int(indices_1.shape[0])
    assert pair_c2.shape[0] == n_pairs
    batch_size = int(c1_batch.shape[0])
    assert n_pairs == batch_size**2, "Expected a flattened B by B pair matrix"

    if max_samples is None or max_samples <= 0:
        pair_indices = list(range(n_pairs))
    else:
        positive_pair_indices = torch.where(indices_1 == indices_2)[0]
        negative_pair_indices = torch.where(indices_1 != indices_2)[0]
        pair_indices = positive_pair_indices[:max_samples].tolist()
        pair_indices += negative_pair_indices[:max_samples].tolist()

    metric_keys = sorted(metrics.keys())

    columns = [
        "pair_id",
        "idx_1",
        "idx_2",
        "sample_id_1",
        "sample_id_2",
        "spacing_1",
        "spacing_2",
        "variant_1",
        "variant_2",
        "modality_c1",
        "modality_c2",
        "mask_applied_1",
        "mask_applied_2",
        "mask_type_1",
        "mask_type_2",
        "mask_valid_fraction_1",
        "mask_valid_fraction_2",
        "deform_sigma_1",
        "deform_sigma_2",
        "deformed_side_1",
        "deformed_side_2",
        "volume_1_deformed",
        "volume_2_deformed",
        "pair_type",
        "visualization",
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

        sample_id_1 = int(ids[idx_1].item()) if ids is not None else None
        sample_id_2 = int(ids[idx_2].item()) if ids is not None else None
        spacing_1 = _format_spacing(spacing, idx_1)
        spacing_2 = _format_spacing(spacing, idx_2)
        variant_1 = variants_c1[idx_1]
        variant_2 = variants_c2[idx_2]
        modality_c1 = modalities_c1[idx_1]
        modality_c2 = modalities_c2[idx_2]
        assert isinstance(variant_1, str)
        assert isinstance(variant_2, str)
        assert isinstance(modality_c1, str)
        assert isinstance(modality_c2, str)
        mask_applied_1, mask_type_1, mask_valid_fraction_1 = _mask_info(
            batch,
            idx_1,
            "c1",
        )
        mask_applied_2, mask_type_2, mask_valid_fraction_2 = _mask_info(
            batch,
            idx_2,
            "c2",
        )
        deform_sigma_1, deformed_side_1 = _deformation_info(batch, idx_1)
        deform_sigma_2, deformed_side_2 = _deformation_info(batch, idx_2)
        volume_1_deformed = deformed_side_1 == "c1"
        volume_2_deformed = deformed_side_2 == "c2"
        label = metrics["label"][pair_idx]
        assert isinstance(label, torch.Tensor), "Expected tensor pair labels"
        assert label.numel() == 1, "Pair labels must be scalar"
        pair_type = _pair_type(
            float(label.detach().cpu().item()),
            idx_1,
            idx_2,
        )

        fig = _build_pair_figure(
            c1_batch[idx_1],
            pair_c2[pair_idx],
            row_idx,
            pair_type,
            volume_1_deformed,
            volume_2_deformed,
        )
        image = wandb.Image(fig) if wandb_run is not None else None

        row = [
            pair_id,
            idx_1,
            idx_2,
            sample_id_1,
            sample_id_2,
            spacing_1,
            spacing_2,
            variant_1,
            variant_2,
            modality_c1,
            modality_c2,
            mask_applied_1,
            mask_applied_2,
            mask_type_1,
            mask_type_2,
            mask_valid_fraction_1,
            mask_valid_fraction_2,
            deform_sigma_1,
            deform_sigma_2,
            deformed_side_1,
            deformed_side_2,
            volume_1_deformed,
            volume_2_deformed,
            pair_type,
            image,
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
                "variant_1": variant_1,
                "variant_2": variant_2,
                "modality_c1": modality_c1,
                "modality_c2": modality_c2,
                "mask_applied_1": mask_applied_1,
                "mask_applied_2": mask_applied_2,
                "mask_type_1": mask_type_1,
                "mask_type_2": mask_type_2,
                "mask_valid_fraction_1": mask_valid_fraction_1,
                "mask_valid_fraction_2": mask_valid_fraction_2,
                "deform_sigma_1": deform_sigma_1,
                "deform_sigma_2": deform_sigma_2,
                "deformed_side_1": deformed_side_1,
                "deformed_side_2": deformed_side_2,
                "volume_1_deformed": volume_1_deformed,
                "volume_2_deformed": volume_2_deformed,
                "pair_type": pair_type,
            }
            for metric_key in metric_keys:
                metadata[metric_key] = row[columns.index(metric_key)]
            write_json(local_call_dir / f"{local_stem}.json", metadata)

        plt.close(fig)

    if wandb_run is not None:
        # how to display in wandb: https://github.com/wandb/wandb/issues/6286#issuecomment-2734616342
        wandb_run.log(
            {
                f"{key_prefix}/pair_table": table,
                f"{key_prefix}/iteration": iteration,
                "trainer/global_step": global_step,
            }
        )
