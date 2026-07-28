import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.offline_logging import save_figure


DEFORMATION_LABELS = {
    "translation": ("translation offset (voxels)", "metric loss"),
    "rotation": ("rotation angle (degrees)", "metric loss"),
    "nonlinear": ("control-point magnitude (voxels)", "metric loss"),
    "nonlinear_single": ("center control-point magnitude (voxels)", "metric loss"),
}


def _curve_points(rows, deformation_type):
    selected = [row for row in rows if row["deformation_type"] == deformation_type]
    selected.sort(key=lambda row: row["step_index"])
    return (
        [row["step_index"] for row in selected],
        [row["nominal_strength"] for row in selected],
        [row["score"] for row in selected],
    )


def _set_strength_ticks(ax, positions, strengths):
    """show configured strengths at evenly spaced curve positions."""
    assert len(positions) == len(strengths)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [f"{strength:.4g}" for strength in strengths],
        rotation=45,
        ha="right",
    )


def save_sample_curves(path, rows, sample_id):
    """plot all controlled loss responses for one positive pair."""
    deformation_types = list(dict.fromkeys(row["deformation_type"] for row in rows))
    fig, axes = plt.subplots(
        1,
        len(deformation_types),
        figsize=(5 * len(deformation_types), 4),
        squeeze=False,
    )
    for ax, deformation_type in zip(axes[0], deformation_types):
        positions, strengths, scores = _curve_points(rows, deformation_type)
        x_label, y_label = DEFORMATION_LABELS[deformation_type]
        ax.plot(positions, scores, marker="o", linewidth=1.5)
        _set_strength_ticks(ax, positions, strengths)
        ax.set_title(deformation_type)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"sample {sample_id}")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_figure(fig, path)
    plt.close(fig)


def save_aggregate_curves(path, rows):
    """plot thin sample curves plus the macro median response."""
    deformation_types = list(dict.fromkeys(row["deformation_type"] for row in rows))
    fig, axes = plt.subplots(
        1,
        len(deformation_types),
        figsize=(5 * len(deformation_types), 4),
        squeeze=False,
    )
    sample_ids = list(dict.fromkeys(row["sample_id"] for row in rows))
    for ax, deformation_type in zip(axes[0], deformation_types):
        for sample_id in sample_ids:
            sample_rows = [
                row
                for row in rows
                if row["sample_id"] == sample_id
                and row["deformation_type"] == deformation_type
            ]
            if len(sample_rows) == 0:
                continue
            positions, _, scores = _curve_points(sample_rows, deformation_type)
            ax.plot(positions, scores, color="tab:blue", alpha=0.15, linewidth=1.0)

        step_indices = sorted(
            {
                row["step_index"]
                for row in rows
                if row["deformation_type"] == deformation_type
            }
        )
        strengths = []
        median_scores = []
        lower_scores = []
        upper_scores = []
        for step_index in step_indices:
            step_rows = [
                row
                for row in rows
                if row["deformation_type"] == deformation_type
                and row["step_index"] == step_index
            ]
            nominal_strengths = {
                float(row["nominal_strength"]) for row in step_rows
            }
            assert len(nominal_strengths) == 1
            strengths.append(nominal_strengths.pop())
            step_scores = np.asarray([row["score"] for row in step_rows])
            median_scores.append(float(np.median(step_scores)))
            lower_scores.append(float(np.quantile(step_scores, 0.25)))
            upper_scores.append(float(np.quantile(step_scores, 0.75)))
        ax.fill_between(
            step_indices,
            lower_scores,
            upper_scores,
            color="black",
            alpha=0.15,
            label="cross-sample IQR",
        )
        ax.plot(
            step_indices,
            median_scores,
            color="black",
            marker="o",
            linewidth=2.0,
            label="cross-sample median",
        )
        _set_strength_ticks(ax, step_indices, strengths)
        x_label, y_label = DEFORMATION_LABELS[deformation_type]
        ax.set_title(deformation_type)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def _mid_slices(image):
    image = torch.as_tensor(image).detach().cpu().numpy()[0]
    return [
        image[image.shape[0] // 2, :, :],
        image[:, image.shape[1] // 2, :],
        image[:, :, image.shape[2] // 2],
    ]


def _display_limits(images):
    values = np.concatenate(
        [torch.as_tensor(image).detach().cpu().numpy().reshape(-1) for image in images]
    )
    return float(np.quantile(values, 0.01)), float(np.quantile(values, 0.99))


def save_deformation_montage(path, sample, strongest_deformations):
    """show matching inputs and the strongest moving-patch deformation."""
    images = [
        ("fixed c1", sample["fixed"]),
        ("matching c2", sample["moving"]),
        *[
            (deformation_type, image)
            for deformation_type, image in strongest_deformations.items()
        ],
    ]
    vmin, vmax = _display_limits([image for _, image in images])
    fig, axes = plt.subplots(
        3,
        len(images),
        figsize=(3 * len(images), 8),
        squeeze=False,
    )
    plane_names = ("yz", "xz", "xy")
    for column, (name, image) in enumerate(images):
        for row, (plane_name, image_slice) in enumerate(
            zip(plane_names, _mid_slices(image))
        ):
            ax = axes[row, column]
            ax.imshow(image_slice, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
            if row == 0:
                ax.set_title(name)
            if column == 0:
                ax.set_ylabel(plane_name)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def save_strength_sequence(
    path,
    fixed,
    deformation_type,
    rows,
    moving_patches,
):
    """show fixed context and every moving strength with its measured loss."""
    assert len(rows) == len(moving_patches), "each curve point needs one moving patch"
    x_label, _ = DEFORMATION_LABELS[deformation_type]
    images = [fixed, *moving_patches]
    vmin, vmax = _display_limits(images)
    fig, axes = plt.subplots(
        3,
        len(images),
        figsize=(2.6 * len(images), 7.5),
        squeeze=False,
    )
    plane_names = ("yz", "xz", "xy")
    column_titles = ["fixed c1"]
    for row in rows:
        if deformation_type in ("nonlinear", "nonlinear_single"):
            column_titles.append(
                f"BE={row['deformation_strength']:.3g}\n"
                f"CP={row['nominal_strength']:.3g} vox\n"
                f"dense RMS={row['dense_displacement_rms_voxels']:.3g} vox\n"
                f"loss={row['score']:.4g}"
            )
        else:
            column_titles.append(
                f"{row['deformation_strength']:.4g}\nloss={row['score']:.4g}"
            )
    for column, (title, image) in enumerate(zip(column_titles, images)):
        for row_index, (plane_name, image_slice) in enumerate(
            zip(plane_names, _mid_slices(image))
        ):
            ax = axes[row_index, column]
            ax.imshow(image_slice, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
            if row_index == 0:
                ax.set_title(title, fontsize=9)
            if column == 0:
                ax.set_ylabel(plane_name)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{deformation_type}: columns show {x_label}")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    save_figure(fig, path)
    plt.close(fig)
