from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import torch

from utils.offline_logging import save_figure


def _bounding_box(mask):
    """return the tight xyz box around one nonempty boolean volume."""
    coordinates = mask.nonzero(as_tuple=False)
    assert coordinates.shape[0] > 0, "DeepMI visualization needs mask overlap"
    start = coordinates.amin(dim=0)
    stop = coordinates.amax(dim=0) + 1
    return tuple(
        slice(int(start[axis]), int(stop[axis]))
        for axis in range(3)
    )


def _crop_volume(tensor, spatial_slices):
    return tensor[(0, 0, *spatial_slices)].detach().cpu().numpy()


def _center_slices(volume):
    return (
        volume[volume.shape[0] // 2, :, :].T,
        volume[:, volume.shape[1] // 2, :].T,
        volume[:, :, volume.shape[2] // 2].T,
    )


def _mask_contour(ax, mask, color, linestyle):
    if mask.any() and not mask.all():
        ax.contour(
            mask.astype(np.float32),
            levels=[0.5],
            colors=[color],
            linewidths=1.1,
            linestyles=linestyle,
            origin="lower",
        )


def _mask_overlay(ax, mask, color):
    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[..., :3] = to_rgb(color)
    overlay[..., 3] = 0.14 * mask
    ax.imshow(overlay, origin="lower")


def save_deepmi_stage_images(
    visualization_dir,
    fixed,
    warped_moving,
    fixed_mask,
    warped_moving_mask,
    spacing_xyz,
):
    """dump the complete overlap crop and a compact orthogonal-slice view."""
    visualization_dir = Path(visualization_dir)
    assert visualization_dir.is_dir()
    assert fixed.shape == warped_moving.shape
    assert fixed_mask.shape == warped_moving_mask.shape == (
        fixed.shape[0],
        1,
        *fixed.shape[2:],
    )
    assert len(spacing_xyz) == 3
    valid_mask = fixed_mask & warped_moving_mask
    spatial_slices = _bounding_box(valid_mask[0, 0])
    fixed_crop = _crop_volume(fixed, spatial_slices)
    moving_crop = _crop_volume(warped_moving, spatial_slices)
    fixed_mask_crop = _crop_volume(fixed_mask, spatial_slices)
    moving_mask_crop = _crop_volume(warped_moving_mask, spatial_slices)
    valid_mask_crop = fixed_mask_crop & moving_mask_crop
    np.savez_compressed(
        visualization_dir / "overlap_crop.npz",
        fixed=fixed_crop,
        warped_moving=moving_crop,
        fixed_mask=fixed_mask_crop,
        warped_moving_mask=moving_mask_crop,
        valid_mask=valid_mask_crop,
        bbox_start=np.asarray([axis.start for axis in spatial_slices]),
        bbox_stop=np.asarray([axis.stop for axis in spatial_slices]),
        spacing_xyz=np.asarray(spacing_xyz, dtype=np.float32),
    )

    fixed_slices = _center_slices(fixed_crop)
    moving_slices = _center_slices(moving_crop)
    fixed_mask_slices = _center_slices(fixed_mask_crop)
    moving_mask_slices = _center_slices(moving_mask_crop)
    fig, axes = plt.subplots(3, 2, figsize=(8, 11), squeeze=False)
    for row, plane in enumerate(("x", "y", "z")):
        for column, (name, image_slice) in enumerate(
            (("fixed", fixed_slices[row]), ("warped moving", moving_slices[row]))
        ):
            ax = axes[row, column]
            ax.imshow(image_slice, cmap="gray", origin="lower")
            _mask_overlay(ax, fixed_mask_slices[row], color="#00e5ff")
            _mask_overlay(ax, moving_mask_slices[row], color="#ff2bd6")
            _mask_contour(
                ax,
                fixed_mask_slices[row],
                color="#00e5ff",
                linestyle="solid",
            )
            _mask_contour(
                ax,
                moving_mask_slices[row],
                color="#ff2bd6",
                linestyle="dashed",
            )
            ax.set_title(f"{name} | {plane}-center")
            ax.axis("off")
    spacing_text = ", ".join(f"{float(value):.3g}" for value in spacing_xyz)
    fig.suptitle(
        f"spacing xyz: [{spacing_text}] | "
        "cyan: fixed mask | magenta: warped moving mask"
    )
    fig.tight_layout()
    save_figure(fig, visualization_dir / "overlap_crop.png")
    plt.close(fig)


def save_deepmi_patch_pairs(
    visualization_dir,
    fixed_patches,
    moving_patches,
    valid_mask_patches,
    patch_slices,
):
    """dump exact sampled model patches and an orthogonal-slice montage."""
    visualization_dir = Path(visualization_dir)
    assert visualization_dir.is_dir()
    assert fixed_patches.shape == moving_patches.shape
    assert valid_mask_patches.shape == (
        fixed_patches.shape[:1] + (1,) + fixed_patches.shape[2:]
    )
    assert fixed_patches.shape[0] == len(patch_slices)
    fixed_patches = fixed_patches.detach().cpu()
    moving_patches = moving_patches.detach().cpu()
    valid_mask_patches = valid_mask_patches.detach().cpu().bool()
    np.savez_compressed(
        visualization_dir / "patch_pairs.npz",
        fixed=fixed_patches.numpy(),
        warped_moving=moving_patches.numpy(),
        valid_mask=valid_mask_patches.numpy(),
        patch_starts=np.asarray(
            [[axis.start for axis in patch] for patch in patch_slices]
        ),
        patch_stops=np.asarray(
            [[axis.stop for axis in patch] for patch in patch_slices]
        ),
    )

    n_patches = int(fixed_patches.shape[0])
    fig, axes = plt.subplots(
        n_patches,
        6,
        figsize=(15, 2.4 * n_patches),
        squeeze=False,
    )
    column_names = (
        "fixed x",
        "moving x",
        "fixed y",
        "moving y",
        "fixed z",
        "moving z",
    )
    for patch_index in range(n_patches):
        fixed_slices = _center_slices(fixed_patches[patch_index, 0].numpy())
        moving_slices = _center_slices(moving_patches[patch_index, 0].numpy())
        mask_slices = _center_slices(valid_mask_patches[patch_index, 0].numpy())
        for plane_index in range(3):
            for image_offset, image_slices in enumerate(
                (fixed_slices, moving_slices)
            ):
                column = 2 * plane_index + image_offset
                ax = axes[patch_index, column]
                ax.imshow(image_slices[plane_index], cmap="gray", origin="lower")
                _mask_overlay(
                    ax,
                    mask_slices[plane_index],
                    color="#ffd54f",
                )
                _mask_contour(
                    ax,
                    mask_slices[plane_index],
                    color="#ffd54f",
                    linestyle="solid",
                )
                if patch_index == 0:
                    ax.set_title(column_names[column])
                ax.axis("off")
        axes[patch_index, 0].set_ylabel(f"pair {patch_index}")
    fig.suptitle("exact DeepMI patch pairs | yellow: common-valid mask")
    fig.tight_layout()
    save_figure(fig, visualization_dir / "patch_pairs.png")
    plt.close(fig)
