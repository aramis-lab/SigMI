from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from train.data_transforms import AdjacentPatchesB, RandomNonOverlappingPatchesB


VOLUME_SIZE = (178, 310, 97)
PATCH_SIZE = (32, 32, 32)
N_PATCHES = 4
N_SAMPLES = 24
SEED = 0
OUTPUT_DIR = Path("tmp_figures/patch_sampling")


def _boxes_overlap(left_start, right_start):
    left_end = tuple(start + size for start, size in zip(left_start, PATCH_SIZE))
    right_end = tuple(start + size for start, size in zip(right_start, PATCH_SIZE))
    return all(
        left_start[axis] < right_end[axis] and right_start[axis] < left_end[axis]
        for axis in range(3)
    )


def _assert_non_overlapping(starts):
    for left_idx, left_start in enumerate(starts):
        for right_start in starts[left_idx + 1 :]:
            assert not _boxes_overlap(left_start, right_start), (
                f"overlap between {left_start} and {right_start}"
            )


def _draw_projection(ax, starts, dim_a, dim_b, title):
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, len(starts)))
    ax.set_xlim(0, VOLUME_SIZE[dim_b])
    ax.set_ylim(VOLUME_SIZE[dim_a], 0)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel(f"dim {dim_b}")
    ax.set_ylabel(f"dim {dim_a}")
    ax.add_patch(
        patches.Rectangle(
            (0, 0),
            VOLUME_SIZE[dim_b],
            VOLUME_SIZE[dim_a],
            fill=False,
            edgecolor="black",
            linewidth=1.5,
        )
    )
    for patch_idx, start in enumerate(starts):
        ax.add_patch(
            patches.Rectangle(
                (start[dim_b], start[dim_a]),
                PATCH_SIZE[dim_b],
                PATCH_SIZE[dim_a],
                facecolor=colors[patch_idx],
                edgecolor="black",
                alpha=0.55,
                linewidth=1.0,
            )
        )
        ax.text(
            start[dim_b] + PATCH_SIZE[dim_b] / 2.0,
            start[dim_a] + PATCH_SIZE[dim_a] / 2.0,
            str(patch_idx),
            ha="center",
            va="center",
            fontsize=9,
            color="black",
        )


def _box_edges(start, size):
    z0, y0, x0 = start
    dz, dy, dx = size
    x1 = x0 + dx
    y1 = y0 + dy
    z1 = z0 + dz
    corners = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    edge_indices = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    return [(corners[left], corners[right]) for left, right in edge_indices]


def _draw_wire_box(ax, start, size, color, linewidth, alpha):
    for left, right in _box_edges(start, size):
        ax.plot(
            [left[0], right[0]],
            [left[1], right[1]],
            [left[2], right[2]],
            color=color,
            linewidth=linewidth,
            alpha=alpha,
        )


def _draw_3d_wire_volume(ax, starts):
    ax.set_title("3d wire view")
    ax.set_xlim(0, VOLUME_SIZE[2])
    ax.set_ylim(0, VOLUME_SIZE[1])
    ax.set_zlim(0, VOLUME_SIZE[0])
    ax.set_xlabel("dim 2")
    ax.set_ylabel("dim 1")
    ax.set_zlabel("dim 0")
    ax.set_box_aspect((VOLUME_SIZE[2], VOLUME_SIZE[1], VOLUME_SIZE[0]))
    ax.view_init(elev=22, azim=-55)

    _draw_wire_box(
        ax=ax,
        start=(0, 0, 0),
        size=VOLUME_SIZE,
        color="lightskyblue",
        linewidth=0.8,
        alpha=0.55,
    )
    for patch_idx, start in enumerate(starts):
        _draw_wire_box(
            ax=ax,
            start=start,
            size=PATCH_SIZE,
            color="blue",
            linewidth=1.8,
            alpha=0.9,
        )
        center = tuple(start[axis] + PATCH_SIZE[axis] / 2.0 for axis in range(3))
        ax.text(
            center[2],
            center[1],
            center[0],
            str(patch_idx),
            color="black",
            fontsize=9,
        )


def _save_sample(strategy, sample_idx, starts):
    _assert_non_overlapping(starts)
    fig = plt.figure(figsize=(12, 9), constrained_layout=True)
    ax_3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax_01 = fig.add_subplot(2, 2, 2)
    ax_02 = fig.add_subplot(2, 2, 3)
    ax_12 = fig.add_subplot(2, 2, 4)

    _draw_3d_wire_volume(ax_3d, starts)
    _draw_projection(ax_01, starts, 0, 1, "dims 0/1")
    _draw_projection(ax_02, starts, 0, 2, "dims 0/2")
    _draw_projection(ax_12, starts, 1, 2, "dims 1/2")
    fig.suptitle(
        f"{strategy} sample {sample_idx:03d} | "
        f"volume={VOLUME_SIZE} patch={PATCH_SIZE} n={N_PATCHES}"
    )
    out_path = OUTPUT_DIR / strategy / f"{sample_idx:03d}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def _make_transform(strategy):
    if strategy == "random_non_overlapping":
        transform = RandomNonOverlappingPatchesB(
            keys=["image"],
            patch_size=PATCH_SIZE,
            count=N_PATCHES,
            lazy=True,
        )
    elif strategy == "adjacent":
        transform = AdjacentPatchesB(
            keys=["image"],
            patch_size=PATCH_SIZE,
            count=N_PATCHES,
            lazy=True,
        )
    else:
        raise ValueError(f"unsupported strategy {strategy}")
    transform.set_random_state(seed=SEED)
    return transform


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for strategy in ["random_non_overlapping", "adjacent"]:
        transform = _make_transform(strategy)
        for sample_idx in range(N_SAMPLES):
            starts = transform._sample_starts(VOLUME_SIZE, N_PATCHES)
            out_path = _save_sample(strategy, sample_idx, starts)
            print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
