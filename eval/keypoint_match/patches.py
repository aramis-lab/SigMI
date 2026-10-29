import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import map_coordinates


def centered_patch(image, center, size):
    """sample a centered patch, retaining an explicit out-of-image padding mask."""
    offsets = np.arange(size) - size // 2
    grid = np.stack(np.meshgrid(offsets, offsets, offsets, indexing='ij')) + np.asarray(center)[:, None, None, None]
    valid = ((grid >= 0) & (grid <= (np.array(image.shape) - 1)[:, None, None, None])).all(axis=0)
    return map_coordinates(image, grid, order=1, mode='constant', cval=0., prefilter=False), valid


def visualize_patches(source, target, query, truth, ranked, scores, errors, path, cfg, case, landmark):
    """compare ranked image patches with shared grayscale and marked padding."""
    size, count = cfg.visualization.patch_size, cfg.visualization.patch_ranks
    assert cfg.visualization.display_normalization == "whole_volume_minmax"
    source = (source-source.min())/(source.max()-source.min())
    target = (target-target.min())/(target.max()-target.min())
    centers = [query, truth, *ranked[:count]]
    patches = [centered_patch(source if i == 0 else target, center, size) for i, center in enumerate(centers)]
    vmin, vmax = 0., 1.
    fig, axes = plt.subplots(3, len(patches), figsize=(19, 9))
    for col, (patch, valid) in enumerate(patches):
        score_name = 'PMI' if cfg.method == 'sigmi' else '-L2'
        label = 'SOURCE query' if col == 0 else 'GT reference (not ranked)' if col == 1 else f'Rank {col-1} | {score_name} {scores[col-2]:.4g}'
        if col >= 2:
            label += '\n' + ' / '.join(f'{name}: {value[col-2]:.2f}' for name, value in errors.items())
        axes[0, col].set_title(label, fontsize=8)
        for row, axis in enumerate([2, 1, 0]):
            ax = axes[row, col]
            ax.imshow(np.take(patch, size//2, axis=axis).T, origin='lower', cmap='gray', vmin=vmin, vmax=vmax)
            padding = ~np.take(valid, size//2, axis=axis).T
            overlay = np.zeros((*padding.shape, 4)); overlay[padding] = [1, 0, 1, .65]
            ax.imshow(overlay, origin='lower')
            for rf, color in zip(cfg.visualization.rf_outlines, ['cyan', 'yellow']):
                ax.add_patch(Rectangle(((size-rf)/2-.5, (size-rf)/2-.5), rf, rf, fill=False, edgecolor=color, linewidth=.8))
            ax.plot(size//2, size//2, 'r+', markersize=4)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(['Axial XY', 'Coronal XZ', 'Sagittal YZ'][row])
    fig.suptitle(f'{cfg.visualization.method_label} | {case} | landmark {landmark} | registered template-grid patches\n33³ outer extent; cyan RF9, yellow RF17; magenta = zero padding; whole-image minmax display, shared grayscale 0–1; trilinear query/GT centering', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(path, dpi=cfg.visualization.patch_dpi); plt.close(fig)
