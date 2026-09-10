"""explicit per-window MONAI reference for local histogram validation."""
from itertools import product

import torch

from eval.metrics.cost_volume import enumerate_cost_volume
from eval.registration.mapping_utils import sample_image_pair_and_masks, shift_with_zeros


def reference_local_costs(metric, direction_index, fixed, moving, displacement, sampling_spacing):
    first, second, fm, mm, _ = sample_image_pair_and_masks(fixed, moving, metric.channel_mode)
    return reference_tensor_costs(metric, first, second, fm, mm, displacement, sampling_spacing)


def reference_cost_volume(metric, direction_index, fixed, moving, displacement_mesh, sampling_spacing):
    return enumerate_cost_volume(
        lambda *args, **kwargs: reference_local_costs(metric, *args, **kwargs),
        direction_index, fixed, moving, displacement_mesh, sampling_spacing,
    )


def reference_tensor_costs(metric, first, second, fm, mm, displacement, spacing):
    """apply the scalar metric independently to each masked control-cell union."""
    assert all(n % spacing == 0 for n in first.shape[2:])
    first, second = first.float(), shift_with_zeros(second.float(), displacement)
    mask = fm & shift_with_zeros(mm, displacement)
    shape = tuple(n // spacing for n in first.shape[2:])
    scores = first.new_full((first.shape[1], *shape), metric.empty_cost)
    radius = metric.cost_patch_size // 2
    for center in product(*(range(n) for n in shape)):
        patch = tuple(slice(max(0, k*spacing-radius), min(n, k*spacing+spacing+radius))
                      for k, n in zip(center, first.shape[2:]))
        valid = mask[(0, 0, *patch)]
        for c in range(first.shape[1]):
            a, b = first[(0, c, *patch)][valid], second[(0, c, *patch)][valid]
            if a.numel() == 0 or a.amax() == a.amin() or b.amax() == b.amin():
                continue
            scores[(c, *center)] = (
                metric._pair_loss(b[None], a[None]) if metric.name == "nmi"
                else metric.upstream(b[None], a[None])
            )
    return scores.mean(0)
