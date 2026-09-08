import torch
import torch.nn.functional as F


def union_window_sum(values, native_width, spacing):
    """sum each control cell's union of native voxel windows.

    cell k covers [k*q-left, k*q+q+right), clipped by zero padding.
    stride each separable pass so no dense local histogram is built.
    """
    assert spacing > 0 and native_width > 0
    assert all(size % spacing == 0 for size in values.shape[2:])
    width = native_width + spacing - 1
    left = native_width // 2
    right = native_width - 1 - left
    for axis in range(3):
        kernel = tuple(width if i == axis else 1 for i in range(3))
        stride = tuple(spacing if i == axis else 1 for i in range(3))
        padding = [0] * 6
        padding[2 * (2 - axis):2 * (2 - axis) + 2] = [left, right]
        values = F.avg_pool3d(F.pad(values, padding), kernel, stride=stride) * width
    return values


def union_window_extrema(values, mask, native_width, spacing):
    """compute masked extrema on exactly the same cell unions."""
    assert spacing > 0 and native_width > 0
    assert all(size % spacing == 0 for size in values.shape[2:])
    width = native_width + spacing - 1
    extrema = torch.cat((values, -values), 1).masked_fill(~mask, -torch.inf)
    left = native_width // 2
    right = native_width - 1 - left
    for axis in range(3):
        kernel = tuple(width if i == axis else 1 for i in range(3))
        stride = tuple(spacing if i == axis else 1 for i in range(3))
        padding = [0] * 6
        padding[2 * (2 - axis):2 * (2 - axis) + 2] = [left, right]
        extrema = F.max_pool3d(F.pad(extrema, padding, value=-torch.inf), kernel, stride=stride)
    maximum, negative_minimum = extrema.chunk(2, dim=1)
    return -negative_minimum, maximum
