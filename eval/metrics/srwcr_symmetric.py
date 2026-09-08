# MIT License
#
# Copyright (c) 2023 Joel Honkamaa
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""extend the vendored SRWCR objective to differentiate both midpoint images.

The objective retains the LoCoR authors' released SRWCR equations. The regional
histogram is evaluated once, with a shared adjoint for both inputs.
"""

from composable_mapping import MappableTensor
from composable_mapping.util import combine_optional_masks
import torch
from torch import Tensor
from torch.autograd import Function

from eval.metrics.srwcr_upstream.local_least_squares_error import (
    _extract_b_spline_features,
    _JointRegionalDensity as UpstreamRegionalDensity,
)


class JointRegionalDensity(Function):
    """build one histogram and backpropagate through both intensity-bin inputs."""

    @staticmethod
    def forward(first, second, stride):
        kernel = UpstreamRegionalDensity._build_kernel(
            4 * stride, stride, first.device, first.dtype,
        )
        shape = tuple(size // stride + 1 for size in first.shape[2:])
        histogram = first.new_empty((first.shape[0], first.shape[1], second.shape[1], *shape))
        for index in range(first.shape[1]):
            histogram[:, index] = UpstreamRegionalDensity._spatially_separable_conv(
                first[:, index:index + 1] * second,
                kernel, stride, 2 * stride, (0, 1, 2),
            )
        return histogram

    @staticmethod
    def setup_context(ctx, inputs, output):
        first, second, stride = inputs
        ctx.stride = stride
        ctx.save_for_backward(first, second)

    @staticmethod
    def backward(ctx, output_gradient):
        first, second = ctx.saved_tensors
        first_needed, second_needed, _ = ctx.needs_input_grad
        first_gradient = torch.empty_like(first) if first_needed else None
        second_gradient = torch.zeros_like(second) if second_needed else None
        stride = ctx.stride
        kernel = UpstreamRegionalDensity._build_kernel(
            4 * stride, stride, first.device, first.dtype,
        )
        for index in range(first.shape[1]):
            # H[a,b] = spatial_sum(first[a] * second[b]). Apply the
            # spatial adjoint once, then the product rule for both inputs.
            product_gradient = UpstreamRegionalDensity._spatially_separable_transposed_conv(
                output_gradient[:, index], kernel, stride, 2 * stride,
                (0, 1, 2), first.shape[2:],
            )
            if first_needed:
                first_gradient[:, index] = (product_gradient * second).sum(dim=1)
            if second_needed:
                second_gradient.add_(product_gradient * first[:, index:index + 1])
        return first_gradient, second_gradient, None


def joint_regional_density(first, second, stride):
    """compute one regional joint histogram with both input gradients."""
    return JointRegionalDensity.apply(first, second, stride)


def differentiable_local_least_squares_error(
    source_sampled: MappableTensor,
    target_sampled: MappableTensor,
    stride: int,
    n_bins: int,
) -> Tensor:
    """evaluate the released SRWCR objective with both image gradients."""
    source_image, source_mask = source_sampled.generate(generate_missing_mask=False)
    target_image, target_mask = target_sampled.generate(generate_missing_mask=False)
    mask = combine_optional_masks(source_mask, target_mask)
    source_probs, _bin_centers_a = _extract_b_spline_features(source_image, n_control_points=n_bins)
    target_probs, bin_centers_b = _extract_b_spline_features(target_image, n_control_points=n_bins)
    bin_centers_b = bin_centers_b[:, None, :]
    if mask is not None:
        source_probs = source_probs * mask
        target_probs = target_probs * mask

    joint_probabilities = joint_regional_density(
        source_probs,
        target_probs,
        stride=stride,
    )
    joint_probabilities = joint_probabilities / joint_probabilities.sum()
    eps = 1e-6
    n_dims = len(source_sampled.spatial_shape)
    prab = joint_probabilities / (joint_probabilities.sum(dim=(1, 2), keepdim=True) + eps)
    pra = prab.sum(dim=2, keepdim=True)
    prb = prab.sum(dim=1, keepdim=True)

    mur = (prb * bin_centers_b).sum(dim=2, keepdim=True)
    sigmar = (prb * bin_centers_b**2).sum(dim=2, keepdim=True) - mur**2

    mur_a = (prab * bin_centers_b).sum(dim=2, keepdim=True) / (pra + eps)
    srwcr = (joint_probabilities * (bin_centers_b**2 - mur_a**2) / (sigmar + eps)).sum(
        dim=tuple(range(1, 3 + n_dims))
    )

    return srwcr

