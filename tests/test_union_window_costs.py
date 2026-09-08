import torch

from itertools import product

import pytest

from eval.metrics.factory import build_metric
from eval.metrics.srwcr_upstream.local_least_squares_error import _extract_b_spline_features
from eval.metrics.union_windows import union_window_sum, union_window_extrema
from eval.registration.mapping_utils import shift_with_zeros
from pathlib import Path
from omegaconf import OmegaConf
from eval.registration.mapping_utils import tensor_to_mapping, axis_aligned_nifti_affine


def config(name):
    cfg = OmegaConf.load(Path(__file__).parents[1] / "config/eval/metric" / f"{name}.yaml")
    cfg.num_bins = 8
    return cfg


def mapping(values, mask):
    return tensor_to_mapping(values, mask, axis_aligned_nifti_affine(torch.ones(3)))



@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def slices(index, shape, width, spacing):
    left, right = width // 2, width - 1 - width // 2
    return tuple(slice(max(0, k * spacing - left), min(n, (k + 1) * spacing + right))
                 for k, n in zip(index, shape))


@pytest.mark.parametrize("width", (3, 4, 9, 16))
@pytest.mark.parametrize("spacing", (1, 2, 3))
def test_union_sums_and_extrema_match_explicit_voxel_unions(width, spacing):
    torch.manual_seed(573)
    values = torch.rand(1, 2, 6, 9, 12) if spacing == 3 else torch.rand(1, 2, 4, 6, 8)
    mask = torch.rand_like(values[:, :1]) > 0.3
    actual = union_window_sum(values * mask, width, spacing)
    low, high = union_window_extrema(values, mask, width, spacing)
    for index in product(*[range(n) for n in actual.shape[2:]]):
        region = (slice(None), slice(None), *slices(index, values.shape[2:], width, spacing))
        support = mask[region].expand_as(values[region])
        reference = (values[region] * support).sum((2, 3, 4))
        torch.testing.assert_close(actual[(slice(None), slice(None), *index)], reference)
        for channel in range(2):
            selected = values[region][0, channel][support[0, channel]]
            if selected.numel():
                torch.testing.assert_close(low[(0, channel, *index)], selected.min())
                torch.testing.assert_close(high[(0, channel, *index)], selected.max())


@pytest.mark.parametrize("displacement", ((0, 0, 0), (-2, 0, 2)))
def test_srwcr_union_matches_explicit_single_joint_histogram(displacement):
    cfg = config("srwcr")
    cfg.channel_mode = "all"
    cfg.window_stride = 1
    metric = build_metric(cfg, None)
    torch.manual_seed(574)
    first = torch.rand(1, 2, 6, 8, 10)
    second = torch.rand_like(first)
    mask_a = torch.rand_like(first[:, :1]) > 0.2
    mask_b = torch.rand_like(mask_a.float()) > 0.2
    mesh = -torch.tensor(displacement, dtype=torch.float32)[:, None] / 2
    actual = metric.cost_volume(0, mapping(first, mask_a), mapping(second, mask_b), mesh, 2)[0]
    support = mask_a & shift_with_zeros(mask_b, displacement)
    expected = torch.zeros_like(actual)
    for channel in range(2):
        wb, centers = _extract_b_spline_features(first[:, channel:channel + 1], cfg.num_bins)
        wa, _ = _extract_b_spline_features(second[:, channel:channel + 1], cfg.num_bins)
        wa = shift_with_zeros(wa, displacement)
        centers = centers.flatten()
        for index in product(*[range(n) for n in actual.shape]):
            patch = slices(index, first.shape[2:], 4 * cfg.window_stride, 2)
            valid = support[(0, 0, *patch)]
            a = wa[(0, slice(None), *patch)][:, valid]
            b = wb[(0, slice(None), *patch)][:, valid]
            joint = a @ b.T
            if joint.sum() == 0:
                expected[index] += metric.empty_cost / 2
                continue
            joint = joint / joint.sum()
            probability = joint / (joint.sum() + metric.epsilon)
            pa, pb = probability.sum(1), probability.sum(0)
            mean = (pb * centers).sum()
            variance = (pb * centers.square()).sum() - mean.square()
            conditional = (probability * centers[None]).sum(1) / (pa + metric.epsilon)
            score = (joint * (centers[None].square() - conditional[:, None].square())
                     / (variance + metric.epsilon)).sum()
            expected[index] += score / 2
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
