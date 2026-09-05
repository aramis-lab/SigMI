from pathlib import Path

from composable_mapping import mappable
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn.functional as F

from eval.metrics.srwcr import SRWCRMetric, regional_costs, regional_features
from eval.metrics.srwcr_upstream.local_least_squares_error import (
    _extract_b_spline_features,
    _JointRegionalDensity,
    local_least_squares_error,
)
from eval.registration.mapping_utils import shift_with_zeros, tensor_to_mapping


ROOT = Path(__file__).parents[1]


def configuration():
    cfg = OmegaConf.load(ROOT / 'config/eval/metric/srwcr.yaml')
    cfg.num_bins = 8
    return cfg


def mapping(values, mask=None):
    return tensor_to_mapping(values, mask, torch.eye(4, dtype=torch.float64))


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def joint_histogram_reference(fixed, moving, fixed_mask, moving_mask, displacement, spacing):
    """form every bin pair explicitly and evaluate the full histogram formula."""
    results = []
    for channel in range(fixed.shape[1]):
        a, _ = _extract_b_spline_features(moving[:, channel:channel + 1], 8)
        b, centers = _extract_b_spline_features(fixed[:, channel:channel + 1], 8)
        a = shift_with_zeros(a * moving_mask, displacement).double()
        b = (b * fixed_mask).double()
        joint = (a[:, :, None] * b[:, None]).flatten(1, 2)
        # Independent dense sampling of the cubic spline at image voxels.
        size = 17
        r = (torch.arange(size, dtype=torch.float64) - (size - 1) / 2).abs() / 4
        kernel = torch.where(r < 1, 2 / 3 - r.square() + r.pow(3) / 2,
                             torch.where(r < 2, (2 - r).pow(3) / 6, 0))
        for axis in range(3):
            shape = [1, 1, 1]
            shape[axis] = size
            stride, padding = [1, 1, 1], [0, 0, 0]
            stride[axis] = 1
            padding[axis] = size // 2
            weight = kernel.reshape(1, 1, *shape).repeat(64, 1, 1, 1, 1)
            joint = F.conv3d(joint, weight, stride=stride, padding=padding, groups=64)
        joint = joint.reshape(1, 8, 8, *joint.shape[2:])
        joint = joint / joint.sum()
        mass = joint.sum((1, 2), keepdim=True)
        prab = joint / (mass + 1e-6)
        pra, prb = prab.sum(2, keepdim=True), prab.sum(1, keepdim=True)
        centers = centers[:, None].double()
        mean = (prb * centers).sum(2, keepdim=True)
        variance = (prb * centers.square()).sum(2, keepdim=True) - mean.square()
        conditional_mean = (prab * centers).sum(2, keepdim=True) / (pra + 1e-6)
        contribution = (joint * (centers.square() - conditional_mean.square())
                        / (variance + 1e-6)).sum((1, 2), keepdim=True)
        results.append((contribution / mass)[0, 0, 0])
    dense = torch.stack(results).mean(0)[None, None]
    return F.avg_pool3d(dense, spacing, stride=spacing)[0, 0]


@pytest.mark.parametrize('spacing', [2, 3, 4, 18])
def test_native_region_costs_match_full_joint_histograms(spacing):
    cfg = configuration()
    cfg.channel_mode = 'all'
    metric = SRWCRMetric(cfg)
    generator = torch.Generator().manual_seed(954)
    shape = (12, 24, 36) if spacing != 18 else (18, 36, 18)
    fixed = torch.rand((1, 2, *shape), generator=generator)
    moving = torch.rand(fixed.shape, generator=generator)
    fixed_mask = torch.rand((1, 1, *shape), generator=generator) > 0.2
    moving_mask = torch.rand((1, 1, *shape), generator=generator) > 0.2
    displacement = (-2, 1, -3)
    mesh = torch.zeros(3, 1)
    metric.cost_volume(0, mapping(fixed, fixed_mask), mapping(moving, moving_mask), mesh, spacing)
    actual = metric.local_costs(0, None, None, displacement, spacing)
    expected = joint_histogram_reference(
        fixed, moving, fixed_mask, moving_mask, displacement, spacing
    )
    assert actual.shape == tuple(size // spacing for size in shape)
    torch.testing.assert_close(actual.double(), expected, rtol=2e-5, atol=2e-5)


def test_region_mass_weighted_reduction_matches_upstream_scalar():
    generator = torch.Generator().manual_seed(956)
    fixed = torch.rand((1, 1, 13, 18, 23), generator=generator)
    moving = torch.rand(fixed.shape, generator=generator)
    mask = torch.rand(fixed.shape, generator=generator) > 0.2
    target = regional_features(fixed, mask, 8)
    source = regional_features(moving, mask, 8)
    kernel = _JointRegionalDensity._build_kernel(16, 4, fixed.device, fixed.dtype)
    costs, mass = regional_costs(target, source, (0, 0, 0), kernel, 4, 8, 4, 1e-6)
    actual = (costs * mass).sum() / mass.sum()
    expected = local_least_squares_error(
        mappable(moving, mask=mask), mappable(fixed, mask=mask), stride=4, n_bins=8
    ).squeeze()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_displacement_axes_and_cached_reverse_direction(axis):
    metric = SRWCRMetric(configuration())
    generator = torch.Generator().manual_seed(957)
    fixed = torch.rand((1, 1, 16, 20, 24), generator=generator)
    displacement = tuple(2 if i == axis else 0 for i in range(3))
    moving = shift_with_zeros(fixed, displacement)
    mask = shift_with_zeros(torch.ones_like(fixed, dtype=torch.bool), displacement)
    candidates = torch.cat([torch.zeros(3, 1), torch.eye(3)], dim=1)
    first, second = mapping(fixed), mapping(moving, mask)
    costs = metric.cost_volume(0, first, second, candidates, 2)
    assert costs[:, 4, 5, 6].argmin() == axis + 1
    reverse = metric.cost_volume(1, second, first, -candidates, 2)
    assert reverse[:, 4, 5, 6].argmin() == axis + 1
    assert metric.cost_feature_pairs[0][0] is metric.cost_feature_pairs[1][1]
    assert metric.cost_feature_pairs[0][1] is metric.cost_feature_pairs[1][0]
    metric.initialize_pair(first, second)
    assert metric.cost_feature_pairs == {}


def test_empty_regions_are_neutral_and_bin_batching_preserves_cost():
    cfg = configuration()
    metric = SRWCRMetric(cfg)
    generator = torch.Generator().manual_seed(958)
    fixed = torch.rand((1, 1, 16, 20, 24), generator=generator)
    moving = torch.rand(fixed.shape, generator=generator)
    mask = torch.zeros_like(fixed, dtype=torch.bool)
    mesh = torch.zeros(3, 1)
    empty = metric.cost_volume(0, mapping(fixed, mask), mapping(moving), mesh, 2)
    torch.testing.assert_close(empty, torch.ones_like(empty))
    # Include completely empty windows next to partly and fully supported ones.
    mask[:, :, :4] = True
    metric.initialize_pair(None, None)
    baseline = metric.cost_volume(0, mapping(fixed, mask), mapping(moving), mesh, 2)
    assert baseline.isfinite().all()
    torch.testing.assert_close(baseline[:, -2:], torch.ones_like(baseline[:, -2:]))
    for chunk_size in (1, 3, 8):
        cfg.local_cost.bin_chunk_size = chunk_size
        actual = SRWCRMetric(cfg).cost_volume(0, mapping(fixed, mask), mapping(moving), mesh, 2)
        torch.testing.assert_close(actual, baseline, rtol=2e-5, atol=2e-5)


def test_constant_full_image_fails_before_binning():
    metric = SRWCRMetric(configuration())
    values = torch.ones(1, 1, 4, 6, 8)
    with pytest.raises(AssertionError, match='non-constant'):
        metric.cost_volume(0, mapping(values), mapping(values), torch.zeros(3, 1), 2)
