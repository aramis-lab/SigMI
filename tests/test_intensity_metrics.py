import hashlib
from itertools import product
from pathlib import Path

from composable_mapping import mappable
from hydra import compose, initialize_config_dir
from monai.losses import GlobalMutualInformationLoss
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn.functional as F

from eval.metrics import intensity
from eval.metrics.exceptions import (
    EmptyMetricOverlapError,
    InvalidMetricSupportError,
)
from eval.metrics.factory import build_metric
from eval.metrics.srwcr_upstream.local_least_squares_error import local_least_squares_error
from eval.metrics.upstream_parity import UPSTREAM_HASHES
from eval.registration.mapping_utils import (
    axis_aligned_nifti_affine,
    identity_mapping_filter,
    mapping_values,
    mapping_from_values,
    shift_with_zeros,
    tensor_to_mapping,
)
from eval.registration.solvers.factory import build_solver


ROOT = Path(__file__).parents[1]
NAMES = ("local_ncc", "mattes_mi", "nmi", "srwcr")


def config(name):
    cfg = OmegaConf.load(ROOT / "config/eval/metric" / f"{name}.yaml")
    # Small histograms keep the spatial cost-volume reference tests cheap.
    if name in ("mattes_mi", "nmi", "srwcr"):
        cfg.num_bins = 8
    # Preserve these historical tests on their original histogram objective.
    if name in ("mattes_mi", "nmi"):
        cfg.local_cost.backend = "monai_globalrange"
    if name != "srwcr":
        cfg.local_cost.patch_size = 5
    return cfg


def mapping(values, mask=None):
    return tensor_to_mapping(
        values, mask, axis_aligned_nifti_affine(torch.tensor([1.0, 1.5, 2.0]))
    )


def histogram_reference(metric, first, second, first_mask, second_mask, displacement):
    # Upstream image-wide weights, explicitly gathered into each cropped window.
    bins = metric.upstream.num_bins
    memberships = []
    for values, mask, order in ((first, first_mask, 0), (second, second_mask, 3)):
        channels = []
        for channel in values[0]:
            selected = channel[mask[0, 0]].float()
            weights = torch.zeros((*channel.shape, bins))
            if selected.numel() and selected.max() > selected.min():
                weights[mask[0, 0]] = metric.upstream.parzen_windowing_b_spline(
                    selected[None], order,
                )[0][0]
            channels.append(weights.movedim(-1, 0))
        memberships.append(torch.stack(channels))
    fixed_weights, moving_weights = memberships
    moving_weights = shift_with_zeros(moving_weights, displacement)
    second = shift_with_zeros(second, displacement)
    support = first_mask & shift_with_zeros(second_mask, displacement)
    radius = metric.cost_patch_size // 2
    dense = torch.full((1, first.shape[1], *[n // 2 for n in first.shape[2:]]), metric.empty_cost)
    for center in product(*[range(n // 2) for n in first.shape[2:]]):
        patch = tuple(slice(max(0, 2 * v - radius), min(n, 2 * v + 2 + radius))
                      for v, n in zip(center, first.shape[2:]))
        mask = support[(0, 0, *patch)]
        for channel in range(first.shape[1]):
            a = first[(0, channel, *patch)][mask]
            b = second[(0, channel, *patch)][mask]
            if not a.numel() or a.max() == a.min() or b.max() == b.min():
                continue
            wa = moving_weights[(channel, slice(None), *patch)][:, mask].T
            wb = fixed_weights[(channel, slice(None), *patch)][:, mask].T
            joint = wa.T @ wb / len(wa)
            pa, pb = wa.mean(0), wb.mean(0)
            if metric.name == "mattes_mi":
                score = -(joint * ((joint + metric.upstream.smooth_nr) /
                          (pa[:, None] * pb[None] + metric.upstream.smooth_dr)
                          + metric.upstream.smooth_dr).log()).sum()
            else:
                epsilon = metric.entropy_epsilon
                ha = -(pa * pa.clamp_min(epsilon).log()).sum()
                hb = -(pb * pb.clamp_min(epsilon).log()).sum()
                hj = -(joint * joint.clamp_min(epsilon).log()).sum()
                score = -(ha + hb) / hj.clamp_min(epsilon)
            dense[(0, channel, *center)] = score
    return dense.mean((0, 1))


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("relative,digest", UPSTREAM_HASHES.items())
def test_vendored_files_have_pinned_bytes(relative, digest):
    assert hashlib.sha256((ROOT / "eval/metrics" / relative).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("name", NAMES)
def test_mapping_preprocess_gradient_and_alignment(name):
    metric = build_metric(config(name), model=None)
    generator = torch.Generator().manual_seed(91)
    fixed = torch.rand((1, 1, 8, 10, 12), generator=generator)
    moving = torch.rand(fixed.shape, generator=generator, requires_grad=True)
    prepared = metric.preprocess(mapping(fixed * 7 - 3), "fixed", identity_mapping_filter)
    torch.testing.assert_close(mapping_values(prepared), (fixed - fixed.min()) / (fixed.max() - fixed.min()))
    metric.initialize_pair(mapping(fixed), mapping(moving))
    metric.initialize_fixed_cache(mapping(fixed))
    metric.maybe_fit_for_fixed_deformation(mapping(fixed), mapping(moving))
    assert metric.optimizers() == []
    loss = metric.loss(mapping(fixed), mapping(moving))
    grad = torch.autograd.grad(loss, moving)[0]
    assert grad.isfinite().all() and grad.norm() > 0
    assert metric.loss(mapping(fixed), mapping(fixed)) < loss


@pytest.mark.parametrize("name", NAMES)
def test_empty_overlap_raises(name):
    metric = build_metric(config(name), None)
    values = torch.rand(1, 1, 6, 8, 10)
    mask = torch.zeros_like(values, dtype=torch.bool)
    with pytest.raises(EmptyMetricOverlapError):
        metric.loss(mapping(values, mask), mapping(values))


@pytest.mark.parametrize("name", ("mattes_mi", "nmi"))
@pytest.mark.parametrize("constant_role", ("fixed", "moving"))
def test_constant_histogram_support_raises_invalid_support(name, constant_role):
    metric = build_metric(config(name), None)
    generator = torch.Generator().manual_seed(92)
    images = {
        "fixed": torch.rand((1, 1, 6, 8, 10), generator=generator),
        "moving": torch.rand((1, 1, 6, 8, 10), generator=generator),
    }
    images[constant_role] = torch.zeros_like(images[constant_role])

    with pytest.raises(
        InvalidMetricSupportError,
        match=f"non-constant {constant_role} support",
    ):
        metric.loss(mapping(images["fixed"]), mapping(images["moving"]))


@pytest.mark.parametrize("name", NAMES)
def test_channels_are_averaged_independently(name):
    cfg = config(name)
    cfg.channel_mode = "all"
    metric = build_metric(cfg, None)
    fixed = torch.rand(1, 2, 6, 8, 10)
    moving = torch.rand_like(fixed)
    actual = metric.loss(mapping(fixed), mapping(moving))
    expected = torch.stack([
        metric.loss(mapping(fixed[:, c:c+1]), mapping(moving[:, c:c+1]))
        for c in range(2)
    ]).mean()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("name", NAMES)
def test_masked_loss_matches_explicit_reference(name):
    cfg = config(name)
    metric = build_metric(cfg, None)
    fixed = torch.rand(1, 1, 8, 10, 12)
    moving = torch.rand_like(fixed, requires_grad=True)
    mask = torch.ones_like(fixed, dtype=torch.bool)
    mask[:, :, :2] = False
    actual = metric.loss(mapping(fixed, mask), mapping(moving, mask))
    if name == "srwcr":
        expected = local_least_squares_error(
            mappable(moving, mask=mask), mappable(fixed, mask=mask),
            stride=cfg.window_stride, n_bins=cfg.num_bins,
        ).mean()
    elif name == "mattes_mi":
        expected = GlobalMutualInformationLoss(
            kernel_type="b-spline", num_bins=cfg.num_bins,
            smooth_nr=cfg.smooth_nr, smooth_dr=cfg.smooth_dr,
        )(moving[mask][None], fixed[mask][None])
    elif name == "nmi":
        # Invalid samples must not enter either histogram.
        expected = metric.tensor_loss(
            fixed[mask].reshape(1, 1, 1, 1, -1),
            moving[mask].reshape(1, 1, 1, 1, -1),
            torch.ones((1, 1, 1, 1, int(mask.sum())), dtype=torch.bool),
        )
    else:
        expected = metric.upstream(moving, fixed)[:, :, 3:].mean()
    torch.testing.assert_close(actual, expected)
    grad = torch.autograd.grad(actual, moving)[0]
    assert grad.isfinite().all()
    # SRWCR estimates its intensity range before masking, as upstream does.
    if name != "srwcr":
        assert (grad[~mask] == 0).all()


@pytest.mark.parametrize("name", NAMES[:-1])
def test_cost_volume_xyz_direction_and_scalar_patch_parity(name):
    metric = build_metric(config(name), None)
    generator = torch.Generator().manual_seed(93)
    fixed = torch.rand((1, 1, 8, 10, 12), generator=generator)
    moving = shift_with_zeros(fixed, (2, 0, 0))
    mask = shift_with_zeros(torch.ones_like(fixed, dtype=torch.bool), (2, 0, 0))
    mesh = torch.tensor([[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
    costs = metric.cost_volume(0, mapping(fixed), mapping(moving, mask), mesh, 2)
    assert costs.shape == (3, 4, 5, 6)
    assert costs.isfinite().all()
    index = (1, 2, 2)
    assert costs[:, *index].argmin().item() == 1
    if name != "local_ncc":
        expected = histogram_reference(
            metric, fixed, moving, torch.ones_like(mask), mask, (-2, 0, 0),
        )
        torch.testing.assert_close(costs[1], expected, atol=2e-6, rtol=2e-5)
        return
    shifted = shift_with_zeros(moving, (-2, 0, 0))
    shifted_mask = shift_with_zeros(mask, (-2, 0, 0))
    # One squared NCC over the union, not an average of smaller NCCs.
    radius = metric.cost_patch_size // 2
    patch = (slice(None), slice(None), *[
        slice(max(0, 2 * v - radius), min(n, 2 * v + 2 + radius))
        for v, n in zip(index, fixed.shape[2:])
    ])
    support = shifted_mask[patch]
    a, b = fixed[patch][support], shifted[patch][support]
    a, b = a - a.mean(), b - b.mean()
    expected = -((a * b).sum().square() + metric.upstream.smooth_nr) / (
        a.square().sum().clamp_min(metric.upstream.smooth_dr)
        * b.square().sum().clamp_min(metric.upstream.smooth_dr))
    torch.testing.assert_close(costs[1, *index], expected)



@pytest.mark.parametrize("name", NAMES[:-1])
def test_cost_volume_empty_and_constant_patches_are_neutral(name):
    metric = build_metric(config(name), None)
    values = torch.ones(1, 1, 4, 6, 8)
    mesh = torch.tensor([[0., 1.], [0., 0.], [0., 0.]])
    costs = metric.cost_volume(0, mapping(values), mapping(values), mesh, 2)
    torch.testing.assert_close(costs, torch.full_like(costs, metric.empty_cost))
    empty_mask = torch.zeros_like(values, dtype=torch.bool)
    costs = metric.cost_volume(0, mapping(values, empty_mask), mapping(values), mesh, 2)
    torch.testing.assert_close(costs, torch.full_like(costs, metric.empty_cost))


@pytest.mark.parametrize("name", NAMES)
def test_hydra_registration_metric_selection(name):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
        cfg = compose(config_name="pipeline", overrides=[
            "run.name=test", f"eval/metric@eval.registration.metric={name}",
        ])
    assert build_metric(cfg.eval.registration.metric, None).name == name


def test_nmi_gradient_agrees_with_finite_difference():
    cfg = config("nmi")
    metric = build_metric(cfg, None)
    generator = torch.Generator().manual_seed(810)
    fixed = torch.rand((1, 1, 4, 5, 6), generator=generator, dtype=torch.float64)
    moving = torch.rand(fixed.shape, generator=generator, dtype=torch.float64, requires_grad=True)
    mask = torch.ones_like(fixed, dtype=torch.bool)
    gradient = torch.autograd.grad(metric.tensor_loss(fixed, moving, mask), moving)[0]
    delta = torch.zeros_like(moving)
    delta[0, 0, 2, 2, 2] = 1e-5
    finite_difference = (
        metric.tensor_loss(fixed, moving.detach() + delta, mask)
        - metric.tensor_loss(fixed, moving.detach() - delta, mask)
    ) / 2e-5
    torch.testing.assert_close(gradient[0, 0, 2, 2, 2], finite_difference, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("solver_name", ("multires_svf", "convex_adam"))
def test_short_solver_run_with_new_metric(name, solver_name):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
        cfg = compose(config_name="pipeline", overrides=[
            "run.name=test", f"eval/registration/solver={solver_name}",
            f"eval/metric@eval.registration.metric={name}",
        ])
    registration = cfg.eval.registration
    registration.metric = config(name)
    solver_cfg = registration.solver
    registration.solver.use_masks = False
    if solver_name == "multires_svf":
        solver_cfg.initial.n_iterations = 1
        solver_cfg.initial.image_sampling_spacing_multiplier = 1
        solver_cfg.initial.transformation_learning_rate = 0.001
        solver_cfg.dense_stages = [solver_cfg.dense_stages[-1]]
        solver_cfg.dense_stages[0].n_iterations = 1
        solver_cfg.dense_stages[0].sampling_coordinates_padding = None
    else:
        solver_cfg.dtype = "float32"
        solver_cfg.n_iterations = 1
        solver_cfg.grid_spacing = 2
        solver_cfg.displacement_half_width = 1
        solver_cfg.inverse_consistency_iterations = 1
        solver_cfg.learning_rate = 0.01
    generator = torch.Generator().manual_seed(812)
    fixed = torch.rand((1, 1, 6, 8, 10), generator=generator)
    sample = {
        "sample_id": "intensity-smoke", "fixed": fixed,
        "moving": torch.roll(fixed, 1, 2), "fixed_mask": None, "moving_mask": None,
        "spacing_xyz": torch.ones(3),
        "fixed_nifti_affine": torch.eye(4, dtype=torch.float64),
        "moving_nifti_affine": torch.eye(4, dtype=torch.float64),
        "initial_affine": torch.eye(4),
    }
    metric = build_metric(registration.metric, None)
    solver = build_solver(registration, device="cpu", model=None)
    result = solver.register(metric, sample, sample_dir=None)
    assert result["warped_moving"].shape == fixed.shape
    assert result["displacement"].shape == (3, *fixed.shape[2:])
    assert result["displacement"].isfinite().all()


@pytest.mark.parametrize("name", ("mattes_mi", "nmi"))
@pytest.mark.parametrize("displacement", ((0, 0, 0), (-2, 0, 2)))
def test_dense_histogram_costs_match_shared_range_windows_and_batching(name, displacement):
    cfg = config(name)
    cfg.local_cost.patch_size = 3
    cfg.local_cost.bin_pair_batch_size = 7
    metric = build_metric(cfg, None)
    generator = torch.Generator().manual_seed(1902)
    first = torch.rand((1, 2, 4, 6, 8), generator=generator)
    second = torch.rand(first.shape, generator=generator)
    mask = torch.rand((1, 1, 4, 6, 8), generator=generator) > 0.3
    cfg.channel_mode = "all"
    metric = build_metric(cfg, None)
    expected = histogram_reference(metric, first, second, mask, torch.ones_like(mask), displacement)
    for batch_size in (7, 32):
        cfg.local_cost.bin_pair_batch_size = batch_size
        actual = build_metric(cfg, None).local_costs(
            0, mapping(first, mask), mapping(second), displacement, 2,
        )
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("name", ("mattes_mi", "nmi"))
def test_histogram_ranges_ignore_invalid_values_and_memberships_are_reused(name, monkeypatch):
    metric = build_metric(config(name), None)
    first = torch.rand(1, 1, 4, 6, 8)
    second = torch.rand_like(first)
    mask = torch.ones_like(first, dtype=torch.bool)
    mask[:, :, 0] = False
    mesh = torch.tensor([[0., 1., 0.], [0., 0., 0.], [0., 0., -1.]])
    upstream = metric.upstream.parzen_windowing_b_spline
    orders = []

    def counted(values, order):
        orders.append(order)
        return upstream(values, order)

    monkeypatch.setattr(metric.upstream, "parzen_windowing_b_spline", counted)
    expected = metric.cost_volume(0, mapping(first, mask), mapping(second, mask), mesh, 2)
    assert orders == [0, 3]
    first[~mask] = -1000
    second[~mask] = 1000
    actual = metric.cost_volume(0, mapping(first, mask), mapping(second, mask), mesh, 2)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("name", ("mattes_mi", "nmi"))
def test_histogram_cost_volume_accepts_default_convex_adam_half_precision(name):
    cfg = config(name)
    cfg.local_cost.patch_size = 3
    metric = build_metric(cfg, None)
    generator = torch.Generator().manual_seed(1903)
    first = torch.rand((1, 1, 4, 6, 8), generator=generator).half()
    second = torch.rand(first.shape, generator=generator).half()
    first_mapping = mapping_from_values(first, mapping(first.float()), torch.ones_like(first, dtype=torch.bool))
    second_mapping = mapping_from_values(second, mapping(second.float()), torch.ones_like(second, dtype=torch.bool))
    actual = metric.cost_volume(0, first_mapping, second_mapping, torch.zeros(3, 1), 2)
    assert actual.dtype == torch.float32
    assert actual.isfinite().all()


@pytest.mark.parametrize("name", ("mattes_mi", "nmi"))
def test_histogram_costs_preserve_neutral_channels_and_sparse_support(name):
    cfg = config(name)
    cfg.channel_mode = "all"
    cfg.num_bins = 23
    cfg.local_cost.patch_size = 9
    metric = build_metric(cfg, None)
    first = torch.rand(1, 2, 4, 6, 8)
    second = torch.rand_like(first)
    first[:, 0] = 1
    mask = torch.zeros(1, 1, 4, 6, 8, dtype=torch.bool)
    mask[:, :, 1:3, 2:4, 3:5] = True
    actual = metric.cost_volume(0, mapping(first, mask), mapping(second), torch.zeros(3, 1), 2)[0]
    cfg.channel_mode = "first"
    varying = build_metric(cfg, None).cost_volume(
        0, mapping(first[:, 1:], mask), mapping(second[:, 1:]), torch.zeros(3, 1), 2
    )[0]
    torch.testing.assert_close(actual, (varying + metric.empty_cost) / 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA histogram parity")
@pytest.mark.parametrize("name", ("mattes_mi", "nmi"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
def test_cuda_histogram_costs_match_shared_range_upstream_windows(name, dtype):
    cfg = config(name)
    cfg.num_bins = 23
    cfg.local_cost.patch_size = 9
    metric = build_metric(cfg, None)
    generator = torch.Generator().manual_seed(1953)
    first = torch.rand((1, 1, 12, 14, 16), generator=generator).to(dtype)
    second = torch.rand(first.shape, generator=generator).to(dtype)
    mask = torch.rand(first.shape, generator=generator) > 0.2
    fixed = mapping_from_values(first.cuda(), mapping(first.float().cuda()), mask.cuda())
    moving = mapping_from_values(second.cuda(), mapping(second.float().cuda()), mask.cuda())
    for displacement in ((0, 0, 0), (-2, 0, 2)):
        actual = metric.local_costs(0, fixed, moving, displacement, 2)
        reference = histogram_reference(metric, first, second, mask, mask, displacement)
        torch.testing.assert_close(actual.cpu(), reference, atol=2e-5, rtol=2e-5)
