from functools import partial
from pathlib import Path

from hydra import compose, initialize_config_dir

from fireants.registration.syn import SyNRegistration
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn.functional as F

from eval.metrics.factory import build_metric
from eval.metrics.ssd import SSDMetric
from eval.metrics.srwcr_symmetric import joint_regional_density
from eval.metrics.srwcr_upstream.local_least_squares_error import _JointRegionalDensity
from eval.registration.solvers.factory import build_solver
from eval.registration.anatomix_upstream.network import Unet
from eval.registration.mapping_utils import tensor_to_mapping, identity_mapping_filter
from eval.registration.solvers.fireants_syn import (
    FireANTsSyNSolver, MappingSyNLoss, _fireants_images, _build_registration,
    _solution_grid, _evaluator_output,
)

ROOT = Path(__file__).parents[1]


def config(iterations=(2, 2)):
    cfg = OmegaConf.create({"eval": {"registration": {
        "dataset": {},
        "solver": OmegaConf.load(ROOT / "config/eval/registration/solver/fireants_syn.yaml"),
        "visualization": {},
    }}})
    cfg.eval.registration.solver.use_masks = False
    cfg.eval.registration.solver.scales = [2, 1] if len(iterations) == 2 else [1]
    cfg.eval.registration.solver.iterations = list(iterations)
    return cfg.eval.registration


def sample(shape=(34, 36, 38)):
    axes = [torch.linspace(-1, 1, n) for n in shape]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    fixed = torch.exp(-((x+.2)**2*7 + y**2*11 + (z-.1)**2*5))[None, None]
    moving = torch.exp(-((x+.14)**2*7 + (y+.04)**2*11 + (z-.18)**2*5))[None, None]
    affine = torch.diag(torch.tensor([1.2, 1.7, 2.1, 1.0], dtype=torch.float64))
    affine[:3, 3] = torch.tensor([-10., 4., 12.])
    return {"fixed": fixed, "moving": moving,
            "fixed_mask": torch.ones_like(fixed, dtype=torch.bool),
            "moving_mask": torch.ones_like(moving, dtype=torch.bool),
            "fixed_nifti_affine": affine, "moving_nifti_affine": affine.clone(),
            "initial_affine": torch.eye(3, 4)}


def ssd():
    return SSDMetric(OmegaConf.load(ROOT / 'config/eval/metric/ssd.yaml'))


def record_step(step, warp, records, loss):
    step(loss)
    records.append(warp.get_warp().detach().clone())


@pytest.mark.parametrize('masked', [False, True])
def test_upstream_every_step_and_final_grid(masked):
    torch.set_num_threads(1)
    data = sample()
    if masked:
        data['fixed_mask'][..., :4, :, :] = False
        data['moving_mask'][..., :, :, -6:] = False
    cfg = config().solver
    metric = ssd()
    maps = [metric.preprocess(tensor_to_mapping(data[role], data[f'{role}_mask'], data[f'{role}_nifti_affine']), role, identity_mapping_filter) for role in ('fixed', 'moving')]
    metric.initialize_pair(*maps)
    images = [_fireants_images(mapping, data[f'{role}_nifti_affine']) for mapping, role in zip(maps, ('fixed', 'moving'))]
    adapter = MappingSyNLoss(metric, data['fixed_nifti_affine'], data['fixed'].shape[2:], cfg)
    ours = _build_registration(*images, adapter, cfg)

    class ReferenceLoss(torch.nn.Module):
        def forward(self, moving, fixed):
            valid = (moving[:, -1:] > .999) & (fixed[:, -1:] > .999)
            error = (moving[:, :-1] - fixed[:, :-1]).square()
            return (error * valid).sum() / valid.expand_as(error).sum()

    ref = SyNRegistration(
        scales=[2, 1], iterations=[2, 2], fixed_images=images[0], moving_images=images[1],
        loss_type='masked_custom', custom_loss=ReferenceLoss(),
        optimizer='Adam', optimizer_lr=.1,
        optimizer_params=OmegaConf.to_container(cfg.optimizer_params),
        smooth_grad_sigma=1., smooth_warp_sigma=.5,
        blur=True, progress_bar=False, tolerance=1e-6, max_tolerance_iters=10,
    )
    traces = []
    for reg in (ours, ref):
        records = [[], []]
        for warp, trace in zip((reg.fwd_warp, reg.rev_warp), records):
            warp.step = partial(record_step, warp.step, warp, trace)
        reg.optimize()
        traces.append(records)
    for actual, expected in zip(traces[0], traces[1]):
        assert len(actual) == len(expected) == 4
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    assert traces[0][0][-1].abs().max() > 0
    assert traces[0][1][-1].abs().max() > 0
    parameters = ref.get_warp_parameters(*images)
    expected_grid = F.affine_grid(parameters['affine'], images[0].shape, align_corners=True) + parameters['grid']
    actual_grid = _solution_grid(ours, cfg)
    torch.testing.assert_close(actual_grid, expected_grid, atol=3e-6, rtol=2e-5)


def test_identity_and_affine_geometry(tmp_path):
    data = sample((32, 34, 36))
    data['moving'] = data['fixed'].clone()
    result = FireANTsSyNSolver(config((1,)), 'cpu').register(ssd(), data, tmp_path)
    # Upstream float32 identity resampling produces tiny nonzero Adam updates.
    torch.testing.assert_close(result['displacement'], torch.zeros_like(result['displacement']), atol=5e-4, rtol=0)
    torch.testing.assert_close(result['warped_moving'], data['fixed'], atol=1e-4, rtol=0)
    assert len(result['history']) == 3
    assert len({entry['step'] for entry in result['history']}) == len(result['history'])
    assert [row['step'] for row in result['debug_warped']] == [1]


def test_grid_conversion_axis_specific_translation():
    shape = (7, 9, 11)
    values = torch.rand(1, 1, *shape)
    grid = F.affine_grid(torch.eye(3, 4)[None], (1, 1, *shape[::-1]), align_corners=True)
    offset = torch.tensor([.5, -1., 2.])
    grid += offset / torch.tensor([(s-1)/2 for s in shape])
    displacement, warped = _evaluator_output(grid, values)
    torch.testing.assert_close(displacement, offset[:, None, None, None].expand_as(displacement), atol=1e-6, rtol=0)
    assert warped.shape == values.shape


class TinyEncoder(torch.nn.Module):
    receptive_field = 1

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.))

    def encode(self, values, stride=1, pad=False):
        return self.scale * torch.cat([values, 1-values], 1)[..., ::stride, ::stride, ::stride]

    def logit(self, first, second):
        return (F.normalize(first, dim=1) * F.normalize(second, dim=1)).sum(1, keepdim=True) * self.scale

    def pmi(self, logits):
        return logits * self.scale


@pytest.mark.parametrize('name', ['ssd', 'local_ncc', 'mattes_mi', 'nmi', 'srwcr', 'mindssc', 'locor', 'sigmi', 'sigmi_structural_rep', 'anatomix'])
def test_all_metrics_update_both_midpoint_fields(name, tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    data = sample((32, 34, 36))
    cfg = config((2,))
    metric_cfg = OmegaConf.load(ROOT / f'config/eval/metric/{name}.yaml')
    if name in ('srwcr', 'mattes_mi', 'nmi'):
        metric_cfg.num_bins = 8
    if name == 'locor':
        metric_cfg.feature_extractor.n_features = 2
        metric_cfg.feature_extractor.n_hidden_features = [2]
        metric_cfg.static_feature_extractor_fit.n_iterations = 1
    if name in ('sigmi', 'sigmi_structural_rep'):
        metric_cfg.inference_dtype = 'float32'
    if name == 'anatomix':
        # Exercise the real architecture without requiring an external checkpoint.
        network = Unet(dimension=3, input_nc=1, output_nc=16, num_downs=4,
                       ngf=16, norm='batch', interp='nearest', pooling='Max')
        checkpoint = tmp_path / 'anatomix.pth'
        torch.save(network.state_dict(), checkpoint)
        metric_cfg.checkpoint_path = str(checkpoint)
        metric_cfg.sliding_window.roi_size = [32, 32, 32]
        metric_cfg.sliding_window.overlap = 0.
    metric = build_metric(metric_cfg, TinyEncoder())
    maps = [metric.preprocess(tensor_to_mapping(data[role], data[f'{role}_mask'], data[f'{role}_nifti_affine']), role, identity_mapping_filter) for role in ('fixed', 'moving')]
    metric.initialize_pair(*maps)
    metric.maybe_fit_for_fixed_deformation(*maps)
    images = [_fireants_images(mapping, data[f'{role}_nifti_affine']) for mapping, role in zip(maps, ('fixed', 'moving'))]
    loss = MappingSyNLoss(metric, data['fixed_nifti_affine'], data['fixed'].shape[2:], cfg.solver)
    reg = _build_registration(*images, loss, cfg.solver)
    reg.optimize()
    for warp in (reg.fwd_warp, reg.rev_warp):
        field = warp.get_warp()
        assert torch.isfinite(field).all()
        assert field.abs().max() > 0
    assert len(loss.history) == 2


def test_srwcr_both_input_gradients_match_plain_autograd():
    torch.manual_seed(8)
    first = torch.rand(1, 3, 5, 6, 7, dtype=torch.float64, requires_grad=True)
    second = torch.rand(1, 4, 5, 6, 7, dtype=torch.float64, requires_grad=True)
    actual = joint_regional_density(first, second, 2)
    kernel = _JointRegionalDensity._build_kernel(8, 2, first.device, first.dtype)
    expected = torch.stack([
        _JointRegionalDensity._spatially_separable_conv(first[:, i:i+1] * second, kernel, 2, 4, (0, 1, 2))
        for i in range(3)
    ], dim=1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    weights = torch.randn_like(actual)
    actual_grad = torch.autograd.grad((actual * weights).sum(), (first, second))
    expected_grad = torch.autograd.grad((expected * weights).sum(), (first, second))
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_different_headers_shapes_and_initial_affine(tmp_path):
    data = sample((32, 34, 36))
    data['moving'] = torch.rand(1, 1, 36, 32, 34)
    data['moving_mask'] = torch.ones_like(data['moving'], dtype=torch.bool)
    data['moving_nifti_affine'] = torch.tensor([
        [0., -1.3, 0., 40.], [1.8, 0., 0., 2.],
        [0., 0., 2.4, 9.], [0., 0., 0., 1.],
    ], dtype=torch.float64)
    cfg = config((0,))
    cfg.solver.init_affine[0][3] = 2.
    result = FireANTsSyNSolver(cfg, 'cpu').register(ssd(), data, tmp_path)
    voxels = torch.stack(torch.meshgrid(*[torch.arange(s, dtype=torch.float64) for s in data['fixed'].shape[2:]], indexing='ij'))
    affine = torch.linalg.inv(data['moving_nifti_affine']) @ torch.tensor(cfg.solver.init_affine, dtype=torch.float64) @ data['fixed_nifti_affine']
    expected = torch.einsum('ij,jxyz->ixyz', affine[:3, :3], voxels) + affine[:3, 3, None, None, None] - voxels
    torch.testing.assert_close(result['displacement'].double(), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("visualize", [False, True])
def test_translation_improves_loss_without_folding(tmp_path, visualize):
    torch.set_num_threads(1)
    data = sample()
    cfg = config((12, 12))
    result = FireANTsSyNSolver(cfg, 'cpu').register(ssd(), data, tmp_path if visualize else None)
    initial, final = result['history'][0]['loss'], result['history'][-1]['loss']
    assert final < initial * .5
    assert [row['step'] for row in result['debug_warped']] == ([12, 24] if visualize else [])
    gradients = torch.stack(torch.gradient(result['displacement'], dim=(1, 2, 3)), dim=-1)
    jacobian = gradients.permute(1, 2, 3, 0, 4) + torch.eye(3)
    assert torch.linalg.det(jacobian).min() > 0


def test_hydra_factory(monkeypatch):
    monkeypatch.setenv('SCRATCH', '/tmp')
    OmegaConf.register_new_resolver('oc.eval', eval, replace=True)
    with initialize_config_dir(version_base='1.3', config_dir=str(ROOT / 'config')):
        cfg = compose(config_name='pipeline', overrides=[
            'run.name=syn_test', 'eval/registration/solver=fireants_syn',
            'eval/metric@eval.registration.metric=ssd',
        ])
    OmegaConf.to_container(cfg.eval.registration.solver, resolve=True)
    assert isinstance(build_solver(cfg.eval.registration, 'cpu', None), FireANTsSyNSolver)


def test_stage_snapshots_follow_early_stopping(tmp_path):
    cfg = config((12, 12))
    cfg.solver.tolerance = -1e6
    cfg.solver.max_tolerance_iters = 2
    data = sample()
    plain = FireANTsSyNSolver(cfg, "cpu").register(ssd(), data, None)
    visualized = FireANTsSyNSolver(cfg, "cpu").register(ssd(), data, tmp_path)
    assert plain["debug_warped"] == []
    assert [row["step"] for row in visualized["debug_warped"]] == [2, 4]
    torch.testing.assert_close(visualized["displacement"], plain["displacement"])
    torch.testing.assert_close(
        visualized["debug_warped"][-1]["displacement"], visualized["displacement"],
    )
