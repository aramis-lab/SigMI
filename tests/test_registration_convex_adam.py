from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn.functional as F

from data.registration_transforms import identity_affine
from eval.registration.convex_adam_upstream.convex_adam_utils import (
    MINDSSC,
    coupled_convex,
    inverse_consistency,
)
from eval.metrics.anatomix import AnatomixMetric, _minmax
from eval.metrics.deepmi import DeepMIMetric
from eval.metrics.deepmi_structural_rep import DeepMIStructuralRepMetric
from eval.metrics.factory import build_metric
from eval.metrics.interface import (
    Metric,
)
from eval.metrics.spatial_feature_ssd import (
    spatial_feature_ssd_cost_volume,
)
from eval.registration.mapping_utils import (
    axis_aligned_nifti_affine,
    identity_mapping_filter,
    mapping_values,
    resample_mapping,
    sample_image_pair_and_valid_mask,
    tensor_to_mapping,
)
from eval.metrics.locor import LocorMetric
from eval.metrics.mindssc import MINDSSCMetric
from eval.metrics.ssd import SSDMetric
from eval.registration.solvers.convex_adam import (
    ConvexAdamSolver,
    _cost_volume,
    _evaluator_displacement,
    _mask_convex_cost_volume,
    _pad_registration_sample,
    _upstream_displacement_candidates,
    _initial_displacement,
    _padding_to_multiple,
)
import eval.registration.solvers.convex_adam as convex_adam_module


CONFIG_DIR = Path(__file__).parents[1] / "config"
UPSTREAM_CONVEX_ADAM_SRC = (
    Path(__file__).parents[1] / "third_party" / "convexAdam" / "src"
)
sys.path.insert(0, str(UPSTREAM_CONVEX_ADAM_SRC))

from convexAdam.convex_adam_MIND import convex_adam_pt, extract_features
from convexAdam.convex_adam_utils import (
    correlate as upstream_correlate,
    coupled_convex as upstream_coupled_convex,
    inverse_consistency as upstream_inverse_consistency,
)


def _mindssc_cfg():
    return OmegaConf.create(
        {
            "name": "mindssc",
            "radius": 1,
            "dilation": 2,
            "mask": {
                "erosion_kernel_size": 3,
                "erosion_threshold": 0.9,
                "downsample_factor": 2,
            },
            "loss_scale": 12.0,
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
        }
    )


def _deepmi_cfg(stride=1):
    return OmegaConf.create(
        {
            "name": "deepmi",
            "stride": stride,
            "cost_volume": "negative_pmi",
            "inference_dtype": "float32",
        }
    )


def _deepmi_structural_rep_cfg():
    return OmegaConf.create(
        {
            "name": "deepmi_structural_rep",
            "inference_dtype": "float32",
            "loss_scale": 1.0,
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
            "mind": {
                "enabled": False,
                "radius": 1,
                "dilation": 2,
                "mask": {
                    "erosion_kernel_size": 3,
                    "erosion_threshold": 0.9,
                    "downsample_factor": 2,
                },
            },
        }
    )


def _solver_registration_cfg(n_iterations=2):
    return OmegaConf.create(
        {
            "solver": {
                "name": "convex_adam",
                "use_masks": True,
                "convex_stage_metric": None,
                "coupled_convex_variant": "convex_adam",
                "lambda_weight": 1.25,
                "grid_spacing": 2,
                "displacement_half_width": 1,
                "n_iterations": n_iterations,
                "final_smoothing": 0,
                "final_smoothing_passes": 3,
                "adam_grid_spacing": 2,
                "adam_smoothing_kernel": 3,
                "adam_smoothing_passes": 3,
                "learning_rate": 1.0,
                "adam_betas": [0.9, 0.999],
                "adam_epsilon": 1.0e-8,
                "adam_weight_decay": 0.0,
                "inverse_consistency": True,
                "inverse_consistency_iterations": 15,
                "dtype": "float32",
            },
            "visualization": {"step_indices": [0, 1]},
        }
    )


def test_convex_adam_dumps_coupled_convex_and_final_states():
    fixed = torch.rand((1, 1, 8, 8, 8), generator=torch.Generator().manual_seed(31))
    moving = torch.roll(fixed, shifts=1, dims=4)
    registration_cfg = _solver_registration_cfg(n_iterations=1)
    registration_cfg.visualization.step_indices = [0, 2]

    solution = ConvexAdamSolver(
        registration_cfg=registration_cfg,
        device="cpu",
        convex_stage_metric=MINDSSCMetric(_mindssc_cfg()),
    ).register(
        metric=CountingMetric(),
        sample=_sample(fixed, moving),
        sample_dir=None,
    )

    assert [row["step"] for row in solution["debug_warped"]] == [0, 2]
    assert solution["history"][0]["stage"] == "convex"
    assert solution["history"][-1]["stage"] == "adam"
    assert solution["history"][-1]["stage_step"] == 1


def test_convex_adam_passes_solver_owned_stage_visualization_dirs(tmp_path):
    fixed = torch.rand((1, 1, 8, 8, 8), generator=torch.Generator().manual_seed(32))
    moving = torch.roll(fixed, shifts=1, dims=4)
    metric = CountingMetric()

    ConvexAdamSolver(
        registration_cfg=_solver_registration_cfg(n_iterations=1),
        device="cpu",
        convex_stage_metric=MINDSSCMetric(_mindssc_cfg()),
    ).register(
        metric=metric,
        sample=_sample(fixed, moving),
        sample_dir=tmp_path,
    )

    assert metric.visualization_dirs == [
        tmp_path / "metric_stages" / "convex",
        tmp_path / "metric_stages" / "adam",
        None,
    ]
    assert (tmp_path / "metric_stages" / "convex").is_dir()
    assert (tmp_path / "metric_stages" / "adam").is_dir()


def _sample(fixed, moving):
    return {
        "sample_id": "reproduction",
        "fixed": fixed,
        "moving": moving,
        "fixed_mask": None,
        "moving_mask": None,
        "spacing_xyz": torch.ones(3),
        "fixed_nifti_affine": torch.eye(4, dtype=torch.float64),
        "moving_nifti_affine": torch.eye(4, dtype=torch.float64),
        "initial_affine": identity_affine(),
    }


def test_convex_adam_keeps_full_grid_and_reencodes_warped_adam_images():
    fixed = torch.rand(
        (1, 1, 7, 8, 9),
        generator=torch.Generator().manual_seed(75),
    )
    moving = torch.roll(fixed, shifts=1, dims=4)
    model = ValidMeanEnergyEmbeddingModel()

    solution = ConvexAdamSolver(
        registration_cfg=_solver_registration_cfg(n_iterations=2),
        device="cpu",
        convex_stage_metric=None,
    ).register(
        metric=DeepMIMetric(_deepmi_cfg(), model),
        sample=_sample(fixed, moving),
        sample_dir=None,
    )

    assert model.encoded_shapes.count((1, 1, 8, 8, 10)) == 6
    assert model.encoded_shapes.count((1, 1, 4, 4, 5)) == 3
    assert solution["displacement"].shape == (3, 7, 8, 9)
    assert solution["warped_moving"].shape == fixed.shape
    assert torch.isfinite(solution["displacement"]).all()
    assert all(
        snapshot["warped_moving"].shape == fixed.shape
        and snapshot["displacement"].shape == (3, 7, 8, 9)
        for snapshot in solution["debug_warped"]
    )


@pytest.mark.parametrize("use_masks", [True, False])
def test_convex_adam_passes_configured_mask_policy(monkeypatch, use_masks):
    fixed = torch.rand((1, 1, 8, 8, 8), generator=torch.Generator().manual_seed(44))
    moving = torch.roll(fixed, shifts=1, dims=4)
    mask = torch.zeros_like(fixed, dtype=torch.bool)
    mask[:, :, 1:7, 1:7, 1:7] = True
    sample = _sample(fixed, moving)
    sample["fixed_mask"] = mask
    sample["moving_mask"] = mask
    registration_cfg = _solver_registration_cfg(n_iterations=0)
    registration_cfg.solver.use_masks = use_masks
    observed = []
    original = convex_adam_module.registration_sample_mapping

    def recording_registration_sample_mapping(sample, role, device, use_masks):
        observed.append((role, use_masks))
        return original(sample, role, device, use_masks)

    monkeypatch.setattr(
        convex_adam_module,
        "registration_sample_mapping",
        recording_registration_sample_mapping,
    )

    ConvexAdamSolver(
        registration_cfg=registration_cfg,
        device="cpu",
        convex_stage_metric=None,
    ).register(
        metric=MINDSSCMetric(_mindssc_cfg()),
        sample=sample,
        sample_dir=None,
    )

    assert observed == [("fixed", use_masks), ("moving", use_masks)]


def _mapping(image, mask=None):
    return tensor_to_mapping(
        image=image,
        mask=mask,
        nifti_affine=axis_aligned_nifti_affine(torch.ones(3)),
    )


def _preprocess(metric, image, role, mask=None):
    return metric.preprocess(
        _mapping(image, mask),
        role=role,
        mapping_filter=identity_mapping_filter,
    )


def _median_runtime(function):
    """measure a warmed-up CPU path without relying on one noisy call."""
    function()
    runtimes = []
    for _ in range(5):
        started = perf_counter()
        function()
        runtimes.append(perf_counter() - started)
    return median(runtimes)


class CountingMetric(Metric):
    name = "counting"
    is_symmetric = True
    channel_mode = "first"

    def __init__(self):
        self.loss_calls = 0
        self.visualization_dirs = []

    def preprocess(
        self,
        image,
        role,
        mapping_filter,
        output_coordinate_system=None,
    ):
        _ = role
        prepared = mapping_filter(image)
        if output_coordinate_system is not None:
            prepared = resample_mapping(prepared, output_coordinate_system)
        return prepared

    def initialize_pair(self, fixed, moving):
        _ = fixed, moving

    def maybe_fit_for_fixed_deformation(self, fixed, moving):
        _ = fixed, moving

    def initialize_fixed_cache(self, fixed, cache_key=0):
        _ = fixed, cache_key

    def cost_volume(
        self,
        direction_index,
        fixed,
        moving,
        displacement_mesh,
        sampling_spacing,
    ):
        _ = direction_index
        return spatial_feature_ssd_cost_volume(
            fixed=fixed,
            moving=moving,
            displacement_mesh=displacement_mesh,
            sampling_spacing=sampling_spacing,
        )

    def loss(
        self,
        fixed,
        warped_moving,
        cache_key=0,
        visualization_dir=None,
    ):
        _ = cache_key
        self.loss_calls += 1
        self.visualization_dirs.append(visualization_dir)
        fixed_values, moving_values, _ = sample_image_pair_and_valid_mask(
            fixed,
            warped_moving,
            self.channel_mode,
        )
        return F.mse_loss(moving_values, fixed_values)

    def optimizers(self):
        return []


class MeanEnergyEmbeddingModel(torch.nn.Module):
    receptive_field = 1

    def encode(self, images, stride=1, pad=False):
        assert pad is False
        features = torch.cat([images, images.square()], dim=1)
        return features[..., ::stride, ::stride, ::stride]

    def logit(self, fixed_features, moving_features):
        fixed_features = F.normalize(fixed_features, dim=1)
        moving_features = F.normalize(moving_features, dim=1)
        return (fixed_features * moving_features).sum(dim=1, keepdim=True)

    def pmi(self, logits):
        return logits


class ValidMeanEnergyEmbeddingModel(MeanEnergyEmbeddingModel):
    receptive_field = 3

    def __init__(self):
        super().__init__()
        self.encoded_shapes = []

    def encode(self, images, stride=1, pad=False):
        assert pad is False
        self.encoded_shapes.append(tuple(images.shape))
        centers = images[..., 1:-1, 1:-1, 1:-1]
        features = torch.cat([centers, centers.square()], dim=1)
        return features[..., ::stride, ::stride, ::stride]


class PaddedMeanEnergyEmbeddingModel(torch.nn.Module):
    def encode(self, images, stride=1, pad=False):
        assert stride == 1
        assert pad is True
        return torch.cat([images, 1.0 - images], dim=1)


def _locor_cfg(static_iterations=1):
    return OmegaConf.create(
        {
            "name": "locor",
            "channel_mode": "all",
            "feature_extractor": {
                "n_features": 2,
                "n_hidden_features": [2],
                "learning_rate": 0.01,
            },
            "local_least_squares": {
                "window_std": 0.8,
                "window_stride": 2,
                "window_truncate": 3.0,
                "matrix_solve_epsilon": 1.0e-4,
                "logarithm_epsilon": 1.0e-4,
            },
            "static_feature_extractor_fit": {
                "enabled": True,
                "n_iterations": static_iterations,
                "learning_rate": 0.01,
                "downsample_factor": 2,
                "window_stride": 2,
            },
        }
    )


def _cross_solver_metrics():
    common = {
        "channel_mode": "first",
    }
    return {
        "ssd": SSDMetric(
            OmegaConf.create(
                {
                    **common,
                    "name": "ssd",
                    "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
                }
            )
        ),
        "locor": LocorMetric(_locor_cfg()),
        "deepmi": DeepMIMetric(_deepmi_cfg(), MeanEnergyEmbeddingModel()),
        "deepmi_structural_rep": DeepMIStructuralRepMetric(
            _deepmi_structural_rep_cfg(),
            PaddedMeanEnergyEmbeddingModel(),
        ),
    }


def test_mindssc_preprocess_is_upstream_descriptor_and_scaled_ssd():
    image = torch.rand((1, 1, 10, 12, 14), generator=torch.Generator().manual_seed(4))
    metric = MINDSSCMetric(_mindssc_cfg())

    actual = _preprocess(metric, image, role="fixed")
    expected = MINDSSC(image, radius=1, dilation=2, device=image.device)
    loss = metric.loss(_mapping(expected), _mapping(torch.zeros_like(expected)))

    torch.testing.assert_close(mapping_values(actual), expected)
    torch.testing.assert_close(loss, 12.0 * expected.square().mean())


def test_masked_mindssc_preprocess_matches_upstream_nearest_fill():
    image_3d = torch.rand(
        (12, 12, 12),
        generator=torch.Generator().manual_seed(9),
    )
    mask_3d = torch.zeros_like(image_3d)
    mask_3d[2:10, 2:10, 2:10] = 1
    expected, _ = extract_features(
        img_fixed=image_3d,
        img_moving=image_3d,
        mind_r=1,
        mind_d=2,
        use_mask=True,
        mask_fixed=mask_3d,
        mask_moving=mask_3d,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    actual = _preprocess(
        MINDSSCMetric(_mindssc_cfg()),
        image_3d[None, None],
        role="fixed",
        mask=mask_3d[None, None].bool(),
    )

    torch.testing.assert_close(mapping_values(actual), expected)


def test_convex_adam_uses_override_metric_for_convex_stage():
    fixed = torch.rand((1, 1, 8, 10, 12), generator=torch.Generator().manual_seed(5))
    moving = torch.roll(fixed, shifts=1, dims=4)
    metric = CountingMetric()

    solution = ConvexAdamSolver(
        registration_cfg=_solver_registration_cfg(n_iterations=1),
        device="cpu",
        convex_stage_metric=MINDSSCMetric(_mindssc_cfg()),
    ).register(metric=metric, sample=_sample(fixed, moving), sample_dir=None)

    assert metric.loss_calls >= 2
    assert {row["stage"] for row in solution["history"]} == {"convex", "adam"}
    assert solution["displacement"].shape == (3, 8, 10, 12)
    assert torch.isfinite(solution["displacement"]).all()


def test_padding_preserves_world_coordinates_of_original_voxels():
    affine = torch.tensor(
        [
            [0.0, -2.0, 0.0, 12.0],
            [1.0, 0.0, 0.0, -4.0],
            [0.0, 0.0, 3.0, 7.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    sample = _sample(
        torch.zeros((1, 1, 5, 6, 7)),
        torch.zeros((1, 1, 5, 6, 7)),
    )
    sample["fixed_nifti_affine"] = affine
    sample["moving_nifti_affine"] = affine

    padded, padding = _pad_registration_sample(sample, multiple=4)

    padding_before = torch.tensor(
        [pair[0] for pair in padding],
        dtype=torch.float64,
    )
    original_voxel = torch.tensor([2.0, 3.0, 4.0, 1.0], dtype=torch.float64)
    padded_voxel = original_voxel.clone()
    padded_voxel[:3] += padding_before
    torch.testing.assert_close(
        padded["fixed_nifti_affine"] @ padded_voxel,
        affine @ original_voxel,
    )


def test_evaluator_displacement_includes_moving_header_offset():
    moving_affine = torch.eye(4, dtype=torch.float64)
    moving_affine[0, 3] = 2.0

    displacement = _evaluator_displacement(
        torch.zeros((1, 3, 4, 5, 6)),
        ((0, 0), (0, 0), (0, 0)),
        torch.eye(4, dtype=torch.float64),
        moving_affine,
    )

    torch.testing.assert_close(
        displacement[0],
        torch.full_like(displacement[0], -2.0),
    )
    torch.testing.assert_close(
        displacement[1:],
        torch.zeros_like(displacement[1:]),
    )


def test_evaluator_displacement_preserves_solver_xyz_channel_order():
    displacement = torch.zeros((1, 3, 4, 5, 6))
    displacement[:, 0] = 1.0
    displacement[:, 1] = 2.0
    displacement[:, 2] = 3.0

    evaluator_displacement = _evaluator_displacement(
        displacement,
        ((0, 0), (0, 0), (0, 0)),
        torch.eye(4, dtype=torch.float64),
        torch.eye(4, dtype=torch.float64),
    )

    assert evaluator_displacement.shape == (3, 4, 5, 6)
    torch.testing.assert_close(evaluator_displacement, displacement[0])


def test_convex_adam_pads_arbitrary_shapes_and_crops_all_outputs():
    assert _padding_to_multiple((192, 224, 160), 6) == (
        (0, 0),
        (2, 2),
        (1, 1),
    )
    fixed = torch.rand(
        (1, 1, 8, 10, 11),
        generator=torch.Generator().manual_seed(23),
    )
    moving = torch.roll(fixed, shifts=1, dims=4)
    registration_cfg = _solver_registration_cfg(n_iterations=1)
    registration_cfg.solver.grid_spacing = 3
    registration_cfg.solver.adam_grid_spacing = 1

    solution = ConvexAdamSolver(
        registration_cfg=registration_cfg,
        device="cpu",
        convex_stage_metric=MINDSSCMetric(_mindssc_cfg()),
    ).register(
        metric=CountingMetric(),
        sample=_sample(fixed, moving),
        sample_dir=None,
    )

    assert solution["displacement"].shape == (3, 8, 10, 11)
    assert solution["warped_moving"].shape == fixed.shape
    assert all(
        row["warped_moving"].shape == fixed.shape
        for row in solution["debug_warped"]
    )
    assert all(
        row["displacement"].shape == (3, 8, 10, 11)
        for row in solution["debug_warped"]
    )
    assert torch.isfinite(solution["displacement"]).all()


@pytest.mark.parametrize(
    "metric_name",
    ["ssd", "locor", "deepmi", "deepmi_structural_rep"],
)
def test_convex_adam_runs_spatial_metrics(metric_name):
    fixed = torch.rand((1, 1, 8, 8, 8), generator=torch.Generator().manual_seed(8))
    moving = torch.roll(fixed, shifts=1, dims=4)

    solution = ConvexAdamSolver(
        registration_cfg=_solver_registration_cfg(n_iterations=1),
        device="cpu",
        convex_stage_metric=None,
    ).register(
        metric=_cross_solver_metrics()[metric_name],
        sample=_sample(fixed, moving),
        sample_dir=None,
    )

    assert solution["history"][0]["stage"] == "convex"
    assert solution["history"][-1]["stage"] == "adam"
    assert torch.isfinite(solution["displacement"]).all()


def test_locor_static_fit_then_reinitializes_for_joint_optimization():
    fixed_raw = torch.rand(
        (1, 1, 8, 8, 8),
        generator=torch.Generator().manual_seed(18),
    )
    moving_raw = torch.roll(fixed_raw, shifts=1, dims=4)
    metric = LocorMetric(_locor_cfg(static_iterations=2))
    fixed = _preprocess(metric, fixed_raw, role="fixed")
    moving = _preprocess(metric, moving_raw, role="moving")

    metric.initialize_pair(fixed, moving)
    metric.maybe_fit_for_fixed_deformation(fixed, moving)
    statically_fitted = [
        parameter.detach().clone()
        for extractor in metric.feature_extractors
        for parameter in extractor.parameters()
    ]
    cost = _cost_volume(
        metric=metric,
        direction_index=0,
        fixed=fixed,
        moving=moving,
        displacement_mesh=_upstream_displacement_candidates(
            1,
            mapping_values(fixed).device,
            mapping_values(fixed).dtype,
        ),
        sampling_spacing=2,
    )

    metric.initialize_pair(fixed, moving)
    reinitialized = [
        parameter.detach().clone()
        for extractor in metric.feature_extractors
        for parameter in extractor.parameters()
    ]
    optimizers = metric.optimizers()
    for optimizer in optimizers:
        optimizer.zero_grad()
    loss = metric.loss(fixed, moving)
    loss.backward()
    for optimizer in optimizers:
        optimizer.step()
    jointly_updated = [
        parameter.detach().clone()
        for extractor in metric.feature_extractors
        for parameter in extractor.parameters()
    ]

    assert cost.shape == (27, 4, 4, 4)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(statically_fitted, reinitialized)
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(reinitialized, jointly_updated)
    )


def test_convex_stage_uses_attached_mapping_mask():
    fixed_values = torch.ones((1, 1, 4, 4, 4))
    fixed_mask = torch.zeros_like(fixed_values, dtype=torch.bool)
    fixed_mask[:, :, :2, :2, :2] = True
    fixed = tensor_to_mapping(
        image=fixed_values,
        mask=fixed_mask,
        nifti_affine=torch.eye(4, dtype=torch.float64),
    )
    cost_volume = torch.ones((27, 2, 2, 2))

    masked = _mask_convex_cost_volume(
        cost_volume=cost_volume,
        fixed=fixed,
        sampling_spacing=2,
    )

    assert masked[:, 0, 0, 0].eq(1).all()
    assert masked[:, 1:, :, :].eq(0).all()
    assert masked[:, :, 1:, :].eq(0).all()
    assert masked[:, :, :, 1:].eq(0).all()


def test_remind2reg_convex_and_mindssc_variants_match_publisher_settings():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "eval/registration/solver=remind2reg_convex_adam",
                "eval/metric@eval.registration.metric=remind2reg_mindssc",
            ],
        )

    assert cfg.eval.registration.solver.grid_spacing == 6
    assert cfg.eval.registration.solver.displacement_half_width == 6
    assert cfg.eval.registration.solver.n_iterations == 0
    assert cfg.eval.registration.solver.inverse_consistency_iterations == 5
    assert cfg.eval.registration.metric.radius == 3
    assert cfg.eval.registration.metric.dilation == 3


def test_convex_adam_mindssc_override_composes_default_metric_settings():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "eval/registration/solver=convex_adam_mindssc",
            ],
        )

    assert cfg.eval.registration.solver.name == "convex_adam"
    assert cfg.eval.registration.solver.convex_stage_metric.name == "mindssc"
    assert cfg.eval.registration.solver.convex_stage_metric.radius == 1
    assert cfg.eval.registration.solver.convex_stage_metric.dilation == 2
    assert cfg.eval.registration.visualization.step_indices == [0, 81]


@pytest.mark.parametrize(
    "metric_name",
    [
        "locor",
        "deepmi",
        "deepmi_structural_rep",
        "mindssc",
        "anatomix",
        "ssd",
    ],
)
def test_metric_configs_do_not_own_image_smoothing(metric_name):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"eval/metric@eval.registration.metric={metric_name}",
            ],
        )

    assert "sampling_spacing_smoothing" not in cfg.eval.registration.metric
    assert "native_spacing_smoothing" not in cfg.eval.registration.metric


def test_multires_svf_solver_owns_upstream_image_smoothing_truncation():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "eval/registration/solver=multires_svf",
            ],
        )

    assert cfg.eval.registration.solver.image_smoothing_truncate == 4.0


def test_plain_convex_adam_convex_stage_matches_upstream_stepwise_and_reports_runtime():
    fixed_3d = torch.rand(
        (24, 24, 24),
        generator=torch.Generator().manual_seed(16),
    )
    moving_3d = torch.roll(fixed_3d, shifts=1, dims=2)
    metric = MINDSSCMetric(_mindssc_cfg())
    fixed = _preprocess(metric, fixed_3d[None, None], role="fixed")
    moving = _preprocess(metric, moving_3d[None, None], role="moving")
    metric.initialize_pair(fixed, moving)
    fixed_features = mapping_values(fixed)
    moving_features = mapping_values(moving)
    grid_spacing = 2
    displacement_half_width = 1
    spatial_shape = tuple(int(value) for value in fixed_features.shape[2:])
    mesh = _upstream_displacement_candidates(
        displacement_half_width,
        fixed_features.device,
        fixed_features.dtype,
    )

    def modular_cost():
        return _cost_volume(
            metric=metric,
            direction_index=0,
            fixed=fixed,
            moving=moving,
            displacement_mesh=mesh,
            sampling_spacing=grid_spacing,
        )

    def upstream_cost():
        pooled_fixed = F.avg_pool3d(
            fixed_features,
            grid_spacing,
            stride=grid_spacing,
        )
        pooled_moving = F.avg_pool3d(
            moving_features,
            grid_spacing,
            stride=grid_spacing,
        )
        return upstream_correlate(
            pooled_fixed,
            pooled_moving,
            displacement_half_width,
            grid_spacing,
            spatial_shape,
            fixed_features.shape[1],
        )

    modular_forward_cost = modular_cost()
    upstream_forward_cost, upstream_forward_argmin = upstream_cost()
    modular_cost_seconds = _median_runtime(modular_cost)
    upstream_cost_seconds = _median_runtime(upstream_cost)
    pooled_fixed = F.avg_pool3d(
        fixed_features,
        grid_spacing,
        stride=grid_spacing,
    )
    pooled_moving = F.avg_pool3d(
        moving_features,
        grid_spacing,
        stride=grid_spacing,
    )

    torch.testing.assert_close(modular_forward_cost, upstream_forward_cost)
    assert torch.equal(modular_forward_cost.argmin(0), upstream_forward_argmin)

    modular_soft = coupled_convex(
        modular_forward_cost,
        modular_forward_cost.argmin(0),
        mesh,
        grid_spacing,
        spatial_shape,
    )
    upstream_soft = upstream_coupled_convex(
        upstream_forward_cost,
        upstream_forward_argmin,
        mesh,
        grid_spacing,
        spatial_shape,
    )
    torch.testing.assert_close(modular_soft, upstream_soft)

    modular_reverse_cost = _cost_volume(
        metric=metric,
        direction_index=1,
        fixed=moving,
        moving=fixed,
        displacement_mesh=mesh,
        sampling_spacing=grid_spacing,
    )
    upstream_reverse_cost, upstream_reverse_argmin = upstream_correlate(
        pooled_moving,
        pooled_fixed,
        displacement_half_width,
        grid_spacing,
        spatial_shape,
        fixed_features.shape[1],
    )
    modular_reverse_soft = coupled_convex(
        modular_reverse_cost,
        modular_reverse_cost.argmin(0),
        mesh,
        grid_spacing,
        spatial_shape,
    )
    upstream_reverse_soft = upstream_coupled_convex(
        upstream_reverse_cost,
        upstream_reverse_argmin,
        mesh,
        grid_spacing,
        spatial_shape,
    )
    scale = torch.tensor(
        [value // grid_spacing - 1 for value in spatial_shape],
        dtype=fixed_features.dtype,
    ).view(1, 3, 1, 1, 1) / 2
    modular_consistent, modular_inverse = inverse_consistency(
        (modular_soft / scale).flip(1),
        (modular_reverse_soft / scale).flip(1),
        iter=15,
    )
    upstream_consistent, upstream_inverse = upstream_inverse_consistency(
        (upstream_soft / scale).flip(1),
        (upstream_reverse_soft / scale).flip(1),
        iter=15,
    )
    torch.testing.assert_close(modular_consistent, upstream_consistent)
    torch.testing.assert_close(modular_inverse, upstream_inverse)

    def modular_initial_displacement():
        return _initial_displacement(
            metric=metric,
            fixed=fixed,
            moving=moving,
            solver_cfg=_solver_registration_cfg(n_iterations=0).solver,
            dtype=torch.float32,
        )

    modular_initial = modular_initial_displacement()
    modular_initial_seconds = _median_runtime(modular_initial_displacement)
    upstream_initial = F.interpolate(
        upstream_consistent.flip(1) * scale * grid_spacing,
        size=spatial_shape,
        mode="trilinear",
        align_corners=False,
    )
    torch.testing.assert_close(modular_initial, upstream_initial)

    print(
        f"ConvexAdam runtime | cost modular={modular_cost_seconds:.6f}s "
        f"upstream={upstream_cost_seconds:.6f}s "
        f"ratio={modular_cost_seconds / upstream_cost_seconds:.3f} | "
        f"full modular convex stage={modular_initial_seconds:.6f}s"
    )


def test_plain_convex_adam_matches_upstream_all_optimization_stages():
    fixed_3d = torch.rand(
        (12, 14, 16),
        generator=torch.Generator().manual_seed(6),
    )
    moving_3d = torch.roll(fixed_3d, shifts=1, dims=0)
    expected = convex_adam_pt(
        img_fixed=fixed_3d,
        img_moving=moving_3d,
        mind_r=1,
        mind_d=2,
        lambda_weight=1.25,
        grid_sp=2,
        disp_hw=1,
        selected_niter=2,
        selected_smooth=0,
        grid_sp_adam=2,
        ic=True,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    fixed = fixed_3d[None, None]
    moving = moving_3d[None, None]
    actual = ConvexAdamSolver(
        registration_cfg=_solver_registration_cfg(n_iterations=2),
        device="cpu",
        convex_stage_metric=None,
    ).register(
        metric=MINDSSCMetric(_mindssc_cfg()),
        sample=_sample(fixed, moving),
        sample_dir=None,
    )["displacement"]
    expected = torch.from_numpy(expected).permute(3, 0, 1, 2).float()

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_anatomix_preprocess_reproduces_published_feature_concatenation():
    checkpoint = (
        Path(__file__).parents[1]
        / "third_party"
        / "anatomix"
        / "model-weights"
        / "anatomix.pth"
    )
    assert checkpoint.is_file(), f"missing upstream Anatomix checkpoint: {checkpoint}"
    cfg = OmegaConf.create(
        {
            "name": "anatomix",
            "checkpoint_path": str(checkpoint),
            "fixed_clip": [-0.5, 0.5],
            "moving_clip": None,
            "feature_scale": 0.1,
            "loss_scale": 12.0,
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
            "mind": {
                "enabled": True,
                "radius": 1,
                "dilation": 2,
                "mask": {
                    "erosion_kernel_size": 3,
                    "erosion_threshold": 0.9,
                    "downsample_factor": 2,
                },
            },
            "model": {
                "num_downs": 4,
                "channel_multiplier": 16,
                "output_channels": 16,
                "norm": "batch",
                "interpolation": "nearest",
                "pooling": "Max",
            },
            "sliding_window": {
                "roi_size": [32, 32, 32],
                "batch_size": 2,
                "overlap": 0.8,
                "sigma_scale": 0.25,
                "mode": "gaussian",
            },
        }
    )
    image = torch.linspace(-1.0, 1.0, 32**3).reshape(1, 1, 32, 32, 32)
    metric = build_metric(cfg, model=None)
    assert isinstance(metric, AnatomixMetric)

    actual = _preprocess(metric, image, role="fixed")
    with torch.no_grad():
        expected_mind = MINDSSC(image, radius=1, dilation=2, device=image.device)
        expected_network = metric.model(_minmax(image, (-0.5, 0.5)))

    actual_values = mapping_values(actual)
    assert actual_values.shape == (1, 28, 32, 32, 32)
    torch.testing.assert_close(actual_values[:, :12], expected_mind)
    torch.testing.assert_close(
        actual_values[:, 12:],
        0.1 * expected_network,
        rtol=1e-4,
        atol=1e-5,
    )

    # With role-specific clipping disabled, the full Anatomix+ConvexAdam
    # integration must reproduce identity for an identical pair.
    cfg.fixed_clip = None
    solution = ConvexAdamSolver(
        registration_cfg=_solver_registration_cfg(n_iterations=1),
        device="cpu",
        convex_stage_metric=None,
    ).register(
        metric=metric,
        sample=_sample(image, image),
        sample_dir=None,
    )
    torch.testing.assert_close(
        solution["displacement"],
        torch.zeros_like(solution["displacement"]),
        atol=1e-6,
        rtol=0.0,
    )


def test_parameterized_anatomix_metric_reproduces_ants_ours_channels():
    checkpoint = (
        Path(__file__).parents[1]
        / "third_party"
        / "anatomix"
        / "model-weights"
        / "anatomix.pth"
    )
    cfg = OmegaConf.create(
        {
            "name": "anatomix",
            "checkpoint_path": str(checkpoint),
            "fixed_clip": [-0.5, 0.5],
            "moving_clip": None,
            "feature_scale": 1.0,
            "loss_scale": 1.0,
            "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
            "mind": {
                "enabled": False,
                "radius": 1,
                "dilation": 2,
                "mask": {
                    "erosion_kernel_size": 3,
                    "erosion_threshold": 0.9,
                    "downsample_factor": 2,
                },
            },
            "model": {
                "num_downs": 4,
                "channel_multiplier": 16,
                "output_channels": 16,
                "norm": "batch",
                "interpolation": "nearest",
                "pooling": "Max",
            },
            "sliding_window": {
                "roi_size": [32, 32, 32],
                "batch_size": 2,
                "overlap": 0.8,
                "sigma_scale": 0.25,
                "mode": "gaussian",
            },
        }
    )
    image = torch.linspace(-1.0, 1.0, 32**3).reshape(1, 1, 32, 32, 32)
    metric = AnatomixMetric(cfg)

    actual = mapping_values(_preprocess(metric, image, role="fixed"))
    with torch.no_grad():
        expected = metric.model(_minmax(image, (-0.5, 0.5)))

    assert actual.shape == (1, 16, 32, 32, 32)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "profile,metric_name",
    [
        ("lumir_convex_adam_mindssc", "mindssc"),
        ("lumir_convex_adam_anatomix", "anatomix"),
        ("lumir_convex_adam_deepmi", "deepmi"),
    ],
)
def test_convex_adam_hpo_profiles_use_one_metric_for_both_stages(
    profile,
    metric_name,
):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/registration_hpo={profile}",
            ],
        )

    assert cfg.eval.registration.metric.name == metric_name
    assert cfg.eval.registration.solver.name == "convex_adam"
    assert cfg.eval.registration.solver.coupled_convex_variant == "convex_adam"
    assert cfg.eval.registration.solver.convex_stage_metric is None
    assert cfg.eval.registration.hpo.study_name == f"convex_adam_{metric_name}"
    assert {
        parameter.path
        for parameter in cfg.eval.registration.hpo.search_space.values()
        if str(parameter.path).startswith("eval.registration.solver")
    } == {
        "eval.registration.solver.adam_grid_spacing",
        "eval.registration.solver.lambda_weight",
        "eval.registration.solver.grid_spacing",
        "eval.registration.solver.displacement_half_width",
        "eval.registration.solver.learning_rate",
    }
