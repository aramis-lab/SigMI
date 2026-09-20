from dataclasses import fields, is_dataclass
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import ast
import sys
from pathlib import Path

from composable_mapping import LinearInterpolator
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest
import optuna

from eval.registration.hpo import study as study_module
import torch

from eval.registration.mapping_utils import registration_sample_mapping, moving_voxel_displacement
from eval.registration.hpo.study import apply_hpo_parameters, build_search_distributions
from eval.registration.solvers.factory import build_solver
from eval.registration.solvers.locor import LoCoRSolver, build_locor_parameters


ROOT = Path(__file__).parents[1]
UPSTREAM = ROOT / "third_party/locor/src/locor"
OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def _config():
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
        return compose(config_name="pipeline", overrides=[
            "run.name=locor_test", "eval/registration=locor",
            "eval.registration.solver.use_masks=true",
            # Explicit upstream defaults for parity tests; production requires HPO values.
            "eval.registration.solver.feature_learning_rate=0.01",
            "eval.registration.solver.base_dense_learning_rate=0.04",
            "eval.registration.solver.n_features=5",
            "eval.registration.solver.regularization_base_weight=400.0",
            "eval.registration.solver.initial.transformation_learning_rate=0.005",
            "eval.registration.solver.image_parameters.similarity_sliding_window_std=0.8",
        ]).eval.registration


def _sample():
    generator = torch.Generator().manual_seed(123)
    fixed = torch.rand((1, 1, 12, 14, 16), generator=generator)
    affine = torch.diag(torch.tensor([1.2, 1.7, 2.1, 1.0], dtype=torch.float64))
    moving_affine = affine.clone()
    moving_affine[:3, 3] = torch.tensor([0.2, -0.3, 0.4])
    mask = torch.ones_like(fixed, dtype=torch.bool)
    mask[:, :, :1] = False
    return {
        "fixed": fixed,
        "moving": torch.roll(fixed, shifts=1, dims=2),
        "fixed_mask": mask,
        "moving_mask": mask.clone(),
        "fixed_nifti_affine": affine,
        "moving_nifti_affine": moving_affine,
        "initial_affine": torch.eye(3, 4),
    }


def _mappings(sample):
    return tuple(registration_sample_mapping(sample, role, "cpu", True)
                 for role in ("fixed", "moving"))


@pytest.fixture
def upstream(monkeypatch):
    if not UPSTREAM.is_dir():
        pytest.skip("upstream comparison requires the optional third_party/locor checkout")
    monkeypatch.syspath_prepend(str(UPSTREAM.parent))
    registration = import_module("locor.registration")
    defaults = import_module("locor.default_config")
    assert Path(registration.__file__).resolve() == UPSTREAM / "registration.py"
    return registration, defaults


def _assert_parameters_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif is_dataclass(expected):
        assert [field.name for field in fields(actual)] == [field.name for field in fields(expected)]
        for field in fields(expected):
            _assert_parameters_equal(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            _assert_parameters_equal(actual_item, expected_item)
    elif type(expected).__name__ == "AffineTransformationTypeDefinition":
        for name in ("translation", "rotation", "scale", "shear"):
            assert getattr(actual, name) == getattr(expected, name)
    elif type(expected).__name__ in ("BendingEnergy", "Diffusion"):
        assert type(actual).__name__ == type(expected).__name__
    else:
        assert actual == expected


def test_vendored_core_is_byte_identical(upstream):
    for path in (ROOT / "eval/registration/locor_upstream").glob("*.py"):
        assert path.read_bytes() == (UPSTREAM / path.name).read_bytes(), path.name


def test_hydra_defaults_match_every_upstream_parameter(upstream):
    _, defaults = upstream
    reference, moving = _mappings(_sample())
    actual = build_locor_parameters(_config().solver, reference, moving)
    expected = defaults.build_config(defaults.ConfigBuildingArguments(reference, moving))
    _assert_parameters_equal(actual, expected)


def test_locor_is_standalone_and_rejects_external_metrics():
    cfg = _config()
    assert cfg.metric is None
    solver = build_solver(cfg, "cpu", None)
    assert isinstance(solver, LoCoRSolver)
    assert solver.standalone
    with pytest.raises(AssertionError, match="does not accept"):
        solver.register(object(), None, None)
    cfg.metric = {"name": "mindssc"}
    with pytest.raises(AssertionError, match="requires eval.registration.metric=null"):
        build_solver(cfg, "cpu", None)
    with pytest.raises(AssertionError, match="requires metric=null"):
        LoCoRSolver(cfg, "cpu")


def test_hydra_wires_independent_image_and_regularization_parameters():
    cfg = _config().solver
    reference, moving = _mappings(_sample())
    cfg.initial.enabled = False
    cfg.feature_extraction_parameters_reference.n_features = 7
    cfg.feature_extraction_parameters_reference.n_hidden_features = [3, 4]
    cfg.feature_extraction_parameters_moving.n_features = 8
    cfg.feature_extraction_parameters_moving.n_hidden_features = [5]
    stage = cfg.dense_stages[0]
    stage.n_iterations = 3
    stage.feature_learning_rate = 0.023
    stage.deformation_learning_rate = 0.031
    stage.spline_grid_spacing_multiplier = 7
    stage.deformation_sampling_spacing_multiplier = 3
    stage.n_scalings_and_squarings = 4
    image = stage.moving_image_parameters
    image.image_sampling_spacing_multiplier = 1.5
    image.similarity_sliding_window_stride = [1, 2, 3]
    image.similarity_sliding_window_std = 0.9
    image.sampling_coordinates_padding = 2
    image.matrix_solve_epsilon = 0.002
    image.similarity_logarithm_epsilon = 0.003
    image.truncate_sliding_window_at_n_stds = 2.5
    image.truncate_image_smoothing_at_n_stds = 3.5
    stage.reference_regularization_parameters = None
    stage.moving_regularization_parameters = {
        "weight": 13, "loss": "bending_energy",
        "scale_weight_by_image_sampling_spacing_squared": False,
    }
    params = build_locor_parameters(cfg, reference, moving)
    assert params.affine_stage_parameters is None
    assert params.feature_extraction_parameters_reference.n_features == 7
    assert params.feature_extraction_parameters_reference.n_hidden_features == [3, 4]
    assert params.feature_extraction_parameters_moving.n_features == 8
    assert params.feature_extraction_parameters_moving.n_hidden_features == [5]
    dense = params.dense_stage_parameters[0]
    assert (dense.n_iterations, dense.feature_learning_rate, dense.deformation_learning_rate,
            dense.n_scalings_and_squarings) == (3, 0.023, 0.031, 4)
    torch.testing.assert_close(dense.spline_grid_spacing, 7 * reference.coordinate_system.grid_spacing_cpu())
    torch.testing.assert_close(dense.deformation_sampling_spacing, 3 * reference.coordinate_system.grid_spacing_cpu())
    assert dense.reference_regularization_parameters is None
    assert dense.moving_regularization_parameters.weight == 13
    actual = dense.moving_image_parameters
    torch.testing.assert_close(actual.image_sampling_spacing, 1.5 * moving.coordinate_system.grid_spacing_cpu())
    torch.testing.assert_close(actual.similarity_sliding_window_std, 0.9 * actual.image_sampling_spacing)
    assert actual.similarity_sliding_window_stride == [1, 2, 3]
    assert actual.sampling_coordinates_padding == 2
    assert actual.matrix_solve_epsilon == 0.002
    assert actual.similarity_logarithm_epsilon == 0.003
    assert actual.truncate_sliding_window_at_n_stds == 2.5
    assert actual.truncate_image_smoothing_at_n_stds == 3.5


@pytest.mark.parametrize("visualize", [False, True])
def test_standalone_matches_upstream_affine_and_dense_registration(upstream, tmp_path, visualize):
    upstream_registration, defaults = upstream
    torch.set_num_threads(1)
    cfg = _config()
    solver = cfg.solver
    solver.initial.n_iterations = 1
    solver.initial.reference_image_parameters.image_sampling_spacing_multiplier = 1
    solver.initial.moving_image_parameters.image_sampling_spacing_multiplier = 1
    solver.dense_stages = solver.dense_stages[-1:]
    solver.dense_stages[0].n_iterations = 1
    for features in (solver.feature_extraction_parameters_reference,
                     solver.feature_extraction_parameters_moving):
        features.n_features = 2
        features.n_hidden_features = [2]
    sample = _sample()
    reference, moving = _mappings(sample)
    expected_params = defaults.build_config(defaults.ConfigBuildingArguments(reference, moving))
    expected_params.affine_stage_parameters.n_iterations = 1
    for image, mapping in ((expected_params.affine_stage_parameters.reference_image_parameters, reference),
                           (expected_params.affine_stage_parameters.moving_image_parameters, moving)):
        image.image_sampling_spacing = mapping.coordinate_system.grid_spacing_cpu()
        image.similarity_sliding_window_std = 0.8 * image.image_sampling_spacing
    expected_params.dense_stage_parameters = expected_params.dense_stage_parameters[-1:]
    expected_params.dense_stage_parameters[0].n_iterations = 1
    for features in (expected_params.feature_extraction_parameters_reference,
                     expected_params.feature_extraction_parameters_moving):
        features.n_features = 2
        features.n_hidden_features = [2]
    _assert_parameters_equal(build_locor_parameters(solver, reference, moving), expected_params)
    torch.manual_seed(91)
    deformation, _ = upstream_registration.register(reference, moving, expected_params, [torch.device("cpu")])
    deformation = deformation.resample_to(reference.coordinate_system)
    expected_displacement = moving_voxel_displacement(deformation, moving)[0]
    expected_warped = (moving.modify_sampler(LinearInterpolator(extrapolation_mode="zeros"))
                       @ deformation).resample_to(reference.coordinate_system).sample().generate_values()
    torch.manual_seed(91)
    result = build_solver(cfg, "cpu", None).register(None, sample, tmp_path if visualize else None)
    torch.testing.assert_close(result["displacement"], expected_displacement, rtol=0, atol=0)
    torch.testing.assert_close(result["warped_moving"], expected_warped, rtol=0, atol=0)
    assert result["displacement"].shape == (3, 12, 14, 16)
    assert torch.isfinite(result["displacement"]).all()
    assert result["history"] == [{"step": 2, "stage": "locor", "stage_step": 2, "loss": None}]
    assert len(result["debug_warped"]) == int(visualize)


def test_affine_stage_hydra_overrides():
    cfg = _config().solver
    reference, moving = _mappings(_sample())
    cfg.initial.n_iterations = 7
    cfg.initial.feature_learning_rate = 0.02
    cfg.initial.transformation_learning_rate = 0.03
    cfg.initial.transformation_type.scale = False
    cfg.initial.transformation_type.shear = False
    cfg.initial.reference_image_parameters.image_sampling_spacing_multiplier = 3
    cfg.initial.moving_image_parameters.image_sampling_spacing_multiplier = 2
    params = build_locor_parameters(cfg, reference, moving).affine_stage_parameters
    assert (params.n_iterations, params.feature_learning_rate,
            params.transformation_learning_rate) == (7, 0.02, 0.03)
    assert params.transformation_type.translation
    assert params.transformation_type.rotation
    assert not params.transformation_type.scale
    assert not params.transformation_type.shear
    torch.testing.assert_close(params.reference_image_parameters.image_sampling_spacing,
                               3 * reference.coordinate_system.grid_spacing_cpu())
    torch.testing.assert_close(params.moving_image_parameters.image_sampling_spacing,
                               2 * moving.coordinate_system.grid_spacing_cpu())


def test_identity_world_mapping_keeps_xyz_header_offsets():
    cfg = _config()
    cfg.solver.initial.enabled = False
    cfg.solver.dense_stages = []
    sample = _sample()
    result = build_solver(cfg, "cpu", None).register(None, sample, None)
    expected = -sample["moving_nifti_affine"][:3, 3] / torch.diag(sample["moving_nifti_affine"])[:3]
    torch.testing.assert_close(result["displacement"], expected.float()[:, None, None, None]
                               .expand(3, 12, 14, 16), rtol=0, atol=2e-6)
    assert result["displacement"].dtype == torch.float32
    assert result["displacement"].device.type == "cpu"


def test_lumir_hpo_parameters_reach_both_sides_and_all_stages():
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
        cfg = compose(config_name="pipeline", overrides=[
            "run.name=locor_hpo_test", "eval/registration=locor",
            "data@eval.registration.data=lumir",
            "eval/registration/hpo=locor_brain",
            "eval.registration.dataset.split=val",
        ])
    hpo = cfg.eval.registration.hpo
    assert hpo.search.n_trials == 50
    assert hpo.selection.n_candidates == 3
    assert list(hpo.selection.repeat_seeds) == [1001, 1002, 1003]
    assert hpo.selection.method == "posterior_repeats"
    assert cfg.eval.registration.metric is None
    assert cfg.eval.registration.data.name == "lumir"
    values = dict(regularization_weight=100, affine_learning_rate=0.02,
                  base_dense_learning_rate=0.03, feature_learning_rate=0.04,
                  sliding_window_std=1.3, n_features=2)
    assert set(build_search_distributions(hpo.search_space)) == set(values)
    solver = apply_hpo_parameters(cfg, hpo, values).eval.registration.solver
    assert solver.feature_extraction_parameters_reference.n_features == 2
    assert solver.feature_extraction_parameters_moving.n_features == 2
    assert solver.initial.transformation_learning_rate == 0.02
    for stage, factor in zip(solver.dense_stages, [4, 4, 2, 2, 1]):
        assert stage.deformation_learning_rate == pytest.approx(factor * 0.03)
        assert stage.feature_learning_rate == 0.04
        assert stage.reference_regularization_parameters.weight == 100
        assert stage.reference_image_parameters.similarity_sliding_window_std == 1.3
        assert stage.moving_image_parameters.similarity_sliding_window_std == 1.3


SUBMISSION = ROOT / "third_party/locor_remind2reg_submission_code"
# Explicit published settings for parity tests only; HPO uses normal HEBO proposals.
SUBMISSION_PARAMETERS = dict(
    regularization_weight=100.0, affine_learning_rate=0.005,
    base_dense_learning_rate=0.005, feature_learning_rate=0.01,
    sliding_window_std=1.4, n_features=5,
)


def _resect_config():
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
        cfg = compose(config_name="pipeline", overrides=["eval/registration=locor_resect"])
    return cfg


@pytest.fixture
def submission(monkeypatch):
    if not SUBMISSION.is_dir():
        pytest.skip("submission parity requires optional extracted third_party code")
    # Load the extracted fork under its own name, avoiding the default locor fixture.
    spec = spec_from_file_location("submission_locor", SUBMISSION / "locor/__init__.py",
                                  submodule_search_locations=[str(SUBMISSION / "locor")])
    package = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "submission_locor", package)
    spec.loader.exec_module(package)
    registration = import_module("submission_locor.registration")
    parameters = import_module("submission_locor.config_parameters")
    affine = import_module("submission_locor.affine_transformation")
    monkeypatch.setitem(sys.modules, "locor.config_parameters", parameters)
    monkeypatch.setitem(sys.modules, "locor.affine_transformation", affine)
    monkeypatch.syspath_prepend(str(SUBMISSION))
    spec = spec_from_file_location("submission_config", SUBMISSION / "config_final.py")
    defaults = module_from_spec(spec)
    spec.loader.exec_module(defaults)
    return registration, defaults


def test_submission_definitions_are_unchanged_and_not_duplicated(submission):
    base = ROOT / "eval/registration/locor_upstream"
    for module in ("registration", "config_parameters", "feature_extractor"):
        source_text = (SUBMISSION / f"locor/{module}.py").read_text()
        actual_text = (base / f"remind2reg/{module}.py").read_text()
        originals = {n.name: n for n in ast.parse(source_text).body
                     if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        parent = {n.name: ast.dump(n) for n in ast.parse((base / f"{module}.py").read_text()).body
                  if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        actual = {n.name: n for n in ast.parse(actual_text).body
                  if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for name, node in originals.items():
            if parent.get(name) == ast.dump(node):
                assert name not in actual
            else:
                assert ast.get_source_segment(actual_text, actual[name]) == ast.get_source_segment(source_text, node)
    assert (base / "remind2reg/diffusion.py").read_text().split("\n", 1)[1] == (SUBMISSION / "diffusion.py").read_text()


def test_resect_hpo_and_submission_parameter_parity(submission):
    _, defaults = submission
    cfg = _resect_config()
    hpo = cfg.eval.registration.hpo
    assert cfg.eval.registration.data.name == "resect"
    assert cfg.eval.registration.solver.use_masks
    assert type(build_solver(cfg.eval.registration, "cpu", None)) is LoCoRSolver
    assert cfg.eval.registration.metric is None
    assert hpo.objective.direction == "minimize"
    assert hpo.objective.metric == "curious2018_tre_mean_mm"
    assert hpo.search.n_trials == 50
    assert hpo.selection.n_candidates == 3
    assert len(hpo.selection.repeat_seeds) == 3
    for parameter in hpo.search_space.values():
        assert OmegaConf.select(cfg, parameter.path) is None
    cfg = apply_hpo_parameters(cfg, hpo, SUBMISSION_PARAMETERS)
    reference, moving = _mappings(_sample())
    actual = build_locor_parameters(cfg.eval.registration.solver, reference, moving)
    expected = defaults.build_config(defaults.ConfigBuildingArguments(reference, moving))
    _assert_parameters_equal(actual, expected)


def test_resect_matches_submission_with_rigid_and_both_diffusion_stages(submission):
    registration, defaults = submission
    torch.set_num_threads(1)
    cfg = _resect_config()
    cfg = apply_hpo_parameters(cfg, cfg.eval.registration.hpo,
                               SUBMISSION_PARAMETERS)
    reg = cfg.eval.registration
    sample = _sample()
    sample["moving_mask"] = None  # RESECT table-1 ROI belongs to fixed ultrasound only.
    reference, moving = _mappings(sample)
    expected = defaults.build_config(defaults.ConfigBuildingArguments(reference, moving))
    reg.solver.initial.n_iterations = 2
    expected.affine_stage_parameters.n_iterations = 2
    for stage, original in zip(reg.solver.dense_stages, expected.dense_stage_parameters):
        stage.n_iterations = 2
        original.n_iterations = 2
    _assert_parameters_equal(build_locor_parameters(reg.solver, reference, moving), expected)
    torch.manual_seed(91)
    deformation, _ = registration.register(reference, moving, expected, devices=[torch.device("cpu")])
    deformation = deformation.resample_to(reference.coordinate_system)
    expected_displacement = moving_voxel_displacement(deformation, moving)[0]
    expected_warped = (moving.modify_sampler(LinearInterpolator(extrapolation_mode="zeros"))
                       @ deformation).resample_to(reference.coordinate_system).sample().generate_values()
    torch.manual_seed(91)
    result = build_solver(reg, "cpu", None).register(None, sample, None)
    torch.testing.assert_close(result["displacement"], expected_displacement, rtol=0, atol=0)
    torch.testing.assert_close(result["warped_moving"], expected_warped, rtol=0, atol=0)
    assert torch.isfinite(result["displacement"]).all()
    assert result["history"][0]["step"] == 6


def test_resect_hpo_uses_hebo_proposals_and_resumes(tmp_path, monkeypatch):
    cfg = _resect_config()
    hpo = cfg.eval.registration.hpo
    hpo.search.n_trials = 3
    monkeypatch.setattr(study_module, "_validation_sample_ids", lambda cfg, output_dir: ["case"])
    monkeypatch.setattr(study_module, "_run_or_load_evaluation", lambda **kwargs: {
        "curious2018_tre_mean_mm": sum(float(v) for v in kwargs["parameters"].values())
    })
    monkeypatch.setattr(study_module, "best_posterior_trial_numbers",
                        lambda study, sampler, n_candidates, repeats: [0, 1, 2])
    summary = study_module.run_registration_hpo(cfg, None, tmp_path)
    resumed = study_module.run_registration_hpo(cfg, None, tmp_path)
    study = optuna.load_study(study_name="locor_resect", storage=f"sqlite:///{tmp_path / 'study.sqlite3'}")
    assert len(study.trials) == 3
    assert study.trials[0].system_attrs["hebo_suggestion"]["sobol_draws"] > 0
    assert all("hebo_suggestion" in trial.system_attrs for trial in study.trials)
    assert summary["selected_trial"] == resumed["selected_trial"]
    assert len(summary["candidate_trials"]) == 3
    assert all(len(candidate["repeat_values"]) == 3 for candidate in summary["candidate_trials"])
