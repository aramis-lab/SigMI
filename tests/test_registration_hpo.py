from pathlib import Path

from hydra import compose, initialize_config_dir
from hebo.acq_optimizers.evolution_optimizer import EvolutionOpt
from hebo.optimizers import hebo as hebo_module
import numpy as np
import optuna
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from omegaconf import OmegaConf
import pytest

from eval.metrics.exceptions import (
    EmptyMetricOverlapError,
    InvalidMetricSupportError,
)
from eval.registration.hpo import study as study_module
from eval.registration.hpo.hebo_sampler import HEBOSampler
from eval.registration.hpo.candidate_selection import (
    best_posterior_trial_numbers,
)
from eval.registration.hpo.study import (
    build_search_distributions,
)


CONFIG_DIR = Path(__file__).parents[1] / "config"


DATASETS = ("lumir", "learn2reg_abdomen_mrct")
PROFILES = (
    ("convex_adam", "sigmi"),
    ("convex_adam", "anatomix"),
    ("convex_adam", "mindssc"),
    ("multires_svf", "locor"),
    ("multires_svf", "sigmi"),
)
CURIOUS_PROFILES = (
    (
        "convex_adam",
        "mindssc",
        "curious2018_remind_convex_adam_mindssc",
    ),
    (
        "convex_adam",
        "sigmi",
        "curious2018_remind_convex_adam_sigmi_bs32_100k",
    ),
    (
        "multires_svf",
        "locor",
        "curious2018_remind_multires_svf_locor",
    ),
    (
        "multires_svf",
        "sigmi",
        "curious2018_remind_multires_svf_sigmi_bs32_100k",
    ),
)


def _profile_name(dataset, solver, metric):
    return f"{dataset}_{solver}_{metric}"


def _compose_profile(dataset, solver, metric):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/registration_hpo="
                f"{_profile_name(dataset, solver, metric)}",
            ],
        )


def _compose_comparison_profile(profile):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/registration_comparison={profile}",
            ],
        )


def _parameter_signature(parameter_cfg):
    if parameter_cfg.distribution == "categorical":
        return ("categorical", tuple(parameter_cfg.choices))
    return (
        str(parameter_cfg.distribution),
        parameter_cfg.low,
        parameter_cfg.high,
        bool(parameter_cfg.log),
    )


CONVEX_ADAM_SOLVER_SPACE = {
    "adam_grid_spacing": ("int", 1, 2, False),
    "lambda_weight": ("float", 1.0e-2, 1.0e2, True),
    "grid_spacing": ("int", 2, 6, False),
    "displacement_half_width": ("int", 1, 6, False),
    "deformation_learning_rate": ("float", 1.0e-2, 1.0e2, True),
}

MULTIRES_SVF_SOLVER_SPACE = {
    "regularization_weight": ("float", 1.0e-1, 1.0e4, True),
    "initial_transformation_learning_rate": (
        "float",
        1.0e-3,
        1.0e-1,
        True,
    ),
    "base_dense_learning_rate": ("float", 1.0e-3, 1.0e-1, True),
}

LOCOR_METRIC_SPACE = {
    "feature_learning_rate": ("float", 1.0e-3, 1.0e-1, True),
    "window_std": ("float", 0.35, 4.0, False),
    "n_features": ("int", 1, 5, False),
}


def _expected_search_space(dataset, solver, metric):
    expected = dict(
        CONVEX_ADAM_SOLVER_SPACE
        if solver == "convex_adam"
        else MULTIRES_SVF_SOLVER_SPACE
    )
    if metric == "sigmi":
        expected["stride"] = ("int", 1, 8, False)
    if metric == "locor":
        expected.update(LOCOR_METRIC_SPACE)
        if solver == "convex_adam":
            expected["static_feature_learning_rate"] = (
                "float",
                1.0e-3,
                1.0e-1,
                True,
            )
    if dataset in ("learn2reg_abdomen_mrct", "curious2018"):
        expected["use_masks"] = ("categorical", (False, True))
    return expected


def _assert_search_space_covers_current_defaults(cfg):
    for parameter in cfg.eval.registration.hpo.search_space.values():
        value = OmegaConf.select(cfg, str(parameter.path))
        if parameter.distribution == "categorical":
            assert value in parameter.choices
        else:
            assert parameter.low <= value <= parameter.high


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("solver,metric", PROFILES)
def test_all_registration_hpo_profiles_compose(dataset, solver, metric):
    cfg = _compose_profile(dataset, solver, metric)
    hpo_cfg = cfg.eval.registration.hpo
    actual = {
        name: _parameter_signature(parameter_cfg)
        for name, parameter_cfg in hpo_cfg.search_space.items()
    }

    assert actual == _expected_search_space(dataset, solver, metric)
    assert hpo_cfg.study_name == f"{solver}_{metric}"
    assert "method" not in hpo_cfg
    assert cfg.run.name == "test"
    assert cfg.eval.registration.metric.name == metric
    assert cfg.eval.registration.solver.name == solver
    assert cfg.eval.registration.dataset.split == "val"
    assert cfg.eval.registration.dataset.n_samples is None
    assert cfg.eval.registration.dataset.sample_ids is None
    assert cfg.eval.registration.data.metadata.filename == (
        "lumir.json" if dataset == "lumir" else "abdomen.json"
    )
    assert hpo_cfg.sampler.name == "hebo"
    assert hpo_cfg.search.n_trials == 50
    assert hpo_cfg.selection.n_candidates == 3
    assert hpo_cfg.selection.posterior_repeats == 50
    assert list(hpo_cfg.selection.repeat_seeds) == [1001, 1002, 1003]
    assert hpo_cfg.objective.direction == "maximize"
    assert hpo_cfg.objective.constraint is None
    _assert_search_space_covers_current_defaults(cfg)
    if dataset == "lumir":
        assert cfg.eval.registration.data.name == "lumir"
        assert hpo_cfg.objective.metric == "lumir_public_dice_mean"
        assert cfg.eval.registration.solver.use_masks is False
    else:
        assert cfg.eval.registration.data.name == (
            "abdomen"
        )
        assert hpo_cfg.objective.metric == (
            "learn2reg_abdomen_mrct_dice_mean"
        )


@pytest.mark.parametrize(
    "solver,metric,comparison_profile",
    CURIOUS_PROFILES,
)
def test_curious2018_registration_hpo_profiles_compose(
    solver,
    metric,
    comparison_profile,
):
    cfg = _compose_profile("curious2018", solver, metric)
    comparison_cfg = _compose_comparison_profile(comparison_profile)
    hpo_cfg = cfg.eval.registration.hpo
    actual = {
        name: _parameter_signature(parameter_cfg)
        for name, parameter_cfg in hpo_cfg.search_space.items()
    }

    assert actual == _expected_search_space("curious2018", solver, metric)
    assert hpo_cfg.study_name == f"{solver}_{metric}"
    assert cfg.eval.registration.data.name == "resect"
    assert cfg.eval.registration.metric.name == metric
    assert cfg.eval.registration.solver.name == solver
    assert cfg.eval.registration.solver.use_masks is True
    assert OmegaConf.to_container(
        cfg.eval.registration.solver,
        resolve=True,
    ) == OmegaConf.to_container(
        comparison_cfg.eval.registration.solver,
        resolve=True,
    )
    assert OmegaConf.to_container(
        cfg.eval.registration.metric,
        resolve=True,
    ) == OmegaConf.to_container(
        comparison_cfg.eval.registration.metric,
        resolve=True,
    )
    assert cfg.eval.registration.data.metadata.filename == (
        "resect.json"
    )
    assert cfg.eval.registration.dataset.split == "val"
    assert cfg.eval.registration.dataset.n_samples is None
    assert cfg.eval.registration.dataset.sample_ids is None
    assert hpo_cfg.objective.metric == "curious2018_tre_mean_mm"
    assert hpo_cfg.objective.direction == "minimize"
    assert hpo_cfg.objective.constraint is None
    assert hpo_cfg.search.n_trials == 50
    assert hpo_cfg.selection.n_candidates == 3
    assert list(hpo_cfg.selection.repeat_seeds) == [1001, 1002, 1003]
    assert cfg.eval.registration.visualization.max_samples == 0
    _assert_search_space_covers_current_defaults(cfg)
    if metric == "sigmi":
        assert cfg.eval.target.run_id == comparison_cfg.eval.target.run_id
        assert cfg.eval.target.checkpoint_glob == (
            comparison_cfg.eval.target.checkpoint_glob
        )


@pytest.mark.parametrize(
    "profile,transformation_type,transformation_learning_rate",
    [
        (
            "lumir_multires_svf_sigmi_bs32_hpo",
            "affine",
            0.0010341229190643252,
        ),
        (
            "abdomen_multires_svf_sigmi_bs32_hpo",
            "affine",
            0.05050887824067606,
        ),
        (
            "curious2018_multires_svf_locor_hpo_test",
            "rigid",
            0.0010038965353484557,
        ),
        (
            "curious2018_multires_svf_sigmi_bs32_hpo_test",
            "rigid",
            0.001000098769038046,
        ),
        (
            "curious2018_slicer_demo",
            "rigid",
            0.001509444933280558,
        ),
    ],
)
def test_selected_multires_svf_profiles_use_initial_namespace(
    profile,
    transformation_type,
    transformation_learning_rate,
):
    cfg = _compose_comparison_profile(profile)
    solver_cfg = cfg.eval.registration.solver

    assert "affine" not in solver_cfg
    assert solver_cfg.initial.transformation_type == transformation_type
    assert (
        solver_cfg.initial.transformation_learning_rate
        == transformation_learning_rate
    )


@pytest.mark.parametrize("solver", ("convex_adam", "multires_svf"))
def test_sigmi_searches_arbitrary_integer_stride(solver):
    cfg = _compose_profile("lumir", solver, "sigmi")
    metric_cfg = cfg.eval.registration.metric

    assert set(metric_cfg) == {
        "name",
        "stride",
        "cost_volume",
        "inference_dtype",
    }
    assert metric_cfg.stride == 1
    assert metric_cfg.cost_volume == "negative_pmi"
    assert metric_cfg.inference_dtype == "bfloat16"
    assert {
        str(parameter.path)
        for parameter in cfg.eval.registration.hpo.search_space.values()
        if str(parameter.path).startswith("eval.registration.metric")
    } == {"eval.registration.metric.stride"}
    stride = cfg.eval.registration.hpo.search_space.stride
    assert stride.distribution == "int"
    assert stride.low == 1
    assert stride.high == 8
    assert stride.log is False


@pytest.mark.parametrize("solver", ("convex_adam", "multires_svf"))
def test_abdomen_sigmi_searches_whether_roi_masks_are_used(solver):
    cfg = _compose_profile(
        "learn2reg_abdomen_mrct",
        solver,
        "sigmi",
    )
    use_masks = cfg.eval.registration.hpo.search_space.use_masks
    assert str(use_masks.path) == "eval.registration.solver.use_masks"
    assert list(use_masks.choices) == [False, True]
    assert set(cfg.eval.registration.metric) == {
        "name",
        "stride",
        "cost_volume",
        "inference_dtype",
    }
    assert cfg.eval.registration.metric.cost_volume == "negative_pmi"
    assert cfg.eval.registration.metric.inference_dtype == "bfloat16"


@pytest.mark.parametrize("metric", ("locor", "sigmi"))
def test_remind2reg_multires_svf_profiles_search_masks(metric):
    cfg = _compose_profile("remind2reg_2025", "multires_svf", metric)
    hpo_cfg = cfg.eval.registration.hpo
    use_masks = hpo_cfg.search_space.use_masks

    assert cfg.eval.registration.data.name == "remind2reg-2025"
    assert cfg.eval.registration.metric.name == metric
    assert cfg.eval.registration.solver.name == "multires_svf"
    assert cfg.eval.registration.solver.initial.transformation_type == "rigid"
    assert cfg.eval.registration.solver.regularization.loss == "diffusion"
    assert (
        cfg.eval.registration.solver.regularization
        .scale_weight_by_image_sampling_spacing_squared
        is False
    )
    assert cfg.eval.registration.data.metadata.filename == (
        "dataset_metadata_fold_0.json"
    )
    assert cfg.eval.registration.dataset.split == "val"
    assert cfg.eval.registration.dataset.n_samples is None
    assert cfg.eval.registration.dataset.sample_ids is None
    assert hpo_cfg.objective.metric == "remind2reg_2025_tre_mean_mm_mean"
    assert hpo_cfg.objective.direction == "minimize"
    assert hpo_cfg.search.n_trials == 50
    assert hpo_cfg.selection.n_candidates == 3
    assert list(hpo_cfg.selection.repeat_seeds) == [1001, 1002, 1003]
    assert str(use_masks.path) == "eval.registration.solver.use_masks"
    assert list(use_masks.choices) == [False, True]
    assert cfg.eval.registration.solver.use_masks is False
    assert "zero_outside_mask" not in cfg.eval.registration.metric
    _assert_search_space_covers_current_defaults(cfg)


def test_multires_svf_solver_preserves_full_five_stage_schedule():
    cfg = _compose_profile("lumir", "multires_svf", "locor")

    assert [
        stage.n_iterations
        for stage in cfg.eval.registration.solver.dense_stages
    ] == [80, 80, 40, 40, 40]
    assert [
        stage.deformation_learning_rate_multiplier
        for stage in cfg.eval.registration.solver.dense_stages
    ] == [4.0, 4.0, 2.0, 2.0, 1.0]
    assert cfg.eval.registration.solver.initial.transformation_type == "affine"
    assert cfg.eval.registration.solver.regularization.loss == "bending_energy"
    assert (
        cfg.eval.registration.solver.regularization
        .scale_weight_by_image_sampling_spacing_squared
        is True
    )


def test_hebo_sampler_runs_and_restores_a_sequential_study(tmp_path):
    search_space = {
        "continuous": FloatDistribution(1.0e-3, 1.0e-1, log=True),
        "integer": IntDistribution(1, 5),
        "score": CategoricalDistribution(("cosine", "p_joint")),
    }
    sampler = HEBOSampler(search_space=search_space, seed=42)
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        storage=f"sqlite:///{tmp_path / 'study.sqlite3'}",
    )

    def objective(trial):
        continuous = trial.suggest_float(
            "continuous",
            1.0e-3,
            1.0e-1,
            log=True,
        )
        integer = trial.suggest_int("integer", 1, 5)
        score = trial.suggest_categorical("score", ["cosine", "p_joint"])
        return continuous + integer + float(score == "p_joint")

    study.optimize(objective, n_trials=3)
    restored_sampler = HEBOSampler(search_space=search_space, seed=42)
    restored_sampler.synchronize(study)
    candidates = best_posterior_trial_numbers(
        study=study,
        sampler=restored_sampler,
        n_candidates=2,
        repeats=1,
    )

    assert len(study.trials) == 3
    assert restored_sampler._hebo.y.shape == (3, 1)
    assert len(candidates) == 2
    assert set(candidates).issubset({0, 1, 2})


def test_hebo_sampler_observes_failed_trials_as_worst_objectives(tmp_path):
    search_space = {
        "continuous": FloatDistribution(1.0e-3, 1.0e-1, log=True),
    }
    sampler = HEBOSampler(search_space=search_space, seed=42)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        storage=f"sqlite:///{tmp_path / 'study.sqlite3'}",
    )

    def objective(trial):
        trial.suggest_float("continuous", 1.0e-3, 1.0e-1, log=True)
        if trial.number == 1:
            raise ValueError("invalid transformed geometry")
        return 0.5

    study.optimize(objective, n_trials=2, catch=(ValueError,))

    assert sampler._hebo.y.shape == (2, 1)
    assert sampler._hebo.y[1, 0] > sampler._hebo.y[0, 0]

    restored_sampler = HEBOSampler(search_space=search_space, seed=42)
    restored_sampler.synchronize(study)
    assert restored_sampler._hebo.y.shape == (2, 1)
    assert restored_sampler._hebo.y[1, 0] > restored_sampler._hebo.y[0, 0]


@pytest.mark.parametrize("space_name", ["convex_adam", "svf"])
def test_hebo_sampler_runs_first_model_based_suggestion(space_name, monkeypatch):
    class FastEvolutionOpt(EvolutionOpt):
        def __init__(self, design_space, acq, es=None, **conf):
            super().__init__(
                design_space,
                acq,
                es=es,
                pop=12,
                iters=2,
                verbose=False,
            )

    monkeypatch.setattr(hebo_module, "EvolutionOpt", FastEvolutionOpt)
    hpo_cfg = OmegaConf.load(CONFIG_DIR / f"eval/registration/hpo/search_space/{space_name}.yaml")
    search_space = build_search_distributions(hpo_cfg.search_space)
    sampler = HEBOSampler(search_space=search_space, seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial):
        study_module._suggest_parameters(trial, hpo_cfg.search_space)
        return float(trial.number)

    n_trials = len(search_space) + 2
    study.optimize(objective, n_trials=n_trials)

    assert len(study.trials) == n_trials
    assert sampler._hebo.y.shape == (n_trials, 1)


def test_registration_hpo_coordinator_writes_resumable_selection_artifacts(
    tmp_path,
    monkeypatch,
):
    cfg = _compose_profile("lumir", "multires_svf", "locor")
    hpo_cfg = cfg.eval.registration.hpo
    hpo_cfg.search.n_trials = 2
    hpo_cfg.selection.n_candidates = 1
    hpo_cfg.selection.posterior_repeats = 1
    hpo_cfg.selection.repeat_seeds = [11, 12]
    monkeypatch.setattr(
        study_module,
        "_validation_sample_ids",
        lambda cfg, output_dir: ["case_a", "case_b", "case_c"],
    )
    monkeypatch.setattr(
        study_module,
        "_run_or_load_evaluation",
        lambda **kwargs: {
            "lumir_public_dice_mean": sum(
                float(value) for value in kwargs["parameters"].values()
            )
        },
    )
    monkeypatch.setattr(
        study_module,
        "best_posterior_trial_numbers",
        lambda study, sampler, n_candidates, repeats: [
            study.best_trial.number
        ],
    )

    summary = study_module.run_registration_hpo(
        cfg=cfg,
        model=None,
        output_dir=tmp_path,
    )
    resumed_summary = study_module.run_registration_hpo(
        cfg=cfg,
        model=None,
        output_dir=tmp_path,
    )
    restored_study = optuna.load_study(
        study_name="multires_svf_locor",
        storage=f"sqlite:///{tmp_path / 'study.sqlite3'}",
    )

    assert summary["method"] == "multires_svf_locor"
    assert summary["n_trials"] == 2
    assert resumed_summary["n_trials"] == 2
    assert len(restored_study.trials) == 2
    assert summary["sample_ids"] == ["case_a", "case_b", "case_c"]
    assert len(summary["candidate_trials"]) == 1
    assert len(summary["selected_trial"]["repeat_values"]) == 2
    assert (tmp_path / "study.sqlite3").exists()
    assert (tmp_path / "study_summary.json").exists()
    assert (tmp_path / "selected_overrides.yaml").exists()


@pytest.mark.parametrize(
    "invalid_trial_error",
    [
        EmptyMetricOverlapError("no overlap"),
        InvalidMetricSupportError("constant metric support"),
        ValueError("invalid transformed geometry"),
    ],
)
def test_registration_hpo_continues_until_target_after_invalid_trial(
    tmp_path,
    monkeypatch,
    invalid_trial_error,
):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data=abdomen",
                "eval/metric@eval.registration.metric=nmi",
                "eval/registration/solver=svf_abdomen",
                "eval/registration/hpo/search_space=svf",
            ],
        )
    cfg.eval.registration.hpo.search.n_trials = 2
    optimize = optuna.study.Study.optimize
    gc_after_trial_values = []

    def observe_optimize(self, *args, **kwargs):
        gc_after_trial_values.append(kwargs["gc_after_trial"])
        return optimize(self, *args, **kwargs)

    monkeypatch.setattr(optuna.study.Study, "optimize", observe_optimize)
    monkeypatch.setattr(
        study_module,
        "_validation_sample_ids",
        lambda cfg, output_dir: ["case_a"],
    )

    def evaluate(**kwargs):
        if kwargs["output_dir"].name == "trial_0":
            raise invalid_trial_error
        return {
            str(cfg.eval.registration.hpo.objective.metric): sum(
                float(value) for value in kwargs["parameters"].values()
            )
        }

    monkeypatch.setattr(study_module, "_run_or_load_evaluation", evaluate)

    study_module.run_registration_hpo(
        cfg=cfg,
        model=None,
        output_dir=tmp_path,
    )
    restored_study = optuna.load_study(
        study_name=str(cfg.eval.registration.hpo.study_name),
        storage=f"sqlite:///{tmp_path / 'study.sqlite3'}",
    )

    assert [trial.state for trial in restored_study.trials].count(
        optuna.trial.TrialState.FAIL
    ) == 1
    assert [trial.state for trial in restored_study.trials].count(
        optuna.trial.TrialState.COMPLETE
    ) == 2
    assert all(gc_after_trial_values)


def test_hebo_import_preserves_numpy_boolean_array_assertions():
    """the HEBO compatibility aliases must not break SynthMorph header checks."""
    assert np.bool is np.bool_
    np.testing.assert_allclose(np.eye(4), np.eye(4), atol=1e-4)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(np.eye(4), np.zeros((4, 4)), atol=1e-4)
