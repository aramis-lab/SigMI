from pathlib import Path

from hydra import compose, initialize_config_dir
import optuna
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
import pytest

from eval.registration.hpo import study as study_module
from eval.registration.hpo.hebo_sampler import HEBOSampler
from eval.registration.hpo.candidate_selection import (
    best_posterior_trial_numbers,
)
from eval.registration.hpo.study import (
    apply_hpo_parameters,
    build_search_distributions,
)
from eval.registration.exceptions import EmptyRegistrationOverlapError


CONFIG_DIR = Path(__file__).parents[1] / "config"


DATASETS = ("lumir", "learn2reg_abdomen_mrct")
PROFILES = (
    ("convex_adam", "deepmi"),
    ("convex_adam", "anatomix"),
    ("convex_adam", "mindssc"),
    ("locor", "locor"),
    ("locor", "deepmi"),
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
    "lambda_weight": ("float", 1.0e-2, 1.0, True),
    "grid_spacing": ("int", 2, 6, False),
    "displacement_half_width": ("int", 1, 5, False),
    "deformation_learning_rate": ("float", 1.0e-1, 2.0, True),
}

LOCOR_SOLVER_SPACE = {
    "regularization_weight": ("float", 1.0e-1, 1.0e4, True),
    "affine_learning_rate": ("float", 1.0e-3, 1.0e-1, True),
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
        else LOCOR_SOLVER_SPACE
    )
    if solver == "convex_adam" and metric == "deepmi":
        expected["grid_spacing"] = ("int", 3, 5, False)
        expected["displacement_half_width"] = ("int", 1, 4, False)
    if metric == "deepmi":
        expected["minimum_mask_fraction"] = (
            "categorical",
            (0.0, 0.1, 0.25),
        )
    if metric == "locor":
        expected.update(LOCOR_METRIC_SPACE)
        if solver == "convex_adam":
            expected["static_feature_learning_rate"] = (
                "float",
                1.0e-3,
                1.0e-1,
                True,
            )
    if dataset == "learn2reg_abdomen_mrct":
        expected["use_masks"] = ("categorical", (False, True))
    return expected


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
        "dataset_metadata_fold_0.json"
    )
    assert hpo_cfg.sampler.name == "hebo"
    assert hpo_cfg.search.n_trials == 100
    assert hpo_cfg.selection.n_candidates == 3
    assert hpo_cfg.selection.posterior_repeats == 50
    assert list(hpo_cfg.selection.repeat_seeds) == [1001, 1002, 1003]
    assert hpo_cfg.objective.direction == "maximize"
    assert hpo_cfg.objective.constraint is None
    if dataset == "lumir":
        assert cfg.eval.registration.data.name == "lumir"
        assert hpo_cfg.objective.metric == "lumir_public_dice_mean"
        assert cfg.eval.registration.solver.use_masks is False
        if metric == "deepmi":
            assert cfg.eval.registration.metric.zero_outside_mask is False
        if metric == "anatomix":
            assert cfg.eval.registration.metric.fixed_clip is None
    else:
        assert cfg.eval.registration.data.name == (
            "learn2reg-abdomen-mrct-2021"
        )
        assert hpo_cfg.objective.metric == (
            "learn2reg_abdomen_mrct_dice_mean"
        )
        if metric == "anatomix":
            assert list(cfg.eval.registration.metric.fixed_clip) == [
                -450.0,
                450.0,
            ]


def _low_parameters(hpo_cfg):
    parameters = {}
    for name, parameter_cfg in hpo_cfg.search_space.items():
        if parameter_cfg.distribution == "categorical":
            parameters[name] = parameter_cfg.choices[0]
        else:
            parameters[name] = parameter_cfg.low
    return parameters


@pytest.mark.parametrize("solver", ("convex_adam", "locor"))
def test_deepmi_keeps_stride_24_and_only_searches_patch_validity(solver):
    cfg = _compose_profile("lumir", solver, "deepmi")
    metric_cfg = cfg.eval.registration.metric

    assert metric_cfg.loss_mode == "sliding_window"
    assert metric_cfg.sliding_window.sampling_mode == "jitter"
    assert metric_cfg.sliding_window.include_edge_patches is True
    assert metric_cfg.embedding_score == "cosine"
    assert list(metric_cfg.patch_size) == [32, 32, 32]
    assert list(metric_cfg.sliding_window.stride) == [24, 24, 24]
    assert {
        str(parameter.path)
        for parameter in cfg.eval.registration.hpo.search_space.values()
        if str(parameter.path).startswith("eval.registration.metric")
    } == {"eval.registration.metric.minimum_mask_fraction"}


@pytest.mark.parametrize("solver", ("convex_adam", "locor"))
def test_abdomen_deepmi_mask_states_are_coupled(solver):
    cfg = _compose_profile(
        "learn2reg_abdomen_mrct",
        solver,
        "deepmi",
    )
    hpo_cfg = cfg.eval.registration.hpo
    for use_masks in (False, True):
        parameters = _low_parameters(hpo_cfg)
        parameters["use_masks"] = use_masks
        configured = apply_hpo_parameters(cfg, hpo_cfg, parameters)

        assert configured.eval.registration.solver.use_masks is use_masks
        assert (
            configured.eval.registration.metric.zero_outside_mask
            is use_masks
        )


def test_locor_solver_preserves_full_five_stage_schedule():
    cfg = _compose_profile("lumir", "locor", "locor")

    assert [
        stage.n_iterations
        for stage in cfg.eval.registration.solver.dense_stages
    ] == [80, 80, 40, 40, 40]
    assert [
        stage.deformation_learning_rate_multiplier
        for stage in cfg.eval.registration.solver.dense_stages
    ] == [4.0, 4.0, 2.0, 2.0, 1.0]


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


@pytest.mark.parametrize(
    "dataset,solver,metric",
    [
        ("learn2reg_abdomen_mrct", "convex_adam", "anatomix"),
        ("lumir", "locor", "deepmi"),
    ],
)
def test_hebo_sampler_runs_first_model_based_suggestion(
    dataset,
    solver,
    metric,
    monkeypatch,
):
    from hebo.acq_optimizers.evolution_optimizer import EvolutionOpt
    from hebo.optimizers import hebo as hebo_module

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
    cfg = _compose_profile(dataset, solver, metric)
    hpo_cfg = cfg.eval.registration.hpo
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
    cfg = _compose_profile("lumir", "locor", "locor")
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
        study_name="locor_locor",
        storage=f"sqlite:///{tmp_path / 'study.sqlite3'}",
    )

    assert summary["method"] == "locor_locor"
    assert summary["n_trials"] == 2
    assert resumed_summary["n_trials"] == 2
    assert len(restored_study.trials) == 2
    assert summary["sample_ids"] == ["case_a", "case_b", "case_c"]
    assert len(summary["candidate_trials"]) == 1
    assert len(summary["selected_trial"]["repeat_values"]) == 2
    assert (tmp_path / "study.sqlite3").exists()
    assert (tmp_path / "study_summary.json").exists()
    assert (tmp_path / "selected_overrides.yaml").exists()


def test_registration_hpo_continues_until_target_after_empty_mask_trial(
    tmp_path,
    monkeypatch,
):
    cfg = _compose_profile("lumir", "locor", "locor")
    cfg.eval.registration.hpo.search.n_trials = 2
    cfg.eval.registration.hpo.selection.n_candidates = 1
    cfg.eval.registration.hpo.selection.posterior_repeats = 1
    cfg.eval.registration.hpo.selection.repeat_seeds = [11]
    monkeypatch.setattr(
        study_module,
        "_validation_sample_ids",
        lambda cfg, output_dir: ["case_a"],
    )

    def evaluate(**kwargs):
        if kwargs["output_dir"].name == "trial_0":
            raise EmptyRegistrationOverlapError("no overlap")
        return {
            "lumir_public_dice_mean": sum(
                float(value) for value in kwargs["parameters"].values()
            )
        }

    monkeypatch.setattr(study_module, "_run_or_load_evaluation", evaluate)
    monkeypatch.setattr(
        study_module,
        "best_posterior_trial_numbers",
        lambda study, sampler, n_candidates, repeats: [
            study.best_trial.number
        ],
    )

    study_module.run_registration_hpo(
        cfg=cfg,
        model=None,
        output_dir=tmp_path,
    )
    restored_study = optuna.load_study(
        study_name="locor_locor",
        storage=f"sqlite:///{tmp_path / 'study.sqlite3'}",
    )

    assert [trial.state for trial in restored_study.trials].count(
        optuna.trial.TrialState.FAIL
    ) == 1
    assert [trial.state for trial in restored_study.trials].count(
        optuna.trial.TrialState.COMPLETE
    ) == 2
