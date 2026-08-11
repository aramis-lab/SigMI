from pathlib import Path
from types import SimpleNamespace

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


CONFIG_DIR = Path(__file__).parents[1] / "config"


def _compose_profile(profile):
    hpo_ablation = "deepmi" if profile == "deepmi" else "locor"
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/registration_hpo={hpo_ablation}",
                f"eval/registration/hpo/search_space={profile}",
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


COMMON_LOCOR = {
    "regularization_weight": ("float", 1.0e-1, 1.0e4, True),
    "affine_learning_rate": ("float", 1.0e-3, 1.0e-1, True),
    "base_dense_learning_rate": ("float", 1.0e-3, 1.0e-1, True),
}

EXPECTED_SEARCH_SPACES = {
    "locor": {
        **COMMON_LOCOR,
        "feature_learning_rate": ("float", 1.0e-3, 1.0e-1, True),
        "sliding_window_std": ("float", 0.35, 4.0, False),
        "n_features": ("int", 1, 5, False),
    },
    "deepmi": {
        **COMMON_LOCOR,
        "sliding_window_stride": (
            "categorical",
            (
                [16, 16, 16],
                [24, 24, 24],
                [32, 32, 32],
            ),
        ),
    },
    "mindssc": COMMON_LOCOR,
    "mi": {
        **COMMON_LOCOR,
        "mi_bins": ("int", 10, 24, False),
        "mi_quantile": ("float", 0.0, 0.05, False),
    },
    "srwcr": {
        "regularization_weight": ("float", 1.0e-1, 1.0e4, True),
        "sliding_window_stride": ("int", 3, 5, False),
        "affine_learning_rate": ("float", 1.0e-3, 1.0e-1, True),
        "base_dense_learning_rate": ("float", 1.0e-3, 1.0e-1, True),
    },
}


@pytest.mark.parametrize("profile", EXPECTED_SEARCH_SPACES)
def test_locor_baseline_profiles_match_revised_search_spaces(profile):
    cfg = _compose_profile(profile)
    actual = {
        name: _parameter_signature(parameter_cfg)
        for name, parameter_cfg in cfg.eval.registration.hpo.search_space.items()
    }

    assert actual == EXPECTED_SEARCH_SPACES[profile]


def test_locor_hpo_profile_is_runnable_and_preserves_dense_stage_ratios():
    cfg = _compose_profile("locor")
    hpo_cfg = cfg.eval.registration.hpo

    assert cfg.run.name == "test"
    assert hpo_cfg.method.supported is True
    assert cfg.eval.registration.metric.name == "locor"
    assert cfg.eval.registration.solver.name == "locor"
    assert cfg.eval.registration.dataset.n_samples == 3
    assert hpo_cfg.search.n_trials == 100
    assert hpo_cfg.selection.n_candidates == 5
    assert list(hpo_cfg.selection.repeat_seeds) == [
        1001,
        1002,
        1003,
        1004,
        1005,
    ]
    assert [
        stage.deformation_learning_rate_multiplier
        for stage in cfg.eval.registration.solver.dense_stages
    ] == [4.0, 4.0, 2.0, 2.0, 1.0]


def test_unimplemented_profiles_are_explicitly_disabled():
    for profile in EXPECTED_SEARCH_SPACES:
        if profile in ("locor", "deepmi"):
            continue
        cfg = _compose_profile(profile)
        assert cfg.eval.registration.hpo.method.supported is False
        assert cfg.eval.registration.hpo.method.reason


def test_locor_parameters_apply_to_explicit_registration_owned_paths():
    cfg = _compose_profile("locor")
    hpo_cfg = cfg.eval.registration.hpo
    parameters = {
        "regularization_weight": 12.0,
        "affine_learning_rate": 0.02,
        "base_dense_learning_rate": 0.03,
        "feature_learning_rate": 0.04,
        "sliding_window_std": 1.5,
        "n_features": 3,
    }

    configured = apply_hpo_parameters(cfg, hpo_cfg, parameters)
    distributions = build_search_distributions(hpo_cfg.search_space)

    assert configured.eval.registration.solver.regularization_base_weight == 12.0
    assert (
        configured.eval.registration.solver.affine.transformation_learning_rate
        == 0.02
    )
    assert configured.eval.registration.solver.base_dense_learning_rate == 0.03
    assert configured.eval.registration.metric.feature_extractor.learning_rate == 0.04
    assert (
        configured.eval.registration.metric.local_least_squares.window_std
        == 1.5
    )
    assert configured.eval.registration.metric.feature_extractor.n_features == 3
    assert set(distributions) == set(parameters)


def test_deepmi_hpo_profile_is_jittered_sliding_window_only():
    cfg = _compose_profile("deepmi")
    hpo_cfg = cfg.eval.registration.hpo
    parameters = {
        "regularization_weight": 12.0,
        "affine_learning_rate": 0.02,
        "base_dense_learning_rate": 0.03,
        "sliding_window_stride": [16, 16, 16],
    }

    configured = apply_hpo_parameters(cfg, hpo_cfg, parameters)
    distributions = build_search_distributions(hpo_cfg.search_space)

    assert hpo_cfg.method.supported is True
    assert cfg.eval.registration.metric.name == "deepmi"
    assert cfg.eval.registration.solver.name == "locor"
    assert configured.eval.registration.metric.loss_mode == "sliding_window"
    assert (
        configured.eval.registration.metric.sliding_window.sampling_mode
        == "jitter"
    )
    assert (
        configured.eval.registration.metric.sliding_window.include_edge_patches
        is True
    )
    assert configured.eval.registration.metric.embedding_score == "cosine"
    assert list(configured.eval.registration.metric.sliding_window.stride) == [
        16,
        16,
        16,
    ]
    stride_distribution = distributions["sliding_window_stride"]
    assert isinstance(stride_distribution, IntDistribution)
    assert stride_distribution.low == 0
    assert stride_distribution.high == 2
    decoded = study_module._decode_trial_parameters(
        {
            "regularization_weight": 12.0,
            "affine_learning_rate": 0.02,
            "base_dense_learning_rate": 0.03,
            "sliding_window_stride": 1,
        },
        hpo_cfg.search_space,
    )
    assert decoded["sliding_window_stride"] == [24, 24, 24]


def test_hpo_preserves_resolved_values_outside_search_space():
    cfg = _compose_profile("deepmi")
    hpo_cfg = cfg.eval.registration.hpo
    cfg.eval.registration.metric.embedding_score = "p_joint"
    cfg.eval.registration.metric.loss_mode = "random_patches"
    cfg.eval.registration.metric.sliding_window.sampling_mode = "cyclic_offset"
    cfg.eval.registration.metric.sliding_window.include_edge_patches = False
    parameters = {
        "regularization_weight": 12.0,
        "affine_learning_rate": 0.02,
        "base_dense_learning_rate": 0.03,
        "sliding_window_stride": [16, 16, 16],
    }

    configured = apply_hpo_parameters(cfg, hpo_cfg, parameters)

    assert "fixed_parameters" not in hpo_cfg
    assert configured.eval.registration.metric.embedding_score == "p_joint"
    assert configured.eval.registration.metric.loss_mode == "random_patches"
    assert (
        configured.eval.registration.metric.sliding_window.sampling_mode
        == "cyclic_offset"
    )
    assert (
        configured.eval.registration.metric.sliding_window.include_edge_patches
        is False
    )


def test_learn2reg_anatomix_hpo_uses_exact_constrained_grid():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data="
                "learn2reg-abdomen-mrct-2021-anatomix",
                "+ablations/registration_hpo="
                "learn2reg_abdomen_mrct_convex_adam_anatomix",
            ],
        )

    hpo_cfg = cfg.eval.registration.hpo
    grid = study_module._grid_search_space(hpo_cfg.search_space)

    assert cfg.eval.registration.metric.name == "anatomix"
    assert cfg.eval.registration.solver.name == "convex_adam"
    assert cfg.eval.registration.dataset.split == "val"
    assert hpo_cfg.sampler.name == "grid"
    assert hpo_cfg.search.n_trials == 500
    assert hpo_cfg.objective.metric == "learn2reg_abdomen_mrct_dice_mean"
    assert hpo_cfg.objective.direction == "maximize"
    assert (
        hpo_cfg.objective.constraint.metric
        == "learn2reg_abdomen_mrct_folds_percent_mean"
    )
    assert hpo_cfg.objective.constraint.maximum == 0.5
    assert {name: len(values) for name, values in grid.items()} == {
        "adam_grid_spacing": 2,
        "lambda_weight": 10,
        "grid_spacing": 5,
        "displacement_half_width": 5,
    }


def test_hpo_objective_rejects_registration_with_too_many_folds():
    objective_cfg = SimpleNamespace(
        metric="dice",
        direction="maximize",
        constraint=SimpleNamespace(
            metric="folds_percent",
            maximum=0.5,
            infeasible_value=0.0,
        ),
    )

    feasible = study_module._objective_value(
        {"dice": 0.8, "folds_percent": 0.5},
        objective_cfg,
    )
    infeasible = study_module._objective_value(
        {"dice": 0.9, "folds_percent": 0.5001},
        objective_cfg,
    )

    assert feasible == 0.8
    assert infeasible == 0.0


def test_constrained_grid_hpo_selects_best_feasible_trial(
    tmp_path,
    monkeypatch,
):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data="
                "learn2reg-abdomen-mrct-2021-anatomix",
                "+ablations/registration_hpo="
                "learn2reg_abdomen_mrct_convex_adam_anatomix",
            ],
        )
    hpo_cfg = cfg.eval.registration.hpo
    hpo_cfg.search_space.adam_grid_spacing.low = 1
    hpo_cfg.search_space.adam_grid_spacing.high = 1
    hpo_cfg.search_space.lambda_weight.choices = [0.25, 0.5]
    hpo_cfg.search_space.grid_spacing.low = 2
    hpo_cfg.search_space.grid_spacing.high = 2
    hpo_cfg.search_space.displacement_half_width.low = 1
    hpo_cfg.search_space.displacement_half_width.high = 1
    hpo_cfg.search.n_trials = 2
    hpo_cfg.selection.n_candidates = 1
    monkeypatch.setattr(
        study_module,
        "_validation_sample_ids",
        lambda cfg, output_dir: ["0002_mr_to_ct"],
    )

    def fake_evaluation(**kwargs):
        feasible = kwargs["parameters"]["lambda_weight"] == 0.5
        return {
            "learn2reg_abdomen_mrct_dice_mean": 0.8 if feasible else 0.9,
            "learn2reg_abdomen_mrct_folds_percent_mean": (
                0.1 if feasible else 1.0
            ),
        }

    monkeypatch.setattr(
        study_module,
        "_run_or_load_evaluation",
        fake_evaluation,
    )

    summary = study_module.run_registration_hpo(
        cfg=cfg,
        model=None,
        output_dir=tmp_path,
    )

    assert summary["n_trials"] == 2
    assert summary["selected_trial"]["parameters"]["lambda_weight"] == 0.5
    assert summary["selected_trial"]["mean_objective"] == 0.8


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


@pytest.mark.parametrize("profile", ["locor", "deepmi"])
def test_hebo_sampler_runs_first_model_based_suggestion(profile, monkeypatch):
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
    cfg = _compose_profile(profile)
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
    cfg = _compose_profile("locor")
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
            "tre_mean_mm": sum(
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
        study_name="locor",
        storage=f"sqlite:///{tmp_path / 'study.sqlite3'}",
    )

    assert summary["n_trials"] == 2
    assert resumed_summary["n_trials"] == 2
    assert len(restored_study.trials) == 2
    assert summary["sample_ids"] == ["case_a", "case_b", "case_c"]
    assert len(summary["candidate_trials"]) == 1
    assert len(summary["selected_trial"]["repeat_values"]) == 2
    assert (tmp_path / "study.sqlite3").exists()
    assert (tmp_path / "study_summary.json").exists()
    assert (tmp_path / "selected_overrides.yaml").exists()
