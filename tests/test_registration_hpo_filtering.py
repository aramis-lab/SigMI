import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import MissingMandatoryValue
import optuna
import pytest

from eval.registration.hpo import study as study_module


def _config(sampler, all_absent):
    return OmegaConf.create({
        "seed": 42,
        "eval": {"registration": {
            "solver": {} if all_absent else {"weight": "???"},
            "dataset": {"use_masks": False, "n_samples": None, "sample_ids": None},
            "visualization": {"max_samples": 5},
            "hpo": {
                "study_name": "filter_test",
                "sampler": {"name": sampler, "seed": 42},
                "search": {"n_trials": 2 if sampler == "hebo" else 4, "seed": 42},
                "selection": {"method": "posterior_repeats", "n_candidates": 1, "posterior_repeats": 1, "repeat_seeds": [11]},
                "objective": {"metric": "score", "direction": "maximize", "constraint": None},
                "search_space": {
                    "weight": {"path": "eval.registration.solver.weight",
                               "distribution": "int", "low": 1, "high": 2, "log": False},
                    "absent": {"path": "eval.registration.metric.not_supplied",
                               "distribution": "categorical", "choices": [False, True]},
                },
            },
        }},
    })


@pytest.mark.parametrize("sampler", ["hebo", "grid"])
@pytest.mark.parametrize("all_absent", [False, True])
def test_hpo_filters_before_sampling_and_finishes(tmp_path, monkeypatch, sampler, all_absent):
    cfg = _config(sampler, all_absent)
    warnings = []
    monkeypatch.setattr(study_module.logger, "warning", warnings.append)

    def evaluate(**kwargs):
        parameters = kwargs["parameters"]
        configured = study_module._evaluation_config(
            kwargs["cfg"], kwargs["hpo_cfg"], parameters,
            kwargs["sample_ids"], kwargs["seed"],
        )
        assert "metric" not in configured.eval.registration
        assert set(parameters) == (set() if all_absent else {"weight"})
        if not all_absent:
            assert configured.eval.registration.solver.weight == parameters["weight"]
        return {"score": float(configured.eval.registration.solver.weight) if not all_absent else 1.0}

    monkeypatch.setattr(study_module, "_validation_sample_ids", lambda cfg, output_dir: ["sample"])
    monkeypatch.setattr(study_module, "_run_or_load_evaluation", evaluate)
    monkeypatch.setattr(study_module, "best_posterior_trial_numbers",
                        lambda study, sampler, n_candidates, repeats: [study.best_trial.number])
    summary = study_module.run_registration_hpo(cfg, None, tmp_path)
    resumed = study_module.run_registration_hpo(cfg, None, tmp_path)
    expected_trials = 1 if all_absent else 2
    assert summary == resumed
    assert summary["n_trials"] == expected_trials
    study = optuna.load_study(study_name="filter_test", storage=f"sqlite:///{tmp_path / 'study.sqlite3'}")
    assert len(study.trials) == expected_trials
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    assert all("absent" not in t.params for t in study.trials)
    effective = OmegaConf.load(tmp_path / "effective_search_space.yaml")
    assert set(effective) == (set() if all_absent else {"weight"})
    overrides = OmegaConf.load(tmp_path / "selected_overrides.yaml").overrides
    assert set(overrides) == (set() if all_absent else {"eval.registration.solver.weight"})
    assert json.loads((tmp_path / "study_summary.json").read_text())["n_trials"] == expected_trials
    assert any("config path is absent" in warning for warning in warnings)
    assert set(cfg.eval.registration.hpo.search_space) == {"weight", "absent"}


@pytest.mark.parametrize("value", [None, False, 0])
def test_supplied_null_false_and_zero_remain_searchable(value):
    cfg = _config("grid", False)
    cfg.eval.registration.solver.weight = value
    filtered = study_module._filter_search_space(cfg)
    assert set(filtered.eval.registration.hpo.search_space) == {"weight"}
    applied = study_module.apply_hpo_parameters(filtered, filtered.eval.registration.hpo, {"weight": 2})
    assert applied.eval.registration.solver.weight == 2


def test_missing_mandatory_value_is_searchable_and_requires_override():
    cfg = _config("grid", False)
    cfg.eval.registration.solver.weight = "???"
    filtered = study_module._filter_search_space(cfg)
    assert set(filtered.eval.registration.hpo.search_space) == {"weight"}
    with pytest.raises(MissingMandatoryValue):
        _ = filtered.eval.registration.solver.weight
    applied = study_module.apply_hpo_parameters(filtered, filtered.eval.registration.hpo, {"weight": 2})
    assert applied.eval.registration.solver.weight == 2


@pytest.mark.parametrize("dataset,expected", [
    ("lumir", False), ("abdomen", False),
    ("resect", True), ("remind2reg-2025", True), ("trusted", True),
])
def test_dataset_owns_mask_policy(dataset, expected):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name=f"data/{dataset}")
    registration = OmegaConf.load(config_dir / "eval/registration/default_registration.yaml")
    del registration.defaults
    registration.data = cfg.data
    registration.solver = OmegaConf.load(config_dir / "eval/registration/solver/ca_lumir.yaml")
    root = OmegaConf.create({"eval": {"registration": registration}})
    assert root.eval.registration.solver.use_masks is expected
    root.eval.registration.data.registration_integration.use_masks = not expected
    assert root.eval.registration.solver.use_masks is not expected
