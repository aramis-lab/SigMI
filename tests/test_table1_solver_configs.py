import json
import sqlite3

import pytest
import yaml

from utils.scripts.generate_table1_solver_configs import (
    _has_boolean_start_override,
    _metric_arm_overrides,
    _start_overrides,
    _verify_resumed_study,
)


PATH = "eval.registration.solver.memory_efficient_backward"


@pytest.mark.parametrize("literal", ["true", "True", "TRUE"])
def test_saved_hydra_true_matches_boolean(literal):
    assert _has_boolean_start_override([f"{PATH}={literal}"], PATH, True)


@pytest.mark.parametrize(
    "overrides",
    [[], [f"{PATH}=false"], [f"{PATH}=1"], [f"{PATH}=\"true\""],
     ["eval.registration.solver.other=true"], [f"{PATH}=true", f"{PATH}=true"]],
)
def test_boolean_provenance_rejects_missing_or_different_override(overrides):
    assert not _has_boolean_start_override(overrides, PATH, True)


def test_saved_hydra_false_matches_boolean():
    assert _has_boolean_start_override([f"{PATH}=false"], PATH, False)


@pytest.mark.parametrize("metric", ["infonce9_mask07", "infonce17_mask07"])
def test_original_metric_sweep_selects_recorded_arm(metric):
    overrides = [
        "eval/registration/solver=syn_trusted",
        "eval/metric@eval.registration.metric=infonce9_mask07,infonce17_mask07",
        "eval.split=val",
    ]
    assert _metric_arm_overrides(overrides, metric) == [
        overrides[0], f"eval/metric@eval.registration.metric={metric}", overrides[2]
    ]


@pytest.mark.parametrize(
    "overrides,metric",
    [
        (["eval/metric@eval.registration.metric=infonce9_mask07,infonce17_mask07"], "infonce33_mask07"),
        (["eval/registration/solver=syn_lumir,syn_trusted"], "infonce9_mask07"),
        (["eval.split=val"], "infonce9_mask07"),
    ],
)
def test_resumed_selectors_reject_unrecorded_or_ambiguous_sweep(overrides, metric):
    with pytest.raises(AssertionError):
        _metric_arm_overrides(overrides, metric)


def test_resumed_provenance_rejects_changed_frozen_registration(tmp_path):
    arm = tmp_path / "arm"
    (arm / ".hydra").mkdir(parents=True)
    (arm / ".hydra/overrides.yaml").write_text("[]")
    (arm / ".hydra/config.yaml").write_text(yaml.safe_dump({
        "eval": {"registration": {"metric": {"name": "infonce"}, "solver": {"optimizer_lr": 0.5}}}
    }))
    (tmp_path / "multirun.yaml").write_text(yaml.safe_dump({
        "hydra": {"overrides": {"task": ["eval/metric@eval.registration.metric=rf9,rf17"]}}
    }))
    snapshot = tmp_path / "code_snapshot/config"
    (snapshot / "eval/metric").mkdir(parents=True)
    (snapshot / "pipeline.yaml").write_text(yaml.safe_dump({
        "defaults": [{"eval/metric@eval.registration.metric": "rf9"}, "_self_"],
        "eval": {"registration": {"solver": {"optimizer_lr": 0.1}}},
    }))
    (snapshot / "eval/metric/rf9.yaml").write_text("name: infonce\n")
    (snapshot / "eval/metric/rf17.yaml").write_text("name: other\n")
    with pytest.raises(AssertionError, match="differs from recorded frozen composition"):
        _start_overrides(arm, {"rf9": {"name": "infonce"}})


@pytest.mark.parametrize("sqlite_value", [0.8, 0.9])
def test_resumed_winner_cross_checks_sqlite_without_writing(tmp_path, sqlite_value):
    hpo = tmp_path / "registration_hpo"
    trial = hpo / "search/trial_0"
    trial.mkdir(parents=True)
    parameters = {"learning_rate": 0.1}
    (hpo / "study_summary.json").write_text(json.dumps({
        "method": "study", "objective": {"direction": "maximize"},
        "n_trials": 1, "sample_ids": ["kidney"],
        "selected_trial": {"trial_number": 0, "parameters": parameters, "mean_objective": 0.8},
    }))
    (hpo / "selected_overrides.yaml").write_text(yaml.safe_dump({
        "overrides": {"eval.registration.solver.optimizer_lr": 0.1}
    }))
    (trial / "parameters.json").write_text(json.dumps(parameters))
    config = {"eval": {"registration": {
        "solver": {"optimizer_lr": None},
        "dataset": {"n_samples": None, "sample_ids": None},
        "visualization": {"max_samples": 5},
    }}}
    (trial / "config.yaml").write_text(yaml.safe_dump({"eval": {"registration": {
        "solver": {"optimizer_lr": 0.1},
        "dataset": {"n_samples": None, "sample_ids": ["kidney"]},
        "visualization": {"max_samples": 0},
    }}}))
    database_path = hpo / "study.sqlite3"
    database = sqlite3.connect(database_path)
    database.executescript("""
        CREATE TABLE studies (study_name TEXT);
        INSERT INTO studies VALUES ('study');
        CREATE TABLE study_directions (direction TEXT);
        INSERT INTO study_directions VALUES ('MAXIMIZE');
        CREATE TABLE trials (trial_id INTEGER, number INTEGER, state TEXT);
        INSERT INTO trials VALUES (1, 0, 'COMPLETE');
        CREATE TABLE trial_params (trial_id INTEGER, param_name TEXT, param_value REAL);
        INSERT INTO trial_params VALUES (1, 'learning_rate', 0.1);
        CREATE TABLE trial_values (trial_id INTEGER, value REAL);
    """)
    database.execute("INSERT INTO trial_values VALUES (1, ?)", (sqlite_value,))
    database.commit()
    database.close()
    before = database_path.read_bytes()
    if sqlite_value == 0.8:
        _verify_resumed_study(tmp_path, config)
    else:
        with pytest.raises(AssertionError):
            _verify_resumed_study(tmp_path, config)
    assert database_path.read_bytes() == before
