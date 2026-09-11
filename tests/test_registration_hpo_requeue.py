import signal
import subprocess

from hebo.acq_optimizers.evolution_optimizer import EvolutionOpt
from hebo.optimizers import hebo as hebo_module
import numpy as np
import optuna
import pytest
import torch

from eval.registration.hpo import slurm
from eval.registration.hpo import study as study_module
from eval.registration.hpo.hebo_sampler import HEBOSampler, seed_hpo_randomness
from tests.test_registration_hpo_filtering import _config
from utils import offline_logging
from utils.offline_logging import write_json


@pytest.mark.parametrize("array", [False, True])
def test_signal_requeues_exact_task_and_restores_handlers(monkeypatch, array):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)
    if array:
        monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "100")
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    calls = []
    monkeypatch.setattr(slurm.subprocess, "run", lambda command, check: calls.append((command, check)))
    original = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGTERM)}
    with pytest.raises(SystemExit) as exc:
        with slurm.SlurmRequeue():
            signal.raise_signal(signal.SIGUSR1)
    assert exc.value.code == 0
    assert calls == [(["scontrol", "requeue", "100_3" if array else "123"], True)]
    assert {s: signal.getsignal(s) for s in original} == original


def test_local_run_keeps_handlers(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    original = signal.getsignal(signal.SIGUSR1)
    with slurm.SlurmRequeue():
        assert signal.getsignal(signal.SIGUSR1) == original


def test_requeue_failure_propagates(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    def fail(command, check):
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(slurm.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        with slurm.SlurmRequeue():
            signal.raise_signal(signal.SIGUSR1)


@pytest.mark.parametrize("sampler", ["hebo", "grid"])
@pytest.mark.parametrize("cached", [False, True])
def test_interrupted_trial_resumes_same_parameters_and_artifacts(tmp_path, monkeypatch, sampler, cached):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    requeues = []
    monkeypatch.setattr(slurm.subprocess, "run", lambda command, check: requeues.append(command))
    cfg = _config(sampler, False)
    cfg.eval.registration.hpo.selection.method = "best_observed"
    monkeypatch.setattr(study_module, "_validation_sample_ids", lambda cfg, output_dir: ["case"])
    calls = []
    interruptions = []
    def evaluate(**kwargs):
        calls.append(kwargs["output_dir"].parent.name)
        if calls[-1] == "trial_1" and len(interruptions) < (1 if cached else 2):
            interruptions.append(True)
            if cached:
                write_json(kwargs["output_dir"] / "results.json", {"score": 2.0})
            signal.raise_signal(signal.SIGUSR1)
        return {"score": 2.0}
    monkeypatch.setattr(study_module, "run_registration_eval", evaluate)
    # use the real evaluation cache and SQLite, replacing only expensive registration.
    cfg.device = "cpu"
    cfg.eval.registration.data = {}
    monkeypatch.setattr(study_module, "seed_everything", lambda cfg: None)
    for _ in range(1 if cached else 2):
        with pytest.raises(SystemExit):
            with slurm.SlurmRequeue():
                study_module.run_registration_hpo(cfg, None, tmp_path)
    assert len(requeues) == (1 if cached else 2)
    storage = f"sqlite:///{tmp_path / 'study.sqlite3'}"
    before = optuna.load_study(study_name="filter_test", storage=storage)
    assert [t.state for t in before.trials] == [optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.RUNNING]
    params = before.trials[1].params
    study_module.run_registration_hpo(cfg, None, tmp_path)
    after = optuna.load_study(study_name="filter_test", storage=storage)
    assert len(after.trials) == 2
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in after.trials)
    assert after.trials[1].params == params
    assert calls == (["trial_0", "trial_1"] if cached else ["trial_0", "trial_1", "trial_1", "trial_1"])
    assert (tmp_path / "selected_overrides.yaml").exists()


@pytest.mark.parametrize("existing", [False, True])
def test_interrupted_json_write_does_not_publish_partial_result(tmp_path, monkeypatch, existing):
    path = tmp_path / "results.json"
    if existing:
        write_json(path, {"score": 1})
    def interrupted_dump(data, stream, indent):
        stream.write('{"score":')
        raise SystemExit(0)
    monkeypatch.setattr(offline_logging.json, "dump", interrupted_dump)
    with pytest.raises(SystemExit):
        write_json(path, {"score": 2})
    assert path.exists() is existing
    if existing:
        assert offline_logging.json.loads(path.read_text()) == {"score": 1}


@pytest.mark.parametrize("interrupt_at,cached", [(1, False), (3, False), (3, True)])
def test_full_hebo_search_matches_uninterrupted(tmp_path, monkeypatch, interrupt_at, cached):
    cfg = _config("hebo", False)
    cfg.eval.registration.hpo.search.n_trials = 6
    cfg.eval.registration.hpo.selection.method = "best_observed"
    cfg.eval.registration.hpo.search_space.weight = {
        "path": "eval.registration.solver.weight", "distribution": "float",
        "low": 0.01, "high": 1.0, "log": False,
    }
    cfg.device = "cpu"
    cfg.eval.registration.data = {}
    monkeypatch.setattr(study_module, "_validation_sample_ids", lambda cfg, output_dir: ["case"])
    monkeypatch.setattr(study_module, "seed_everything", lambda cfg: seed_hpo_randomness(int(cfg.seed)))

    class FastEvolutionOpt(EvolutionOpt):
        def __init__(self, design_space, acq, es=None, **conf):
            super().__init__(design_space, acq, es=es, pop=12, iters=2, verbose=False)
    monkeypatch.setattr(hebo_module, "EvolutionOpt", FastEvolutionOpt)
    interrupted = []
    def evaluate(**kwargs):
        output = kwargs["output_dir"]
        x = float(kwargs["registration_cfg"].solver.weight)
        result = {"score": -(x - 0.3)**2 + 0.01 * np.random.random() + 0.01 * torch.rand(()).item()}
        if output.parents[2].name == "resumed" and output.parent.name == f"trial_{interrupt_at}" and not interrupted:
            interrupted.append(True)
            if cached:
                write_json(output / "results.json", result)
            raise SystemExit(0)
        write_json(output / "results.json", result)
        return result
    monkeypatch.setattr(study_module, "run_registration_eval", evaluate)
    seed_hpo_randomness(77)
    expected = study_module.run_registration_hpo(cfg, None, tmp_path / "full")
    seed_hpo_randomness(991)
    with pytest.raises(SystemExit):
        study_module.run_registration_hpo(cfg, None, tmp_path / "resumed")
    seed_hpo_randomness(188)
    actual = study_module.run_registration_hpo(cfg, None, tmp_path / "resumed")
    def trials(directory):
        study = optuna.load_study(study_name="filter_test", storage=f"sqlite:///{directory / 'study.sqlite3'}")
        return [(t.number, t.params, t.value, t.state, t.system_attrs) for t in study.trials]
    assert trials(tmp_path / "full") == trials(tmp_path / "resumed")
    assert actual == expected


def test_failed_trial_penalty_is_identical_after_later_observations():
    space = {"x": optuna.distributions.FloatDistribution(0.0, 1.0)}
    sampler = HEBOSampler(space, seed=42)
    study = optuna.create_study(sampler=sampler, direction="minimize")
    def objective(trial):
        trial.suggest_float("x", 0.0, 1.0)
        if trial.number == 1:
            raise ValueError("invalid geometry")
        return 1.0 if trial.number == 0 else 100.0
    study.optimize(objective, n_trials=3, catch=(ValueError,))
    restored = HEBOSampler(space, seed=42)
    restored.synchronize(study)
    assert sampler._hebo.y.tolist() == restored._hebo.y.tolist()


def test_partial_parameter_sampling_reuses_whole_proposal(tmp_path):
    space = {name: optuna.distributions.FloatDistribution(0.0, 1.0) for name in ("x", "y")}
    storage = f"sqlite:///{tmp_path / 'study.sqlite3'}"
    study = optuna.create_study(study_name="partial", storage=storage, sampler=HEBOSampler(space, seed=42))
    def interrupt(trial):
        trial.suggest_float("x", 0.0, 1.0)
        raise SystemExit(0)
    with pytest.raises(SystemExit):
        study.optimize(interrupt, n_trials=1)
    proposal = study.trials[0].system_attrs["hebo_suggestion"]["parameters"]
    restarted = optuna.load_study(study_name="partial", storage=storage, sampler=HEBOSampler(space, seed=42))
    restarted._storage.set_trial_state_values(restarted.trials[0]._trial_id, optuna.trial.TrialState.WAITING)
    def complete(trial):
        trial.suggest_float("x", 0.0, 1.0)
        trial.suggest_float("y", 0.0, 1.0)
        return 1.0
    restarted.optimize(complete, n_trials=1)
    assert restarted.trials[0].params == proposal
