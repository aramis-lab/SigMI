from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from eval.metrics.factory import build_metric
from eval.registration.solvers.factory import SOLVERS, build_solver
from eval.registration.solvers.ants_syn import ANTsSyNSolver


CONFIG_DIR = Path(__file__).parents[1] / "config"
PRESETS = sorted((CONFIG_DIR / "eval/registration/table1").glob("*.yaml"))


@pytest.mark.parametrize("preset", PRESETS, ids=lambda path: path.stem)
def test_generated_hpo_presets_keep_modular_solver_contract(preset):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="pipeline", overrides=[
            "run.name=standalone_contract",
            f"eval/registration=table1/{preset.stem}",
        ])
    registration = cfg.eval.registration
    assert not SOLVERS[registration.solver.name].standalone
    assert registration.metric is not None
    before = OmegaConf.to_container(registration, resolve=False)
    solver = build_solver(registration, device="cpu", model=None)
    assert not solver.standalone
    assert OmegaConf.to_container(registration, resolve=False) == before


def test_standalone_preset_composes_without_metric():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="pipeline", overrides=[
            "run.name=standalone_contract", "eval/registration=ants_syn",
        ])
    assert cfg.eval.registration.metric is None
    assert build_solver(cfg.eval.registration, "cpu", None).standalone


def test_standalone_rejects_accidental_metric_before_construction():
    cfg = OmegaConf.create({"solver": {"name": "ants_syn"}, "metric": {"name": "ssd"}})
    with pytest.raises(AssertionError, match="requires eval.registration.metric=null"):
        build_solver(cfg, "cpu", None)
    with pytest.raises(AssertionError, match="requires metric=null"):
        ANTsSyNSolver(cfg, "cpu")
    cfg.metric = None
    solver = ANTsSyNSolver(cfg, "cpu")
    with pytest.raises(AssertionError, match="does not accept"):
        solver.register(object(), sample=None, sample_dir=None)


def test_removed_locor_metric_is_rejected():
    with pytest.raises(ValueError, match="Unsupported evaluation metric: locor"):
        build_metric(OmegaConf.create({"name": "locor"}), None)
