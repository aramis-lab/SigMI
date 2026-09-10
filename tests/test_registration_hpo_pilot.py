import csv
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from eval.registration.hpo import study as study_module


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_best_observed_skips_all_candidate_evaluations_and_resumes(tmp_path, monkeypatch, direction):
    cfg = OmegaConf.create({"eval": {"registration": {"solver": {"weight": None}, "hpo": {
        "study_name": "pilot", "sampler": {"name": "grid", "seed": 42},
        "search": {"n_trials": 3, "seed": 1001},
        "selection": {"method": "best_observed"},
        "objective": {"metric": "score", "direction": direction, "constraint": None},
        "search_space": {"weight": {"path": "eval.registration.solver.weight",
            "distribution": "int", "low": 1, "high": 3, "log": False}},
    }}}})
    evaluations = []
    def evaluate(**kwargs):
        evaluations.append(kwargs["parameters"]["weight"])
        return {"score": float(kwargs["parameters"]["weight"])}
    def forbidden(*args, **kwargs):
        pytest.fail("best-observed selection must not refit a posterior")
    monkeypatch.setattr(study_module, "_validation_sample_ids", lambda cfg, output_dir: ["sample"])
    monkeypatch.setattr(study_module, "_run_or_load_evaluation", evaluate)
    monkeypatch.setattr(study_module, "best_posterior_trial_numbers", forbidden)
    summary = study_module.run_registration_hpo(cfg, None, tmp_path)
    assert sorted(evaluations) == [1, 2, 3]
    assert summary["selected_trial"]["mean_objective"] == (3.0 if direction == "maximize" else 1.0)
    assert summary["selected_trial"]["repeat_values"] == []
    assert not (tmp_path / "candidate_validation").exists()
    assert study_module.run_registration_hpo(cfg, None, tmp_path) == summary
    assert len(evaluations) == 3
    with (tmp_path / "convergence.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[-1]["best_so_far"]) == summary["selected_trial"]["mean_objective"]
    assert (tmp_path / "convergence.png").stat().st_size > 0


@pytest.mark.parametrize("dataset,metric,direction,masks", [
    ("lumir", "lumir_public_dice_mean", "maximize", False),
    ("abdomen", "learn2reg_abdomen_mrct_dice_mean", "maximize", False),
    ("resect", "curious2018_tre_mean_mm_mean", "minimize", True),
    ("remind2reg-2025", "remind2reg_2025_tre_mean_mm_mean", "minimize", True),
    ("trusted", "trusted_dice", "maximize", True),
])
@pytest.mark.parametrize("solver", ["ca_lumir", "svf_lumir", "syn_lumir"])
def test_dataset_objective_and_solver_mask_interpolation(dataset, metric, direction, masks, solver):
    root = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(root)):
        data = compose(config_name=f"data/{dataset}").data
    solver_cfg = OmegaConf.load(root / f"eval/registration/solver/{solver}.yaml")
    hpo = OmegaConf.load(root / "eval/registration/hpo/hebo.yaml")
    del hpo.defaults
    cfg = OmegaConf.create({"eval": {"registration": {
        "data": data, "solver": solver_cfg, "hpo": hpo, "metric": {"name": "mindssc"},
    }}})
    reg = cfg.eval.registration
    assert reg.hpo.objective.metric == metric
    assert reg.hpo.objective.direction == direction
    assert reg.solver.use_masks is masks
    reg.data.registration_integration.use_masks = not masks
    assert reg.solver.use_masks is not masks
    reg.solver.use_masks = masks
    assert reg.solver.use_masks is masks
    assert reg.data.registration_integration.use_masks is not masks
