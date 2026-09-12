import json
import logging
from math import isfinite, prod
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
import optuna
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.trial import TrialState

from eval.registration.datasets import RegistrationDataset
from eval.registration.evaluator import run_registration_eval
from eval.registration.hpo.candidate_selection import (
    best_posterior_trial_numbers,
)
from eval.metrics.exceptions import (
    EmptyMetricOverlapError,
    InvalidMetricSupportError,
)
from eval.registration.hpo.hebo_sampler import HEBOSampler, seed_hpo_randomness
from eval.registration.hpo.convergence import write_convergence
from utils.determinism import seed_everything
from utils.offline_logging import write_json


logger = logging.getLogger(__name__)


def _categorical_choices(parameter_cfg):
    choices = OmegaConf.to_container(parameter_cfg.choices, resolve=True)
    assert len(choices) > 0, "categorical HPO parameters need choices"
    return choices


def _uses_indexed_categorical(parameter_cfg):
    return (
        parameter_cfg.distribution == "categorical"
        and isinstance(_categorical_choices(parameter_cfg)[0], list)
    )


def build_search_distributions(
    search_space_cfg: DictConfig,
) -> dict[str, BaseDistribution]:
    """translate the Hydra search-space contract into Optuna distributions."""
    distributions = {}
    for name, parameter_cfg in search_space_cfg.items():
        if parameter_cfg.distribution == "float":
            distributions[name] = FloatDistribution(
                low=float(parameter_cfg.low),
                high=float(parameter_cfg.high),
                log=bool(parameter_cfg.log),
            )
        elif parameter_cfg.distribution == "int":
            distributions[name] = IntDistribution(
                low=int(parameter_cfg.low),
                high=int(parameter_cfg.high),
                log=bool(parameter_cfg.log),
            )
        elif parameter_cfg.distribution == "categorical":
            choices = _categorical_choices(parameter_cfg)
            if _uses_indexed_categorical(parameter_cfg):
                distributions[name] = IntDistribution(
                    low=0,
                    high=len(choices) - 1,
                )
            else:
                distributions[name] = CategoricalDistribution(
                    choices=choices,
                )
        else:
            raise AssertionError(
                f"unknown HPO distribution={parameter_cfg.distribution}"
            )
    return distributions


def _copy_config(cfg):
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))


def _has_config_path(cfg, path):
    """check whether a target exists, including mandatory missing and null values."""
    parent_path, _, key = path.rpartition(".")
    parent = OmegaConf.select(cfg, parent_path) if parent_path else cfg
    if parent is not None and OmegaConf.is_missing(parent, key):
        return True
    absent = object()
    return OmegaConf.select(
        cfg, path, default=absent, throw_on_missing=True,
    ) is not absent


def _filter_search_space(cfg):
    """keep only search dimensions whose targets exist in this run."""
    configured = _copy_config(cfg)
    search_space = configured.eval.registration.hpo.search_space
    for name in list(search_space):
        path = str(search_space[name].path)
        if not _has_config_path(configured, path):
            logger.warning(
                f"Skipping HPO parameter={name}: config path is absent: {path}"
            )
            del search_space[name]
    return configured


def _set_existing_path(cfg, path, value):
    assert _has_config_path(cfg, path), (
        f"HPO parameter path does not exist: {path}"
    )
    OmegaConf.update(cfg, path, value, merge=False)


def apply_hpo_parameters(cfg, hpo_cfg, parameters):
    """apply sampled values over the resolved Hydra configuration."""
    configured = _copy_config(cfg)
    assert set(parameters) == set(hpo_cfg.search_space), (
        f"sampled parameters do not match the configured search space: "
        f"sampled={sorted(parameters)}, configured={sorted(hpo_cfg.search_space)}"
    )
    for name, value in parameters.items():
        _set_existing_path(
            configured,
            str(hpo_cfg.search_space[name].path),
            value,
        )
    return configured


def _suggest_parameters(trial, search_space_cfg):
    parameters = {}
    for name, parameter_cfg in search_space_cfg.items():
        if parameter_cfg.distribution == "float":
            parameters[name] = trial.suggest_float(
                name,
                float(parameter_cfg.low),
                float(parameter_cfg.high),
                log=bool(parameter_cfg.log),
            )
        elif parameter_cfg.distribution == "int":
            parameters[name] = trial.suggest_int(
                name,
                int(parameter_cfg.low),
                int(parameter_cfg.high),
                log=bool(parameter_cfg.log),
            )
        elif parameter_cfg.distribution == "categorical":
            choices = _categorical_choices(parameter_cfg)
            if _uses_indexed_categorical(parameter_cfg):
                choice_index = trial.suggest_int(
                    name,
                    0,
                    len(choices) - 1,
                )
                parameters[name] = choices[choice_index]
            else:
                parameters[name] = trial.suggest_categorical(
                    name,
                    choices,
                )
        else:
            raise AssertionError(
                f"unknown HPO distribution={parameter_cfg.distribution}"
            )
    return parameters


def _decode_trial_parameters(parameters, search_space_cfg):
    decoded = dict(parameters)
    for name, parameter_cfg in search_space_cfg.items():
        if _uses_indexed_categorical(parameter_cfg):
            choices = _categorical_choices(parameter_cfg)
            decoded[name] = choices[int(parameters[name])]
    return decoded


def _read_json(path):
    with Path(path).open() as f:
        return json.load(f)


def _validation_sample_ids(cfg, output_dir):
    manifest_path = output_dir / "validation_manifest.json"
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        return [str(sample_id) for sample_id in manifest["sample_ids"]]
    dataset = RegistrationDataset(
        data_cfg=cfg.eval.registration.data,
        selection_cfg=cfg.eval.registration.dataset,
        seed=int(cfg.eval.registration.hpo.search.seed),
    )
    sample_ids = [str(row["sample_id"]) for row in dataset.rows]
    assert len(sample_ids) > 0, "HPO validation set must contain samples"
    write_json(
        manifest_path,
        {
            "sample_ids": sample_ids,
            "seed": int(cfg.eval.registration.hpo.search.seed),
        },
    )
    return sample_ids


def _evaluation_config(cfg, hpo_cfg, parameters, sample_ids, seed):
    configured = apply_hpo_parameters(cfg, hpo_cfg, parameters)
    configured.seed = int(seed)
    configured.eval.registration.dataset.n_samples = None
    configured.eval.registration.dataset.sample_ids = sample_ids
    configured.eval.registration.visualization.max_samples = 0
    return configured


def _run_or_load_evaluation(
    cfg,
    hpo_cfg,
    parameters,
    sample_ids,
    seed,
    model,
    output_dir,
):
    registration_dir = output_dir / "registration_eval"
    results_path = registration_dir / "results.json"
    configured = _evaluation_config(
        cfg=cfg,
        hpo_cfg=hpo_cfg,
        parameters=parameters,
        sample_ids=sample_ids,
        seed=seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(
        config=configured,
        f=output_dir / "config.yaml",
        resolve=True,
    )
    write_json(output_dir / "parameters.json", parameters)
    if results_path.exists():
        return _read_json(results_path)
    seed_everything(configured)
    return run_registration_eval(
        registration_cfg=configured.eval.registration,
        data_cfg=configured.eval.registration.data,
        seed=int(configured.seed),
        device=configured.device,
        model=model,
        output_dir=registration_dir,
    )


def _objective_value(results, objective_cfg):
    metric = str(objective_cfg.metric)
    assert metric in results, (
        f"HPO objective metric is missing from registration results: {metric}"
    )
    value = float(results[metric])
    assert isfinite(value), f"HPO objective must be finite: {metric}={value}"
    if objective_cfg.constraint is not None:
        constraint_metric = str(objective_cfg.constraint.metric)
        assert constraint_metric in results, (
            f"HPO constraint metric is missing from registration results: "
            f"{constraint_metric}"
        )
        constraint_value = float(results[constraint_metric])
        assert isfinite(constraint_value), (
            f"HPO constraint must be finite: "
            f"{constraint_metric}={constraint_value}"
        )
        if constraint_value > float(objective_cfg.constraint.maximum):
            value = float(objective_cfg.constraint.infeasible_value)
    return value


def _grid_search_space(search_space_cfg):
    """enumerate one exact discrete grid from the Hydra search space."""
    grid = {}
    for name, parameter_cfg in search_space_cfg.items():
        if parameter_cfg.distribution == "categorical":
            grid[name] = _categorical_choices(parameter_cfg)
        elif parameter_cfg.distribution == "int":
            assert not parameter_cfg.log, (
                "grid search does not support log integers"
            )
            grid[name] = list(
                range(int(parameter_cfg.low), int(parameter_cfg.high) + 1)
            )
        else:
            raise AssertionError(
                f"grid search needs discrete parameters: "
                f"name={name}, distribution={parameter_cfg.distribution}"
            )
    return grid


def _completed_trial_map(study):
    return {
        trial.number: trial
        for trial in study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE,),
        )
    }


def _select_candidate(
    cfg,
    hpo_cfg,
    study,
    sampler,
    sample_ids,
    model,
    output_dir,
):
    if hpo_cfg.selection.method == "best_observed":
        trial = study.best_trial
        selected = {
            "trial_number": trial.number,
            "parameters": _decode_trial_parameters(trial.params, hpo_cfg.search_space),
            "repeat_values": [],
            "mean_objective": float(trial.value),
        }
        return selected, [selected]
    assert hpo_cfg.selection.method == "posterior_repeats"
    assert len(hpo_cfg.selection.repeat_seeds) > 0
    if hpo_cfg.sampler.name == "hebo":
        candidate_numbers = best_posterior_trial_numbers(
            study=study,
            sampler=sampler,
            n_candidates=int(hpo_cfg.selection.n_candidates),
            repeats=int(hpo_cfg.selection.posterior_repeats),
        )
    else:
        assert hpo_cfg.sampler.name == "grid"
        reverse = str(hpo_cfg.objective.direction) == "maximize"
        completed_trials = list(_completed_trial_map(study).values())
        completed_trials.sort(
            key=lambda trial: float(trial.value),
            reverse=reverse,
        )
        candidate_numbers = [
            trial.number
            for trial in completed_trials[: int(hpo_cfg.selection.n_candidates)]
        ]
    trials_by_number = _completed_trial_map(study)
    candidate_rows = []
    for trial_number in candidate_numbers:
        trial = trials_by_number[trial_number]
        parameters = _decode_trial_parameters(
            trial.params,
            hpo_cfg.search_space,
        )
        repeat_values = []
        for repeat_index, seed in enumerate(hpo_cfg.selection.repeat_seeds):
            results = _run_or_load_evaluation(
                cfg=cfg,
                hpo_cfg=hpo_cfg,
                parameters=parameters,
                sample_ids=sample_ids,
                seed=int(seed),
                model=model,
                output_dir=(
                    output_dir
                    / "candidate_validation"
                    / f"trial_{trial_number}"
                    / f"repeat_{repeat_index}"
                ),
            )
            repeat_values.append(
                _objective_value(results, hpo_cfg.objective)
            )
        candidate_rows.append(
            {
                "trial_number": trial_number,
                "parameters": parameters,
                "repeat_values": repeat_values,
                "mean_objective": sum(repeat_values) / len(repeat_values),
            }
        )
    reverse = str(hpo_cfg.objective.direction) == "maximize"
    candidate_rows.sort(
        key=lambda row: row["mean_objective"],
        reverse=reverse,
    )
    return candidate_rows[0], candidate_rows


def _selected_overrides(hpo_cfg, selected):
    overrides = {}
    for name, value in selected["parameters"].items():
        overrides[str(hpo_cfg.search_space[name].path)] = value
    return overrides


def run_registration_hpo(cfg, model, output_dir):
    """run and resume LoCoR-style registration hyperparameter selection."""
    configured_space_size = len(cfg.eval.registration.hpo.search_space)
    cfg = _filter_search_space(cfg)
    hpo_cfg = cfg.eval.registration.hpo
    assert hpo_cfg.sampler.name in ("hebo", "grid")
    assert hpo_cfg.objective.direction in ("minimize", "maximize")
    assert hpo_cfg.selection.method in ("best_observed", "posterior_repeats")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if len(hpo_cfg.search_space) == 0:
        logger.warning(
            f"No applicable HPO parameters; evaluating the unchanged configuration once."
        )
        hpo_cfg.sampler.name = "grid"
        hpo_cfg.search.n_trials = 1
    OmegaConf.save(hpo_cfg.search_space, output_dir / "effective_search_space.yaml")
    sample_ids = _validation_sample_ids(cfg, output_dir)
    distributions = build_search_distributions(hpo_cfg.search_space)
    if hpo_cfg.sampler.name == "hebo":
        sampler = HEBOSampler(
            search_space=distributions,
            seed=int(hpo_cfg.sampler.seed),
        )
    else:
        grid = _grid_search_space(hpo_cfg.search_space)
        sampler = optuna.samplers.GridSampler(
            search_space=grid,
            seed=int(hpo_cfg.sampler.seed),
        )
        configured_grid_size = prod(len(values) for values in grid.values())
        if len(hpo_cfg.search_space) != configured_space_size:
            hpo_cfg.search.n_trials = configured_grid_size
        assert int(hpo_cfg.search.n_trials) == configured_grid_size, (
            f"grid HPO must evaluate the complete Cartesian grid: "
            f"configured={hpo_cfg.search.n_trials}, "
            f"grid_size={configured_grid_size}"
        )
    study = optuna.create_study(
        study_name=str(hpo_cfg.study_name),
        storage=f"sqlite:///{output_dir / 'study.sqlite3'}",
        direction=str(hpo_cfg.objective.direction),
        sampler=sampler,
        load_if_exists=True,
    )
    # each study has one sequential worker. recover the same trial id, parameters,
    # grid attributes and artifact directory after Slurm terminates that worker.
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        logger.info(f"Resuming interrupted registration HPO trial={trial.number}")
        restored = study._storage.set_trial_state_values(trial._trial_id, TrialState.WAITING)
        assert restored, f"could not restore interrupted HPO trial={trial.number}"
    if hpo_cfg.sampler.name == "hebo":
        assert all(
            not trial.params or "hebo_suggestion" in trial.system_attrs
            for trial in study.get_trials(deepcopy=False)
        ), "this study predates reproducible HEBO resume; use a new output directory"
        sampler.synchronize(study)
    completed_trials = _completed_trial_map(study)
    target_trials = int(hpo_cfg.search.n_trials)
    assert len(completed_trials) <= target_trials, (
        f"study has more completed trials than configured: "
        f"completed={len(completed_trials)}, target={target_trials}"
    )

    def objective(trial):
        parameters = _suggest_parameters(trial, hpo_cfg.search_space)
        results = _run_or_load_evaluation(
            cfg=cfg,
            hpo_cfg=hpo_cfg,
            parameters=parameters,
            sample_ids=sample_ids,
            seed=int(hpo_cfg.search.seed),
            model=model,
            output_dir=output_dir / "search" / f"trial_{trial.number}",
        )
        value = _objective_value(results, hpo_cfg.objective)
        logger.info(
            f"Completed registration HPO trial={trial.number} "
            f"{hpo_cfg.objective.metric}={value:.6f}"
        )
        return value

    while len(_completed_trial_map(study)) < target_trials:
        remaining_trials = target_trials - len(_completed_trial_map(study))
        study.optimize(
            objective,
            n_trials=remaining_trials,
            catch=(
                EmptyMetricOverlapError,
                InvalidMetricSupportError,
                ValueError,
            ),
            gc_after_trial=True,
            callbacks=[lambda current_study, trial: write_convergence(
                current_study, output_dir, str(hpo_cfg.objective.metric),
            )],
        )

    write_convergence(study, output_dir, str(hpo_cfg.objective.metric))
    # posterior fitting must also be independent of cached evaluation RNG use.
    seed_hpo_randomness(int(hpo_cfg.sampler.seed))
    selected, candidates = _select_candidate(
        cfg=cfg,
        hpo_cfg=hpo_cfg,
        study=study,
        sampler=sampler,
        sample_ids=sample_ids,
        model=model,
        output_dir=output_dir,
    )
    summary = {
        "method": str(hpo_cfg.study_name),
        "objective": OmegaConf.to_container(hpo_cfg.objective, resolve=True),
        "n_trials": target_trials,
        "sample_ids": sample_ids,
        "candidate_trials": candidates,
        "selected_trial": selected,
    }
    write_json(output_dir / "study_summary.json", summary)
    OmegaConf.save(
        config=OmegaConf.create(
            {
                "selected_trial": selected["trial_number"],
                "overrides": _selected_overrides(hpo_cfg, selected),
            }
        ),
        f=output_dir / "selected_overrides.yaml",
    )
    logger.info(
        f"Selected registration HPO trial={selected['trial_number']} "
        f"mean_{hpo_cfg.objective.metric}={selected['mean_objective']:.6f}"
    )
    return summary
