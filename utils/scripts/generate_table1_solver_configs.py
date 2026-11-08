"""generate Table 1 registration presets from completed HPO runs."""

import argparse
import copy
import json
import math
import sqlite3
from fnmatch import fnmatchcase
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import OmegaConf


DATASETS = ("lumir", "abdomen", "resect", "trusted")
SOLVERS = ("ca", "svf", "syn")
BASE_METRICS = ("local_ncc", "mattes_mi", "nmi", "srwcr", "mindssc", "anatomix")
SIGMI_METRICS = ("sigmi9_mask07", "sigmi17_mask07", "sigmi33_mask07")
INFONCE_METRICS = ("infonce9_mask07", "infonce17_mask07", "infonce33_mask07")
METRICS = BASE_METRICS + SIGMI_METRICS + INFONCE_METRICS
# rebuttal ablation: sigmi without patch masking, selected only via --metrics.
SIGMI_NOMASK_METRICS = ("sigmi9_nomask", "sigmi17_nomask", "sigmi33_nomask")
ALL_METRICS = METRICS + SIGMI_NOMASK_METRICS
SOLVER_FAMILIES = {
    "convex_adam": "ca",
    "multires_svf": "svf",
    "fireants_syn": "syn",
}
NO_HPO = {("resect", "ca"), ("trusted", "ca")}
SOLVER_PREFIX = "eval.registration.solver."


def _metric_signatures(config_dir):
    """compose current metric presets for exact saved-parameter identification."""
    signatures = {}
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        for path in sorted((config_dir / "eval/metric").glob("*.yaml")):
            config = compose(
                config_name="pipeline",
                overrides=[
                    "run.name=table1_config_audit",
                    f"eval/metric@eval.registration.metric={path.stem}",
                ],
            )
            signatures[path.stem] = OmegaConf.to_container(
                config.eval.registration.metric, resolve=False
            )
    return signatures


def _same_metric_config(saved, current):
    """allow the explicit 100k selector to narrow an archived last-checkpoint glob."""
    if saved == current:
        return True
    saved_settings = {key: value for key, value in saved.items() if key != "checkpoint_glob"}
    current_settings = {key: value for key, value in current.items() if key != "checkpoint_glob"}
    if saved_settings != current_settings:
        return False
    return saved["checkpoint_glob"] == current["checkpoint_glob"] or (
        current["checkpoint_glob"] == "last-100000.ckpt"
        and fnmatchcase(current["checkpoint_glob"], saved["checkpoint_glob"])
    )


def _metric_arm_overrides(overrides, metric):
    """select a recorded metric arm without guessing from directory names."""
    selected = []
    sweeps = 0
    for override in OverridesParser.create().parse_overrides(overrides):
        if override.is_sweep_override():
            assert override.get_key_element() == "eval/metric@eval.registration.metric"
            assert metric in list(override.sweep_iterator())
            selected.append(f"{override.get_key_element()}={metric}")
            sweeps += 1
        else:
            selected.append(override.input_line)
    assert sweeps == 1, "resumed provenance requires exactly one recorded metric sweep"
    return selected


def _verify_resumed_study(run_dir, config):
    """cross-check a resumed winner against read-only SQLite and its trial config."""
    hpo_dir = run_dir / "registration_hpo"
    summary = json.loads((hpo_dir / "study_summary.json").read_text())
    winner = summary["selected_trial"]
    database = sqlite3.connect(
        f"file:{(hpo_dir / 'study.sqlite3').resolve()}?mode=ro", uri=True
    )
    with database:
        assert database.execute("SELECT study_name FROM studies").fetchall() == [
            (summary["method"],)
        ]
        assert database.execute("SELECT direction FROM study_directions").fetchall() == [
            (summary["objective"]["direction"].upper(),)
        ]
        completed = database.execute(
            "SELECT trial_id, number FROM trials WHERE state='COMPLETE' ORDER BY number"
        ).fetchall()
        assert len(completed) == summary["n_trials"]
        selected_ids = [
            trial_id for trial_id, number in completed
            if number == winner["trial_number"]
        ]
        assert len(selected_ids) == 1
        trial_id = selected_ids[0]
        parameters = dict(database.execute(
            "SELECT param_name, param_value FROM trial_params WHERE trial_id=?",
            (trial_id,),
        ).fetchall())
        assert parameters == winner["parameters"]
        assert database.execute(
            "SELECT value FROM trial_values WHERE trial_id=?", (trial_id,)
        ).fetchall() == [(winner["mean_objective"],)]
    database.close()
    trial_dir = hpo_dir / "search" / f"trial_{winner['trial_number']}"
    assert json.loads((trial_dir / "parameters.json").read_text()) == winner["parameters"]
    selected = yaml.safe_load((hpo_dir / "selected_overrides.yaml").read_text())
    configured = OmegaConf.create(config)
    for path, value in selected["overrides"].items():
        OmegaConf.update(configured, path, value)
    configured.eval.registration.dataset.n_samples = None
    configured.eval.registration.dataset.sample_ids = summary["sample_ids"]
    configured.eval.registration.visualization.max_samples = 0
    OmegaConf.register_new_resolver("oc.eval", eval, replace=True)
    expected = OmegaConf.to_container(configured.eval.registration, resolve=True)
    actual = yaml.safe_load((trial_dir / "config.yaml").read_text())["eval"]["registration"]
    assert actual == expected, f"resumed selected trial config differs: {trial_dir}"


def _start_overrides(run_dir, signatures):
    """verify preserved multirun provenance when a resume emptied arm selectors."""
    source = run_dir / ".hydra/overrides.yaml"
    overrides = yaml.safe_load(source.read_text())
    if overrides:
        return overrides, source
    config = yaml.safe_load((run_dir / ".hydra/config.yaml").read_text())
    metric_matches = [
        name for name, signature in signatures.items()
        if _same_metric_config(config["eval"]["registration"]["metric"], signature)
    ]
    assert len(metric_matches) == 1, f"ambiguous resumed metric: {run_dir}"
    source = run_dir.parent / "multirun.yaml"
    original = yaml.safe_load(source.read_text())["hydra"]["overrides"]["task"]
    overrides = _metric_arm_overrides(original, metric_matches[0])
    with initialize_config_dir(
        version_base="1.3", config_dir=str(run_dir.parent / "code_snapshot/config")
    ):
        frozen = compose(config_name="pipeline", overrides=overrides)
        assert OmegaConf.to_container(
            frozen.eval.registration, resolve=False
        ) == config["eval"]["registration"], (
            f"resumed registration differs from recorded frozen composition: {run_dir}"
        )
    _verify_resumed_study(run_dir, config)
    return overrides, source


def _identity(run_dir, signatures, selectors):
    """identify one arm from saved Hydra values, then check its group selectors."""
    config = yaml.safe_load((run_dir / ".hydra/config.yaml").read_text())
    registration = config["eval"]["registration"]
    dataset = registration["data"]["name"]
    family = SOLVER_FAMILIES[registration["solver"]["name"]]
    base_name = f"{family}_{dataset}"
    metric_matches = [
        name for name, signature in signatures.items()
        if _same_metric_config(registration["metric"], signature)
    ]
    assert len(metric_matches) == 1, (
        f"saved metric parameters do not identify one preset: {run_dir}: "
        f"matches={metric_matches}"
    )
    metric = metric_matches[0]
    for expected in (
        f"data@eval.registration.data={dataset}",
        f"eval/registration/solver={base_name}",
        f"eval/metric@eval.registration.metric={metric}",
    ):
        assert expected in selectors, f"Hydra selector mismatch: {run_dir}: {expected}"
    assert config["eval"]["split"] == "val", f"not a validation HPO: {run_dir}"
    assert registration["dataset"]["split"] == "val", (
        f"not a validation registration split: {run_dir}"
    )
    return (dataset, family, metric), config


def _common_config(config):
    """remove only intended run and HPO-arm differences for equality checks."""
    common = copy.deepcopy(config)
    del common["run"]["name"]
    del common["run"]["id"]
    registration = common["eval"]["registration"]
    del registration["metric"]
    if "memory_efficient_backward" in registration["solver"]:
        del registration["solver"]["memory_efficient_backward"]
    if registration["solver"]["name"] == "convex_adam":
        # discard removed, disabled stages from archived HPO configs.
        for setting in ("affine_fit", "rigid_fit"):
            if setting in registration["solver"]:
                assert registration["solver"][setting]["enabled"] is False
                del registration["solver"][setting]
    del registration["hpo"]["study_name"]
    del registration["hpo"]["search_space"]
    # These unused SigMI defaults changed between HPO batches; the selected
    # registration metric above remains checked against its current preset.
    unrelated_metrics = (
        common["eval"]["cbr"]["metric"],
        common["eval"]["controlled_deformation"]["metric"],
        common["eval"]["km"]["metric"],
        common["train"]["extensive_validation"]["controlled_deformation"]["metric"],
        common["train"]["extensive_validation"]["registration"]["metric"],
    )
    for metric in unrelated_metrics:
        assert metric["stride"] in (1, 4)
        del metric["stride"]
        if "memory_efficient_stride" in metric:
            assert metric["memory_efficient_stride"] == 2
            del metric["memory_efficient_stride"]
    # Training objective and checkpoint-monitor metadata do not affect frozen registration.
    del common["discriminator"]
    del common["train"]
    return common


def _has_boolean_start_override(overrides, path, value):
    """match a saved Hydra boolean by its parsed key and value."""
    assert isinstance(value, bool)
    matches = [
        override
        for override in OverridesParser.create().parse_overrides(overrides)
        if override.key_or_group == path
    ]
    return len(matches) == 1 and matches[0].value() is value


def _selected_run(run_dir, key, config, repo, start_overrides, selector_source):
    """verify the saved winner, its objective result, and current solver base."""
    hpo_dir = run_dir / "registration_hpo"
    summary = json.loads((hpo_dir / "study_summary.json").read_text())
    selected = yaml.safe_load((hpo_dir / "selected_overrides.yaml").read_text())
    space = yaml.safe_load((hpo_dir / "effective_search_space.yaml").read_text())
    winner = summary["selected_trial"]
    assert summary["n_trials"] == config["eval"]["registration"]["hpo"]["search"]["n_trials"]
    assert selected["selected_trial"] == winner["trial_number"]
    expected_overrides = {
        space[name]["path"]: value
        for name, value in winner["parameters"].items()
    }
    assert selected["overrides"] == expected_overrides, (
        f"selected overrides disagree with the HPO search space: {run_dir}"
    )
    assert expected_overrides, f"no selected solver parameters: {run_dir}"
    assert all(path.startswith(SOLVER_PREFIX) for path in expected_overrides), (
        f"non-solver HPO override cannot fit a solver preset: {run_dir}: "
        f"{sorted(expected_overrides)}"
    )
    objective = summary["objective"]["metric"]
    assert objective == config["eval"]["registration"]["data"][
        "registration_integration"
    ]["hpo_objective"]["metric"], f"objective mismatch: {run_dir}"
    result_path = (
        hpo_dir / "search" / f"trial_{winner['trial_number']}"
        / "registration_eval/results.json"
    )
    result = json.loads(result_path.read_text())
    value = float(result[objective])
    assert math.isfinite(value), f"nonfinite selected objective: {result_path}"
    assert result["num_samples"] == len(summary["sample_ids"]), (
        f"selected result has the wrong number of samples: {result_path}"
    )
    repeats = winner["repeat_values"]
    reference_value = (
        sum(repeats) / len(repeats) if repeats else value
    )
    assert math.isclose(
        reference_value, float(winner["mean_objective"]),
        rel_tol=1e-10, abs_tol=1e-10,
    ), f"selected objective disagrees with result: {run_dir}"

    dataset, family, _ = key
    base_name = f"{family}_{dataset}"
    base_path = repo / "config/eval/registration/solver" / f"{base_name}.yaml"
    base = yaml.safe_load(base_path.read_text())
    saved_solver = copy.deepcopy(config["eval"]["registration"]["solver"])
    inherited_solver = copy.deepcopy(base)
    execution_overrides = {}
    if family == "ca":
        for setting in ("affine_fit", "rigid_fit"):
            if setting in saved_solver:
                assert saved_solver[setting]["enabled"] is False
                del saved_solver[setting]
    if family == "syn":
        setting = "memory_efficient_backward"
        if setting not in saved_solver:
            saved_solver[setting] = base[setting]
        elif saved_solver[setting] != base[setting]:
            value = saved_solver[setting]
            assert isinstance(value, bool)
            selector = f"eval.registration.solver.{setting}={value}"
            assert _has_boolean_start_override(
                start_overrides, f"{SOLVER_PREFIX}{setting}", value
            ), (
                f"saved solver difference lacks an explicit HPO start override: "
                f"{run_dir}: {selector}"
            )
            path = f"{SOLVER_PREFIX}{setting}"
            assert path not in expected_overrides
            execution_overrides[path] = value
            inherited_solver[setting] = value
    assert saved_solver == inherited_solver, (
        f"saved solver differs from current inherited base beyond explicit "
        f"memory_efficient_backward: {run_dir}: {base_path}"
    )
    for path in expected_overrides:
        current = base
        for part in path.removeprefix(SOLVER_PREFIX).split("."):
            assert isinstance(current, dict) and part in current, (
                f"selected path absent from inherited solver: {run_dir}: {path}"
            )
            current = current[part]
    return {
        "run_dir": run_dir,
        "selector_source": selector_source,
        "config": config,
        "base_name": base_name,
        "base_solver": base,
        "metric_name": key[2],
        "overrides": execution_overrides | expected_overrides,
        "execution_overrides": execution_overrides,
        "trial": winner["trial_number"],
        "objective": objective,
        "value": float(winner["mean_objective"]),
    }


def _preset_text(record, repo):
    """select the metric and solver together, then apply selected solver values."""
    body = {
        "defaults": [
            "/eval/registration/default_registration@_here_",
            {"override /eval/metric@metric": record["metric_name"]},
            {"override /eval/registration/solver@solver": record["base_name"]},
            {"override /data@data": record["base_name"].split("_", 1)[1]},
            "_self_",
        ],
        "solver": {},
    }
    for path, value in record["overrides"].items():
        parts = path.removeprefix(SOLVER_PREFIX).split(".")
        current = body["solver"]
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = value
    source = record["run_dir"].relative_to(repo)
    header = (
        "# @package eval.registration\n"
        "# generated by utils/scripts/generate_table1_solver_configs.py\n"
        f"# source: {source}/registration_hpo/study_summary.json\n"
        f"# selected trial: {record['trial']}; "
        f"{record['objective']}: {record['value']}\n"
    )
    if record["selector_source"].name == "multirun.yaml":
        source = record["selector_source"].relative_to(repo)
        header += f"# start selectors: {source}; verified frozen composition and SQLite winner\n"
    header += "".join(
        f"# explicit HPO start override: {path}={value}\n"
        for path, value in record["execution_overrides"].items()
    )
    return header + yaml.safe_dump(body, sort_keys=False)


def _baseline_text(dataset, family, metric):
    """select metric and untuned base solver for an arm with no HPO dimensions."""
    base_name = f"{family}_{dataset}"
    body = {
        "defaults": [
            "/eval/registration/default_registration@_here_",
            {"override /eval/metric@metric": metric},
            {"override /eval/registration/solver@solver": base_name},
            "_self_",
        ],
    }
    header = (
        "# @package eval.registration\n"
        "# generated by utils/scripts/generate_table1_solver_configs.py\n"
        f"# source: config/eval/registration/solver/{base_name}.yaml\n"
        "# no HPO dimensions; uses the base solver unchanged\n"
    )
    return header + yaml.safe_dump(body, sort_keys=False)


def _metric_checkpoint_status(config_dir, metric):
    """report whether a learned metric preset has a usable frozen checkpoint."""
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        config = compose(
            config_name="pipeline",
            overrides=[
                "run.name=table1_config_audit",
                f"eval/metric@eval.registration.metric={metric}",
            ],
        )
    metric_cfg = config.eval.registration.metric
    checkpoint_dir = Path(str(metric_cfg.checkpoint_dir))
    checkpoints = sorted(checkpoint_dir.glob(str(metric_cfg.checkpoint_glob)))
    if metric in INFONCE_METRICS and checkpoints:
        checkpoints = [max(
            checkpoints,
            key=lambda path: int(path.stem.removeprefix("last-")),
        )]
    assert len(checkpoints) <= 1, f"ambiguous checkpoint for {metric}: {checkpoints}"
    missing = []
    if not checkpoints:
        missing.append(f"checkpoint {checkpoint_dir / str(metric_cfg.checkpoint_glob)} absent")
    if not Path(str(metric_cfg.snapshot_dir)).is_dir():
        missing.append(f"snapshot {metric_cfg.snapshot_dir} absent")
    if not Path(str(metric_cfg.config_path)).is_file():
        missing.append(f"source config {metric_cfg.config_path} absent")
    return ", ".join(missing)


def _verify_generated(repo, records, signatures, baseline_keys):
    """compose every generated registration preset and compare selected values."""
    with initialize_config_dir(
        version_base="1.3", config_dir=str(repo / "config")
    ):
        for (dataset, family, metric), record in sorted(records.items()):
            stem = f"{dataset}_{family}_{metric}"
            config = compose(
                config_name="pipeline",
                overrides=[
                    "run.name=table1_config_audit",
                    f"data@eval.registration.data={dataset}",
                    f"eval/registration=table1/{stem}",
                ],
            )
            actual = OmegaConf.to_container(
                config.eval.registration.solver, resolve=False
            )
            expected = copy.deepcopy(record["base_solver"])
            for path, value in record["overrides"].items():
                current = expected
                parts = path.removeprefix(SOLVER_PREFIX).split(".")
                for part in parts[:-1]:
                    current = current[part]
                current[parts[-1]] = value
            assert actual == expected, f"generated solver differs: {stem}"
            assert _same_metric_config(
                record["config"]["eval"]["registration"]["metric"],
                OmegaConf.to_container(config.eval.registration.metric, resolve=False),
            ), (
                f"generated config changed metric preset: {stem}"
            )
        for dataset, family in sorted(NO_HPO):
            for metric in ALL_METRICS:
                if (dataset, family, metric) not in baseline_keys:
                    continue
                stem = f"{dataset}_{family}_{metric}"
                config = compose(
                    config_name="pipeline",
                    overrides=[
                        "run.name=table1_config_audit",
                        f"data@eval.registration.data={dataset}",
                        f"eval/registration=table1/{stem}",
                    ],
                )
                actual_solver = OmegaConf.to_container(
                    config.eval.registration.solver, resolve=False
                )
                base = yaml.safe_load((
                    repo / "config/eval/registration/solver" / f"{family}_{dataset}.yaml"
                ).read_text())
                assert actual_solver == base, f"baseline solver changed: {stem}"
                assert OmegaConf.to_container(
                    config.eval.registration.metric, resolve=False
                ) == signatures[metric], f"baseline metric changed: {stem}"
    print(f"VERIFIED {len(records) + len(baseline_keys)} generated Hydra compositions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true",
        help="create presets; otherwise only audit and report the matrix",
    )
    parser.add_argument("--solver", choices=SOLVERS, help="generate only this solver family")
    parser.add_argument("--metrics", nargs="+", choices=ALL_METRICS, default=METRICS)
    args = parser.parse_args()
    families = (args.solver,) if args.solver is not None else SOLVERS
    repo = Path(__file__).resolve().parents[2]
    config_dir = repo / "config"
    output_dir = config_dir / "eval/registration/table1"
    signatures = _metric_signatures(config_dir)
    checkpoint_status = {
        metric: _metric_checkpoint_status(config_dir, metric)
        for metric in SIGMI_METRICS + INFONCE_METRICS + SIGMI_NOMASK_METRICS
    }
    expected_keys = {
        (dataset, family, metric)
        for dataset in DATASETS
        for family in families
        for metric in args.metrics
        if (dataset, family) not in NO_HPO
    }
    complete = {}
    unfinished = {}
    common_by_family = {}
    search = repo / "outputs_multirun"
    for hydra_path in sorted(search.glob("*/*/.hydra/hydra.yaml")):
        run_dir = hydra_path.parents[1]
        hydra = yaml.safe_load(hydra_path.read_text())["hydra"]
        if hydra["job"]["name"] != "optimize_registration":
            continue
        selectors = hydra["overrides"]["task"]
        assert selectors == yaml.safe_load(
            (run_dir / ".hydra/overrides.yaml").read_text()
        ), f"saved start command differs from overrides: {run_dir}"
        original_selectors = selectors
        if not selectors:
            original_selectors = yaml.safe_load(
                (run_dir.parent / "multirun.yaml").read_text()
            )["hydra"]["overrides"]["task"]
        solver_selectors = [
            value for value in original_selectors
            if value.startswith("eval/registration/solver=")
        ]
        if not solver_selectors:
            print(
                f"IGNORED unrelated registration HPO without a Table 1 solver "
                f"selector: {run_dir.relative_to(repo)}"
            )
            continue
        assert len(solver_selectors) == 1, (
            f"ambiguous HPO solver selector: {run_dir}"
        )
        selectors, selector_source = _start_overrides(run_dir, signatures)
        metric_selectors = [
            value.removeprefix("eval/metric@eval.registration.metric=")
            for value in selectors
            if value.startswith("eval/metric@eval.registration.metric=")
        ]
        assert len(metric_selectors) == 1, f"incomplete HPO metric selector: {run_dir}"
        if metric_selectors[0] not in ALL_METRICS:
            print(f"IGNORED retired HPO metric {metric_selectors[0]}: {run_dir.relative_to(repo)}")
            continue
        config = yaml.safe_load((run_dir / ".hydra/config.yaml").read_text())
        registration = config["eval"]["registration"]
        assert config["eval"]["split"] == "val"
        assert registration["dataset"]["split"] == "val"
        if args.solver is not None and SOLVER_FAMILIES[registration["solver"]["name"]] != args.solver:
            continue
        if metric_selectors[0] not in args.metrics:
            continue
        assert registration["hpo"]["search_space"]
        artifact_dir = Path(registration["hpo"]["artifact_dir"])
        if artifact_dir.is_absolute():
            print(
                f"IGNORED HPO resume referencing existing study {artifact_dir}: "
                f"{run_dir.relative_to(repo)}"
            )
            continue
        assert artifact_dir == Path("registration_hpo"), (
            f"unexpected HPO artifact directory: {run_dir}: {artifact_dir}"
        )
        assert any(
            value.startswith("eval/registration/hpo/search_space=")
            for value in selectors
        ), f"start command lacks HPO search-space selection: {run_dir}"
        key, config = _identity(run_dir, signatures, selectors)
        if key not in expected_keys:
            print(f"IGNORED {key}: outside the Table 1 HPO matrix: {run_dir.relative_to(repo)}")
            continue
        hpo_dir = run_dir / "registration_hpo"
        required = (
            hpo_dir / "study_summary.json",
            hpo_dir / "selected_overrides.yaml",
            hpo_dir / "effective_search_space.yaml",
        )
        missing_artifacts = [path.name for path in required if not path.is_file()]
        if not missing_artifacts:
            summary = json.loads(required[0].read_text())
            selected_result = (
                hpo_dir / "search"
                / f"trial_{summary['selected_trial']['trial_number']}"
                / "registration_eval/results.json"
            )
            if not selected_result.is_file():
                missing_artifacts.append("selected trial results.json")
        if missing_artifacts:
            unfinished.setdefault(key, []).append(
                f"{run_dir.relative_to(repo)} ({', '.join(missing_artifacts)})"
            )
            continue
        record = _selected_run(
            run_dir, key, config, repo, selectors, selector_source
        )
        family_key = key[:2]
        common = _common_config(config)
        if family_key in common_by_family:
            previous_run, previous_common = common_by_family[family_key]
            assert common == previous_common, (
                f"unexpected saved Hydra difference in {family_key}: "
                f"{previous_run} versus {run_dir}"
            )
        else:
            common_by_family[family_key] = (run_dir, common)
        assert key not in complete, (
            f"multiple completed HPO runs for {key}: "
            f"{complete[key]['run_dir']} and {run_dir}"
        )
        complete[key] = record

    created = 0
    updated = 0
    missing = 0
    skipped = 0
    baseline_keys = set()
    for dataset in DATASETS:
        for family in families:
            for metric in args.metrics:
                stem = f"{dataset}_{family}_{metric}"
                key = (dataset, family, metric)
                base = config_dir / "eval/registration/solver" / f"{family}_{dataset}.yaml"
                if not base.is_file():
                    print(f"MISSING {stem}: base solver config absent")
                    missing += 1
                    continue
                if (dataset, family) in NO_HPO:
                    if metric in checkpoint_status and checkpoint_status[metric]:
                        print(f"MISSING {stem}: {checkpoint_status[metric]}")
                        missing += 1
                        continue
                    text = _baseline_text(dataset, family, metric)
                    baseline_keys.add(key)
                    skipped += 1
                elif key in complete:
                    text = _preset_text(complete[key], repo)
                else:
                    candidates = unfinished.get(key, [])
                    detail = (
                        ", ".join(candidates)
                        if candidates else "no Table 1 HPO run found"
                    )
                    print(f"MISSING {stem}: no completed HPO result; {detail}")
                    missing += 1
                    continue
                output = output_dir / f"{stem}.yaml"
                if args.write:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    if output.exists():
                        previous = output.read_text()
                        if previous == text:
                            print(f"UNCHANGED {stem}")
                        else:
                            assert previous.startswith(
                                "# @package eval.registration\n"
                                "# generated by utils/scripts/generate_table1_solver_configs.py\n"
                            ), f"refusing to replace a non-generated preset: {output}"
                            previous_body = yaml.safe_load(previous)
                            current_body = yaml.safe_load(text)
                            previous_defaults = [entry for entry in previous_body["defaults"] if not isinstance(entry, dict) or "override /data@data" not in entry]
                            current_defaults = [entry for entry in current_body["defaults"] if not isinstance(entry, dict) or "override /data@data" not in entry]
                            assert previous_defaults == current_defaults, (
                                f"existing preset selects a different metric or solver: {output}"
                            )
                            assert set(previous_body) == set(current_body), (
                                f"existing preset has unexpected fields: {output}"
                            )
                            output.write_text(text)
                            print(f"UPDATED {stem}")
                            updated += 1
                    else:
                        output.write_text(text)
                        print(f"CREATED {stem}")
                        created += 1
                else:
                    if (dataset, family) in NO_HPO:
                        print(f"READY {stem}: no HPO; base solver {base.relative_to(repo)}")
                    else:
                        print(f"READY {stem}: {complete[key]['run_dir'].relative_to(repo)}")
    if args.write:
        _verify_generated(repo, complete, signatures, baseline_keys)
        old_output_dir = config_dir / "eval/registration/solver/table1"
        if old_output_dir.is_dir():
            old_outputs = sorted(old_output_dir.glob("*.yaml"))
            for old_output in old_outputs:
                assert old_output.read_text().startswith(
                    "# @package eval.registration.solver\n"
                    "# generated by utils/scripts/generate_table1_solver_configs.py\n"
                ), f"unexpected legacy preset: {old_output}"
                assert (output_dir / old_output.name).is_file(), (
                    f"legacy preset has no replacement: {old_output}"
                )
            for old_output in old_outputs:
                old_output.unlink()
                print(f"REMOVED legacy {old_output.relative_to(repo)}")
            old_output_dir.rmdir()
    print(
        f"TOTAL complete={len(complete)} missing={missing} "
        f"no_hpo_baselines={skipped} created={created} updated={updated} "
        f"dry_run={not args.write}"
    )


if __name__ == "__main__":
    main()
