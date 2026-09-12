"""generate Table 1 solver presets from completed registration HPO runs."""

import argparse
import copy
import json
import math
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


DATASETS = ("lumir", "abdomen", "resect", "trusted", "psmareg")
SOLVERS = ("ca", "svf", "syn")
METRICS = (
    "local_ncc", "mattes_mi", "nmi", "srwcr", "mindssc", "anatomix", "sigmi17",
)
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


def _identity(run_dir, signatures):
    """identify one arm from saved Hydra values, then check its group selectors."""
    config = yaml.safe_load((run_dir / ".hydra/config.yaml").read_text())
    registration = config["eval"]["registration"]
    dataset = registration["data"]["name"]
    family = SOLVER_FAMILIES[registration["solver"]["name"]]
    base_name = f"{family}_{dataset}"
    metric_matches = [
        name for name, signature in signatures.items()
        if registration["metric"] == signature
    ]
    assert len(metric_matches) == 1, (
        f"saved metric parameters do not identify one preset: {run_dir}: "
        f"matches={metric_matches}"
    )
    metric = metric_matches[0]
    selectors = yaml.safe_load((run_dir / ".hydra/overrides.yaml").read_text())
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
    del registration["hpo"]["study_name"]
    del registration["hpo"]["search_space"]
    return common


def _selected_run(run_dir, key, config, repo):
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
    assert config["eval"]["registration"]["solver"] == base, (
        f"saved solver differs from current inherited base: {run_dir}: {base_path}"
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
        "config": config,
        "base_name": base_name,
        "overrides": expected_overrides,
        "trial": winner["trial_number"],
        "objective": objective,
        "value": float(winner["mean_objective"]),
    }


def _preset_text(record, repo):
    """write only selected solver values on top of the matching base preset."""
    body = {
        "defaults": [
            f"/eval/registration/solver/{record['base_name']}@_here_",
            "_self_",
        ]
    }
    for path, value in record["overrides"].items():
        parts = path.removeprefix(SOLVER_PREFIX).split(".")
        current = body
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = value
    source = record["run_dir"].relative_to(repo)
    header = (
        "# @package eval.registration.solver\n"
        "# generated by utils/scripts/generate_table1_solver_configs.py\n"
        f"# source: {source}/registration_hpo/study_summary.json\n"
        f"# selected trial: {record['trial']}; "
        f"{record['objective']}: {record['value']}\n"
    )
    return header + yaml.safe_dump(body, sort_keys=False)


def _verify_generated(repo, records):
    """compose every generated preset and compare all effective solver values."""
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
                    f"eval/metric@eval.registration.metric={metric}",
                    f"eval/registration/solver=table1/{stem}",
                ],
            )
            actual = OmegaConf.to_container(
                config.eval.registration.solver, resolve=False
            )
            expected = copy.deepcopy(
                record["config"]["eval"]["registration"]["solver"]
            )
            for path, value in record["overrides"].items():
                current = expected
                parts = path.removeprefix(SOLVER_PREFIX).split(".")
                for part in parts[:-1]:
                    current = current[part]
                current[parts[-1]] = value
            assert actual == expected, f"generated solver differs: {stem}"
            assert OmegaConf.to_container(
                config.eval.registration.metric, resolve=False
            ) == record["config"]["eval"]["registration"]["metric"], (
                f"generated config changed metric preset: {stem}"
            )
    print(f"VERIFIED {len(records)} generated Hydra compositions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true",
        help="create presets; otherwise only audit and report the matrix",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    config_dir = repo / "config"
    output_dir = config_dir / "eval/registration/solver/table1"
    signatures = _metric_signatures(config_dir)
    expected_keys = {
        (dataset, family, metric)
        for dataset in DATASETS
        for family in SOLVERS
        for metric in METRICS
        if (dataset, family) not in NO_HPO
    }
    complete = {}
    unfinished = {}
    common_by_family = {}
    search = repo / "outputs_multirun"
    for config_path in sorted(search.glob("*table1*/*/.hydra/config.yaml")):
        run_dir = config_path.parents[1]
        key, config = _identity(run_dir, signatures)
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
        record = _selected_run(run_dir, key, config, repo)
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
    missing = 0
    skipped = 0
    for dataset in DATASETS:
        for family in SOLVERS:
            for metric in METRICS:
                stem = f"{dataset}_{family}_{metric}"
                key = (dataset, family, metric)
                if (dataset, family) in NO_HPO:
                    print(f"SKIP {stem}: no HPO required for this solver/dataset")
                    skipped += 1
                    continue
                base = config_dir / "eval/registration/solver" / f"{family}_{dataset}.yaml"
                if not base.is_file():
                    print(f"MISSING {stem}: base solver config absent")
                    missing += 1
                    continue
                if key not in complete:
                    candidates = unfinished.get(key, [])
                    detail = (
                        ", ".join(candidates)
                        if candidates else "no Table 1 HPO run found"
                    )
                    print(f"MISSING {stem}: no completed HPO result; {detail}")
                    missing += 1
                    continue
                output = output_dir / f"{stem}.yaml"
                text = _preset_text(complete[key], repo)
                if args.write:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    if output.exists():
                        assert output.read_text() == text, (
                            f"existing generated preset differs: {output}"
                        )
                        print(f"UNCHANGED {stem}")
                    else:
                        output.write_text(text)
                        print(f"CREATED {stem}")
                        created += 1
                else:
                    print(f"READY {stem}: {complete[key]['run_dir'].relative_to(repo)}")
    if args.write:
        _verify_generated(repo, complete)
    print(
        f"TOTAL complete={len(complete)} missing={missing} "
        f"skipped={skipped} created={created} dry_run={not args.write}"
    )


if __name__ == "__main__":
    main()
