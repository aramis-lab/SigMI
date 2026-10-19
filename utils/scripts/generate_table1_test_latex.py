"""write Table 1 LaTeX from completed registration test runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


DATASETS = ("lumir", "abdomen", "resect", "trusted")
FAMILIES = ("svf", "ca", "syn")
BASE_METRICS = ("local_ncc", "mattes_mi", "nmi", "srwcr", "mindssc", "anatomix")
SIGMI_METRICS = ("sigmi9_mask07", "sigmi17_mask07", "sigmi33_mask07")
INFONCE_METRICS = ("infonce9_mask07", "infonce17_mask07", "infonce33_mask07")
METRICS = BASE_METRICS + SIGMI_METRICS + INFONCE_METRICS
FAMILY_NAMES = {"svf": "MultiresSVF", "ca": "ConvexAdam", "syn": "FireANTs SyN"}
SOLVER_NAMES = {"svf": "multires_svf", "ca": "convex_adam", "syn": "fireants_syn"}
METRIC_NAMES = {name: name for name in BASE_METRICS} | {
    name: "sigmi" for name in SIGMI_METRICS
} | {
    name: "infonce" for name in INFONCE_METRICS
}
METRIC_LABELS = {
    "local_ncc": "Squared LNCC",
    "mattes_mi": "Mattes MI",
    "nmi": "NMI",
    "srwcr": "SRWCR",
    "mindssc": "MIND-SSC",
    "anatomix": "Anatomix",
    "sigmi9_mask07": "SigMI-R9",
    "sigmi17_mask07": "SigMI-R17",
    "sigmi33_mask07": "SigMI-R33",
    "infonce9_mask07": "InfoNCE-R9",
    "infonce17_mask07": "InfoNCE-R17",
    "infonce33_mask07": "InfoNCE-R33",
}
ANNOTATION_FIELDS = {
    "lumir": ("fixed_label_map_relfile", "moving_label_map_relfile"),
    "abdomen": ("fixed_label_map_relfile", "moving_label_map_relfile"),
    "resect": ("reference_landmarks_world", "target_landmarks_world"),
    "trusted": (
        "fixed_label_map_relfile", "moving_label_map_relfile",
        "ct_landmarks_world", "us_landmarks_world",
    ),
}
# final per-case key, final aggregate mean/std, zero-field per-case key,
# zero-field aggregate mean/std, and the raw evaluator's final std ddof.
SCORES = {
    "lumir": {
        "dice": (
            "lumir_public_dice", "lumir_public_dice_mean", "lumir_public_dice_std",
            "identity_lumir_public_dice", "identity_lumir_public_dice_mean",
            "identity_lumir_public_dice_std", 0,
        ),
    },
    "abdomen": {
        "dice": (
            "learn2reg_abdomen_mrct_dice", "learn2reg_abdomen_mrct_dice_mean",
            "learn2reg_abdomen_mrct_dice_std",
            "identity_learn2reg_abdomen_mrct_dice",
            "identity_learn2reg_abdomen_mrct_dice_mean",
            "identity_learn2reg_abdomen_mrct_dice_std", 0,
        ),
    },
    "resect": {
        "tre": (
            "curious2018_tre_mean_mm", "curious2018_tre_mean_mm",
            "curious2018_tre_mean_mm_std",
            "identity_curious2018_tre_mean_mm",
            "identity_curious2018_tre_mean_mm_mean",
            "identity_curious2018_tre_mean_mm_std", 1,
        ),
    },
    "trusted": {
        "dice": (
            "trusted_dice", "trusted_dice", "trusted_dice_std",
            "identity_trusted_dice", "identity_trusted_dice_mean",
            "identity_trusted_dice_std", 0,
        ),
        "tre": (
            "trusted_tre_mm", "trusted_tre_mm", "trusted_tre_mm_std",
            "trusted_initial_tre_mm", "trusted_initial_tre_mm",
            "trusted_initial_tre_mm_std", 0,
        ),
    },
}
TABLE_MEASURES = {
    "lumir": ("dice",),
    "abdomen": ("dice",),
    "resect": ("tre",),
    "trusted": ("dice",),
}

STEMS = {
    f"{dataset}_{family}_{metric}": (dataset, family, metric)
    for dataset in DATASETS for family in FAMILIES for metric in METRICS
}
RETIRED_STEMS = {
    f"{dataset}_{family}_sigmi17"
    for dataset in DATASETS for family in FAMILIES
}


def _expected_sample_ids(repo, dataset):
    """read scored test ids from the released split metadata."""
    path = repo / "eval/registration/splits" / f"{dataset}.json"
    pairs = json.loads(path.read_text())["registration_pairs"]["test"]
    fields = ANNOTATION_FIELDS[dataset]
    ids = {pair["sample_id"] for pair in pairs if all(field in pair for field in fields)}
    assert ids, f"no scored test cases in {path}"
    return ids


def _measure(rows, key):
    """calculate a population summary from exact per-case values."""
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    assert values.size and np.isfinite(values).all(), f"missing or nonfinite {key}"
    return values, (float(np.mean(values)), float(np.std(values)))


def _check_reported(results, values, mean_key, std_key, ddof, run_dir):
    """cross-check per-case data against the saved evaluator summary."""
    assert np.isclose(
        float(results[mean_key]), float(np.mean(values)), rtol=1e-9, atol=1e-9
    ), f"reported mean differs from samples: {run_dir}: {mean_key}"
    assert np.isclose(
        float(results[std_key]), float(np.std(values, ddof=ddof)),
        rtol=1e-9, atol=1e-9,
    ), f"reported std differs from samples: {run_dir}: {std_key}"


def _read_record(repo, run_dir, key, overrides, expected_ids):
    """verify one finished test arm and collect its scored cases."""
    dataset, family, metric = key
    saved = yaml.safe_load((run_dir / ".hydra/config.yaml").read_text())
    hydra = yaml.safe_load((run_dir / ".hydra/hydra.yaml").read_text())
    registration = saved["eval"]["registration"]
    launcher = hydra["hydra"]["launcher"]
    assert saved["eval"]["split"] == "test"
    assert registration["dataset"]["split"] == "test"
    assert registration["dataset"]["n_samples"] is None
    assert registration["dataset"]["sample_ids"] is None
    assert registration["data"]["name"] == dataset
    assert registration["solver"]["name"] == SOLVER_NAMES[family]
    assert registration["metric"]["name"] == METRIC_NAMES[metric]
    assert registration["visualization"]["max_samples"] == 2
    assert registration["visualization"]["slicer"]["enabled"] is True
    assert registration["visualization"]["slicer"]["package_project"] is True
    assert launcher["constraint"] == "h100"
    assert launcher["account"].endswith("@h100")
    assert launcher["qos"].startswith("qos_gpu_h100")
    assert run_dir.parent.name == saved["run"]["id"]
    assert run_dir.name.endswith(f"_{saved['run']['id']}")

    snapshot_config = run_dir.parent / "code_snapshot/config"
    assert snapshot_config.is_dir(), f"test snapshot config absent: {run_dir}"
    with initialize_config_dir(version_base="1.3", config_dir=str(snapshot_config)):
        expected = compose(config_name="pipeline", overrides=overrides)
    assert saved["eval"]["split"] == expected.eval.split
    expected_registration = OmegaConf.to_container(
        expected.eval.registration, resolve=False
    )
    for field in (
        "data", "metric", "solver", "dataset", "evaluation",
        "exports", "visualization", "artifact_dir",
    ):
        actual = registration[field]
        composed = expected_registration[field]
        assert actual == composed, (
            f"saved test {field} differs from selected registration preset: {run_dir}"
        )

    result_path = run_dir / registration["artifact_dir"] / "results.json"
    sample_path = run_dir / registration["artifact_dir"] / "sample_metrics.csv"
    if not result_path.is_file() or not sample_path.is_file():
        return None
    results = json.loads(result_path.read_text())
    with sample_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    sample_ids = [row["sample_id"] for row in rows]
    assert len(sample_ids) == len(set(sample_ids))
    assert set(sample_ids) == expected_ids[dataset], (
        f"test case set differs from released scored split: {run_dir}"
    )
    assert int(results["num_samples"]) == len(rows)
    assert int(results["num_local_metric_samples"]) == len(rows)
    assert int(results["num_skipped_local_metric_samples"]) == 0
    assert all(row["local_metrics_computed"] == "True" for row in rows)

    scores = {}
    identity_by_sample = {}
    for measure, spec in SCORES[dataset].items():
        final_key, mean_key, std_key, identity_key, id_mean, id_std, ddof = spec
        final_values, final_stats = _measure(rows, final_key)
        identity_values, identity_stats = _measure(rows, identity_key)
        _check_reported(results, final_values, mean_key, std_key, ddof, run_dir)
        _check_reported(results, identity_values, id_mean, id_std, 0, run_dir)
        scores[measure] = final_stats
        identity_by_sample[measure] = dict(zip(sample_ids, identity_values))
    return {
        "run_dir": run_dir,
        "scores": scores,
        "identity_by_sample": identity_by_sample,
    }


def _scan(repo):
    """find test arms by their saved Hydra selection and dataset split."""
    expected_ids = {dataset: _expected_sample_ids(repo, dataset) for dataset in DATASETS}
    completed = {}
    unfinished = {}
    for override_path in sorted(
        (repo / "outputs_multirun").glob("*/*/.hydra/overrides.yaml")
    ):
        run_dir = override_path.parents[1]
        config_path = run_dir / ".hydra/config.yaml"
        if not config_path.is_file():
            continue
        saved = yaml.safe_load(config_path.read_text())
        if saved["eval"]["registration"]["dataset"]["split"] != "test":
            continue
        overrides = yaml.safe_load(override_path.read_text())
        selected = [
            value.removeprefix("eval/registration=table1/")
            for value in overrides
            if value.startswith("eval/registration=table1/")
        ]
        if not selected:
            continue
        assert len(selected) == 1, f"ambiguous Table 1 selector: {override_path}"
        stem = selected[0]
        if stem in RETIRED_STEMS:
            print(f"IGNORED retired SigMI17 test: {run_dir.relative_to(repo)}")
            continue
        assert stem in STEMS, f"unknown Table 1 arm: {override_path}: {stem}"
        key = STEMS[stem]
        record = _read_record(repo, run_dir, key, overrides, expected_ids)
        if record is None:
            unfinished.setdefault(key, []).append(run_dir)
            continue
        assert key not in completed, (
            f"duplicate completed test arm {stem}: "
            f"{completed[key]['run_dir']} and {run_dir}"
        )
        completed[key] = record

    baseline = {}
    for (dataset, _, _), record in completed.items():
        for measure, by_sample in record["identity_by_sample"].items():
            baseline_key = (dataset, measure)
            if baseline_key in baseline:
                previous = baseline[baseline_key]
                assert by_sample.keys() == previous.keys()
                assert all(np.isclose(
                    value, previous[sample_id], rtol=1e-9, atol=1e-9
                ) for sample_id, value in by_sample.items()), (
                    f"unregistered {baseline_key} differs across test runs: "
                    f"{record['run_dir']}"
                )
            else:
                baseline[baseline_key] = by_sample

    for dataset in DATASETS:
        for family in FAMILIES:
            for metric in METRICS:
                key = (dataset, family, metric)
                stem = f"{dataset}_{family}_{metric}"
                if key in completed:
                    record = completed[key]
                    print(f"READY {stem}: {record['run_dir'].relative_to(repo)}")
                else:
                    paths = unfinished.get(key, [])
                    detail = (
                        ", ".join(str(path.relative_to(repo)) for path in paths)
                        if paths else "no test run found"
                    )
                    print(f"MISSING {stem}: {detail}")
    return completed, baseline


def _cell(stats, measure, bold_mean=False):
    """format a scored mean and population std with explicit table units."""
    if stats is None:
        return r"\textemdash{}"
    scale = 100.0 if measure == "dice" else 1.0
    mean, std = stats
    mean_text = f"{mean * scale:.2f}"
    if bold_mean:
        mean_text = rf"\mathbf{{{mean_text}}}"
    return "$" + f"{mean_text} \\pm {std * scale:.2f}" + "$"


def _table(completed, baseline):
    """render the paper's solver-by-similarity layout without runtime columns."""
    winners = {}
    for dataset in DATASETS:
        for family in FAMILIES:
            available = [
                metric for metric in METRICS
                if (dataset, family, metric) in completed
            ]
            if not available:
                continue
            for measure in TABLE_MEASURES[dataset]:
                rank = max if measure == "dice" else min
                winners[(dataset, family, measure)] = rank(
                    available,
                    key=lambda metric: completed[(dataset, family, metric)]["scores"][measure][0],
                )

    def cells(dataset, family=None, metric=None):
        if family is None:
            source = {
                measure: (
                    float(np.mean(list(baseline[(dataset, measure)].values()))),
                    float(np.std(list(baseline[(dataset, measure)].values()))),
                )
                for measure in TABLE_MEASURES[dataset]
                if (dataset, measure) in baseline
            }
        else:
            record = completed.get((dataset, family, metric))
            source = record["scores"] if record is not None else {}
        return [
            _cell(
                source.get(measure), measure,
                bold_mean=winners.get((dataset, family, measure)) == metric
                if family is not None else False,
            )
            for measure in TABLE_MEASURES[dataset]
        ]

    lines = [
        r"\begin{table}[t]",
        (
            r"  \caption{Test-set registration performance. Unregistered "
            r"uses the identity deformation. Entries are mean $\pm$ "
            r"population standard deviation across scored cases. "
            r"Dice is in percent; TRE is in millimetres. "
            r"TRUSTED uses voxel Dice on the prepared CT grid. "
            r"\textemdash{} denotes a missing completed run.}"
        ),
        r"  \label{tab:solver-measure-comparison}",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \renewcommand{\arraystretch}{1.1}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \begin{tabular}{@{}llrrrr@{}}",
        r"    \toprule",
        r"    & & LuMIR & Abdomen & RESECT & TRUSTED \\",
        r"    \cmidrule(lr){3-3}",
        r"    \cmidrule(lr){4-4}",
        r"    \cmidrule(lr){5-5}",
        r"    \cmidrule(lr){6-6}",
        (
            r"    Solver & Similarity & Dice (\%) $\uparrow$"
            r" & Dice (\%) $\uparrow$ & TRE (mm) $\downarrow$"
            r" & Dice (\%) $\uparrow$ \\"
        ),
        r"    \midrule",
    ]
    baseline_cells = []
    for dataset in DATASETS:
        baseline_cells.extend(cells(dataset))
    lines.append(
        "    " + " & ".join(["", "Unregistered", *baseline_cells]) + r" \\"
    )
    for family in FAMILIES:
        lines.append(r"    \midrule")
        for index, metric in enumerate(METRICS):
            if metric == SIGMI_METRICS[0]:
                lines.append(r"    \cmidrule(lr){2-6}")
            solver = (
                rf"\multirow{{{len(METRICS)}}}{{*}}{{{FAMILY_NAMES[family]}}}"
                if index == 0 else ""
            )
            values = []
            for dataset in DATASETS:
                values.extend(cells(dataset, family, metric))
            lines.append(
                "    " + " & ".join([solver, METRIC_LABELS[metric], *values]) + r" \\"
            )
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}%",
        r"  }",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        help="LaTeX text file (default: table1_test_latex.txt at repository root)",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    output = args.output or repo / "table1_test_latex.txt"
    completed, baseline = _scan(repo)
    text = _table(completed, baseline)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(
        f"WROTE {output}: completed={len(completed)} "
        f"missing={len(STEMS) - len(completed)}"
    )


if __name__ == "__main__":
    main()
