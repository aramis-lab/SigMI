"""write Table 1 LaTeX from completed registration test runs."""

import argparse
import copy
import hashlib
import csv
import json
import re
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
    _validate_sample_coverage(rows, results, expected_ids[dataset], run_dir)
    sample_ids = [row["sample_id"] for row in rows]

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



def _unique_object(pairs):
    """reject duplicate manifest keys instead of silently keeping the last one."""
    result = {}
    for key, value in pairs:
        assert key not in result, f"duplicate manifest key: {key}"
        result[key] = value
    return result


def _manifest_selections(manifest):
    """select only explicit verified sources, keeping pending replacements empty."""
    expected_refresh = {
        f"{dataset}_{family}_{metric}"
        for dataset in DATASETS for family in FAMILIES
        for metric in (SIGMI_METRICS[2], *INFONCE_METRICS)
    } | {
        f"trusted_ca_{metric}" for metric in BASE_METRICS + SIGMI_METRICS[:2]
    }
    assert manifest["schema_version"] == 1
    assert set(manifest["cells"]) == expected_refresh
    assert set(manifest["reuse"]) == set(STEMS) - expected_refresh
    selections = {}
    pending = {}
    paths = set()
    for stem, source in manifest["reuse"].items():
        path = Path(source["run_dir"]).resolve()
        assert path not in paths, f"duplicate selected run: {path}"
        paths.add(path)
        selections[stem] = (path, source["artifact_sha256"])
    for stem, cell in manifest["cells"].items():
        assert cell["stem"] == stem
        replacement = stem.startswith("trusted_ca_") and stem.split("_", 2)[2] in BASE_METRICS + SIGMI_METRICS[:2]
        assert bool(cell["replaces"]) == replacement, f"incorrect supersession: {stem}"
        if cell["state"] != "verified":
            assert cell["selected_attempt"] is None
            pending[stem] = cell["state"]
            continue
        selected = cell["selected_attempt"]
        verified = [
            index for index, attempt in enumerate(cell["attempts"])
            if attempt["state"] == "verified"
        ]
        assert verified == [selected], f"ambiguous verified attempts: {stem}"
        attempt = cell["attempts"][selected]
        assert attempt["number"] == selected
        source = attempt["verification"]
        assert attempt["run_dir"] == source["run_dir"]
        path = Path(source["run_dir"]).resolve()
        assert path not in paths, f"duplicate selected run: {path}"
        assert all(
            path != (Path(manifest["repo"]) / previous).resolve()
            for previous in cell["replaces"]
        ), f"replacement selected its stale predecessor: {stem}"
        paths.add(path)
        selections[stem] = (path, source["artifact_sha256"])
    return selections, pending


def _semantic_registration(registration):
    """remove only proven inactive legacy settings and resolve path aliases."""
    registration = copy.deepcopy(registration)
    solver = registration["solver"]
    if solver["name"] == "convex_adam":
        for key in ("affine_fit", "rigid_fit"):
            if key in solver:
                assert solver[key]["enabled"] is False, f"active removed stage: {key}"
                del solver[key]
    if registration["metric"]["name"] in BASE_METRICS:
        solver.pop("memory_efficient_backward", None)
    return _canonical_paths({
        key: registration[key]
        for key in ("data", "metric", "solver", "dataset", "evaluation", "exports")
    })


def _canonical_paths(value):
    """compare existing absolute paths by the files they actually reference."""
    if isinstance(value, dict):
        return {key: _canonical_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical_paths(item) for item in value]
    if isinstance(value, str) and value.startswith("/") and Path(value).exists():
        return str(Path(value).resolve())
    return value


def _validate_sample_coverage(rows, results, expected_ids, run_dir):
    """require exactly the scored split, once each, with every metric computed."""
    sample_ids = [row["sample_id"] for row in rows]
    assert len(sample_ids) == len(set(sample_ids)), f"duplicate scored cases: {run_dir}"
    assert set(sample_ids) == expected_ids, f"test case set differs from released scored split: {run_dir}"
    assert int(results["num_samples"]) == len(rows)
    assert int(results["num_local_metric_samples"]) == len(rows)
    assert int(results["num_skipped_local_metric_samples"]) == 0
    assert all(row["local_metrics_computed"] == "True" for row in rows)


def _identity_baselines(completed):
    """require the same per-case identity scores across selected methods."""
    baseline = {}
    for (dataset, _, _), record in completed.items():
        for measure, by_sample in record["identity_by_sample"].items():
            key = (dataset, measure)
            if key in baseline:
                assert by_sample.keys() == baseline[key].keys()
                assert all(
                    np.isclose(value, baseline[key][sample_id], rtol=1e-9, atol=1e-9)
                    for sample_id, value in by_sample.items()
                ), f"unregistered scores differ across selected runs: {record['run_dir']}"
            else:
                baseline[key] = by_sample
    return baseline


def _verify_artifact_hashes(run_dir, hashes):
    """reject changed or incomplete declared source artifacts."""
    assert set(hashes) == {
        ".hydra/config.yaml", "registration_eval/results.json",
        "registration_eval/sample_metrics.csv",
    }
    for name, digest in hashes.items():
        assert hashlib.sha256((run_dir / name).read_bytes()).hexdigest() == digest, (
            f"selected artifact changed: {run_dir / name}"
        )


def _scan_manifest(repo, manifest_path):
    """verify declared replacements and reused artifacts without timestamp selection."""
    manifest = json.loads(manifest_path.read_text(), object_pairs_hook=_unique_object)
    snapshot = Path(manifest["snapshot"])
    assert (snapshot / ".snapshot_commit").read_text().strip() == manifest["commit"]
    runtime_paths = [
        "eval_registration.py", "eval/model.py", "utils/checkpoint.py",
        "eval/registration/evaluator.py", "eval/registration/datasets.py",
        "eval/registration/mapping_utils.py", "data/registration.py",
        "data/registration_transforms.py",
    ]
    runtime_paths += [
        str(path.relative_to(snapshot))
        for directory in ("eval/metrics", "eval/registration/solvers", "eval/registration/evaluations")
        for path in (snapshot / directory).rglob("*.py")
    ]
    for name in runtime_paths:
        assert (repo / name).read_bytes() == (snapshot / name).read_bytes(), (
            f"registration implementation changed since manifest audit: {name}"
        )
    selections, pending = _manifest_selections(manifest)
    expected_ids = {dataset: _expected_sample_ids(repo, dataset) for dataset in DATASETS}
    completed = {}
    for stem, (run_dir, hashes) in sorted(selections.items()):
        _verify_artifact_hashes(run_dir, hashes)
        key = STEMS[stem]
        overrides = yaml.safe_load((run_dir / ".hydra/overrides.yaml").read_text())
        record = _read_record(repo, run_dir, key, overrides, expected_ids)
        assert record is not None, f"declared verified source is incomplete: {run_dir}"
        with initialize_config_dir(version_base="1.3", config_dir=str(repo / "config")):
            current = compose(
                config_name="pipeline",
                overrides=[
                    "run.name=table1_current_provenance_audit",
                    "run.id=table1_current_provenance_audit",
                    f"data@eval.registration.data={key[0]}",
                    f"eval/registration=table1/{stem}", "eval.split=test",
                    "eval.registration.dataset.split=test",
                    "eval.registration.dataset.n_samples=null",
                    "eval.registration.dataset.sample_ids=null",
                ],
            )
            expected = OmegaConf.to_container(current.eval.registration, resolve=True)
        saved = OmegaConf.load(run_dir / ".hydra/config.yaml")
        actual = OmegaConf.to_container(saved.eval.registration, resolve=True)
        assert _semantic_registration(actual) == _semantic_registration(expected), (
            f"selected run differs from current scientific preset: {stem}: {run_dir}"
        )
        completed[key] = record
        print(f"VERIFIED {stem}: {run_dir}")
    for stem, state in sorted(pending.items()):
        print(f"PENDING {stem}: {state}; no stale fallback selected")
    baseline = _identity_baselines(completed)
    return completed, baseline


def _cell(stats, measure, rank=None):
    """format the paper's mean and population std, highlighting the mean only."""
    if stats is None:
        return r"\textemdash{}"
    assert rank in (None, "best", "second")
    scale = 100.0 if measure == "dice" else 1.0
    mean, std = stats
    mean_text = f"{mean * scale:.2f}"
    if rank == "best":
        mean_text = rf"\mathbf{{{mean_text}}}"
    elif rank == "second":
        mean_text = rf"\underline{{{mean_text}}}"
    return "$" + f"{mean_text}~({std * scale:.2f})" + "$"


def _table(completed, baseline):
    """match the manuscript table, expanding each solver to twelve metric rows."""
    ranks = {}
    for dataset in DATASETS:
        for family in FAMILIES:
            if not all((dataset, family, metric) in completed for metric in METRICS):
                continue
            for measure in TABLE_MEASURES[dataset]:
                values = sorted({
                    completed[(dataset, family, metric)]["scores"][measure][0]
                    for metric in METRICS
                }, reverse=measure == "dice")
                for metric in METRICS:
                    value = completed[(dataset, family, metric)]["scores"][measure][0]
                    if value == values[0]:
                        ranks[(dataset, family, metric, measure)] = "best"
                    elif len(values) > 1 and value == values[1]:
                        ranks[(dataset, family, metric, measure)] = "second"
    missing = len(STEMS) - len(completed)
    caption = (
        r"  \caption{\textbf{Multimodal multi-organ registration performance.} "
        r"Entries are mean (population standard deviation) across scored cases. "
        r"Dice is in percent; TRE is in mm. TRUSTED uses voxel Dice on the prepared CT grid. "
        r"Bolding and underlining represent the best and second-best results."
    )
    if missing:
        caption += (
            rf" \textbf{{Incomplete preview: {len(completed)}/{len(STEMS)} cells available.}} "
            r"\textemdash{} marks pending results; rankings are shown only for complete comparison groups."
        )
    caption += "}"
    lines = [
        r"\begin{table}[t]", caption,
        r"  \label{tab:solver-measure-comparison}", r"  \centering",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llcccc@{}}",
        r"    \toprule", r"    & & LuMIR & Abdomen & RESECT & TRUSTED \\",
        r"    \cmidrule(lr){3-3}", r"    \cmidrule(lr){4-4}",
        r"    \cmidrule(lr){5-5}", r"    \cmidrule(lr){6-6}",
        r"    Solver & Similarity & Dice (\%) $\uparrow$ & Dice (\%) $\uparrow$ & TRE (mm) $\downarrow$ & Dice (\%) $\uparrow$ \\",
        r"    \midrule",
    ]
    identity = []
    for dataset in DATASETS:
        for measure in TABLE_MEASURES[dataset]:
            key = (dataset, measure)
            stats = None
            if key in baseline:
                values = list(baseline[key].values())
                stats = (float(np.mean(values)), float(np.std(values)))
            identity.append(_cell(stats, measure))
    lines.append("    " + " & ".join(["", "Unregistered", *identity]) + r" \\")
    for family in FAMILIES:
        lines.append(r"    \midrule")
        for index, metric in enumerate(METRICS):
            if metric in (SIGMI_METRICS[0], INFONCE_METRICS[0]):
                lines.append(r"    \cmidrule(lr){2-6}")
            solver = rf"\multirow{{{len(METRICS)}}}{{*}}{{{FAMILY_NAMES[family]}}}" if index == 0 else ""
            cells = []
            for dataset in DATASETS:
                key = (dataset, family, metric)
                for measure in TABLE_MEASURES[dataset]:
                    stats = completed[key]["scores"][measure] if key in completed else None
                    cells.append(_cell(stats, measure, ranks.get((*key, measure))))
            lines.append("    " + " & ".join([solver, METRIC_LABELS[metric], *cells]) + r" \\")
    lines.extend([r"    \bottomrule", r"  \end{tabular*}", r"\end{table}"])
    return "\n".join(lines) + "\n"



def _verify_rendered_table(text, completed):
    """cross-check every rendered score position against its selected case statistics."""
    labels = {label: metric for metric, label in METRIC_LABELS.items()}
    families = {label: family for family, label in FAMILY_NAMES.items()}
    family = None
    seen = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.endswith(r"\\"):
            continue
        columns = [part.strip() for part in stripped[:-2].split("&")]
        if len(columns) != 6 or columns[1] not in labels:
            continue
        if columns[0]:
            match = re.fullmatch(r"\\multirow\{12\}\{\*\}\{([^}]+)\}", columns[0])
            assert match is not None, f"unexpected solver header: {columns[0]}"
            family = families[match.group(1)]
        assert family in FAMILIES
        metric = labels[columns[1]]
        for dataset, cell in zip(DATASETS, columns[2:]):
            key = (dataset, family, metric)
            assert key not in seen, f"duplicate rendered cell: {key}"
            seen.add(key)
            if key not in completed:
                assert cell == r"\textemdash{}", f"pending cell contains a stale score: {key}"
                continue
            measure = TABLE_MEASURES[dataset][0]
            mean, std = completed[key]["scores"][measure]
            scale = 100.0 if measure == "dice" else 1.0
            plain = re.sub(r"\\(?:mathbf|underline)\{([^}]+)\}", r"\1", cell)
            match = re.fullmatch(r"\$(-?\d+\.\d{2})~\((-?\d+\.\d{2})\)\$", plain)
            assert match is not None, f"unexpected score formatting: {key}: {cell}"
            assert match.groups() == (f"{mean * scale:.2f}", f"{std * scale:.2f}"), (
                f"rendered value differs from selected case statistics: {key}"
            )
    assert seen == set(STEMS.values()), f"rendered matrix incomplete: {len(seen)}/144 positions"
    return {
        "validated_score_positions": len(seen), "validated_score_values": len(completed),
        "pending_score_positions": len(seen) - len(completed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="explicit test-refresh provenance manifest")
    parser.add_argument("--output", type=Path, help="LaTeX table artifact; manuscript is never edited")
    parser.add_argument("--require-complete", action="store_true", help="refuse to write an incomplete final table")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    OmegaConf.register_new_resolver("oc.eval", eval, replace=True)
    completed, baseline = _scan_manifest(repo, args.manifest.resolve())
    if args.require_complete:
        assert len(completed) == len(STEMS), f"incomplete Table 1: {len(completed)}/{len(STEMS)}"
    output = args.output or repo / "table1_test_latex.txt"
    text = _table(completed, baseline)
    rendered_validation = _verify_rendered_table(text, completed)
    text += f"% source manifest: {args.manifest.resolve()}\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    report = {
        "rendered_validation": rendered_validation,
        "manifest": str(args.manifest.resolve()), "completed_cells": len(completed),
        "expected_cells": len(STEMS), "complete": len(completed) == len(STEMS),
        "sources": {"_".join(key): str(record["run_dir"]) for key, record in sorted(completed.items())},
    }
    output.with_suffix(".sources.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"WROTE {output}: completed={len(completed)} missing={len(STEMS) - len(completed)}")


if __name__ == "__main__":
    main()
