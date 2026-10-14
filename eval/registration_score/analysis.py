import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.stats import pearsonr, rankdata, spearmanr

from utils.offline_logging import write_csv, write_json


def read_cases(cfg):
    """read only completed collections and preserve paired scorer outputs."""
    split = str(cfg.eval.registration_score.analysis.split)
    assert split in ("val", "test")
    plan = json.loads(Path(cfg.eval.registration_score.registration.plan_path).read_text())
    arms = plan["arms"]
    if cfg.eval.registration_score.analysis.arm_indices is not None:
        arms = [arms[int(index)] for index in cfg.eval.registration_score.analysis.arm_indices]
    cases = []
    for arm in arms:
        matches = [Path(root) for root in cfg.eval.registration_score.analysis.collection_dirs if (Path(root) / "completed" / split / f"{arm['key']}.json").is_file()]
        assert len(matches) == 1, f"provide exactly one completed collection directory for {arm['key']}"
        collection_dir = matches[0]
        completion = collection_dir / "completed" / split / f"{arm['key']}.json"
        assert completion.exists(), f"score collection incomplete: {completion}"
        completed = json.loads(completion.read_text())
        assert completed["plan_sha256"] == plan["sha256"]
        expected = {arm["selected_trial"]} if split == "test" else {trial["number"] for trial in arm["trials"]}
        assert set(completed["trials"]) == expected, f"finish all planned {split} trials before analyzing {arm['key']}"
        for number in sorted(expected):
            directory = collection_dir / split / arm["key"] / f"trial_{number}"
            records = sorted((directory / "cases").glob("*.json"))
            manifest = json.loads((directory / "collection.json").read_text())
            assert not manifest["sample_subset_requested"], "canary subsets must use a separate Hydra run and cannot be analyzed as full collections"
            assert {path.stem for path in records} == set(manifest["sample_ids"])
            for path in records:
                record = json.loads(path.read_text())
                identity = record["identity"]
                assert identity["split"] == split and identity["plan_sha256"] == plan["sha256"]
                for scorer, scores in record["scorers"].items():
                    cases.append({"identity": identity, "scorer": scorer, "scores": scores, "record_path": str(path.resolve())})
    assert cases, "no completed score records"
    return cases


def group_key(case):
    identity = case["identity"]
    return (identity["dataset"], identity["solver"], int(identity["rf"]), case["scorer"], identity["producer"])


def feature_value(case, feature):
    """use central landmark patches as the primary landmark-dataset scores."""
    scores = case["scores"]
    if feature in ("initial_mean", "final_mean"):
        state = feature.removesuffix("_mean")
        if case["identity"]["dataset"] == "resect":
            return scores[f"{state}_landmark_mean"]
        return scores[state]["mean"]
    if feature == "final_coverage":
        return scores["final_landmark_coverage"] if case["identity"]["dataset"] == "resect" else scores["final"]["coverage"]
    if feature == "final_macro_mean":
        assert case["identity"]["dataset"] != "resect"
        return scores[feature]
    if feature == "mean_change":
        return feature_value(case, "final_mean") - feature_value(case, "initial_mean")
    if feature.startswith("final_q"):
        distribution = scores["final_landmark_distribution"] if case["identity"]["dataset"] == "resect" else scores["final"]
        return distribution["quantiles"][str(float(feature.removeprefix("final_q")) / 100)]
    raise ValueError(f"unsupported analysis feature: {feature}")


def quality_values(cases, cfg):
    definition = cfg.eval.registration_score.analysis.definitions[cases[0]["identity"]["dataset"]]
    values = np.asarray([case["scores"]["quality"][definition.metric] for case in cases], dtype=np.float64)
    assert np.isfinite(values).all()
    sign = 1 if definition.higher_is_better else -1
    bad = None if definition.failure_threshold is None else sign * values < sign * float(definition.failure_threshold)
    return values, sign * values, bad


def correlation(scores, quality):
    """measure rank agreement and linear association between score and quality."""
    values = np.asarray([np.nan if value is None else value for value in scores], dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(quality)
    if valid.sum() < 2 or np.unique(values[valid]).size < 2 or np.unique(quality[valid]).size < 2:
        return {"rho": None, "pearson_r": None, "n_valid": int(valid.sum()), "n_missing": int((~valid).sum())}
    return {"rho": float(spearmanr(values[valid], quality[valid]).statistic), "pearson_r": float(pearsonr(values[valid], quality[valid]).statistic), "n_valid": int(valid.sum()), "n_missing": int((~valid).sum())}


def ranking_scores(cases, feature):
    """keep unsupported estimates in rejection analysis as the lowest confidence."""
    values = [feature_value(case, feature) for case in cases]
    finite = [value for value in values if value is not None]
    assert finite, "no supported estimates in this analysis group"
    sentinel = float(np.nextafter(min(finite), -np.inf))
    return np.asarray([sentinel if value is None else value for value in values]), np.asarray([value is None for value in values])


def rejection_counts(rejected, bad):
    return {
        "n": len(bad), "n_bad": int(bad.sum()), "n_good": int((~bad).sum()),
        "true_rejections": int((rejected & bad).sum()), "false_rejections": int((rejected & ~bad).sum()),
        "failure_sensitivity": float((rejected & bad).sum() / bad.sum()) if bad.any() else None,
        "false_rejection_rate": float((rejected & ~bad).sum() / (~bad).sum()) if (~bad).any() else None,
        "coverage": float((~rejected).mean()),
    }


def threshold_sweep(values, missing, bad, quality):
    """record every operating point, including ties and unsupported scores."""
    finite = values[~missing]
    thresholds = np.r_[np.nextafter(finite.min(), -np.inf), np.nextafter(np.unique(finite), np.inf)]
    rows = []
    for threshold in thresholds:
        rejected = missing | (values < threshold)
        kept = ~rejected
        rows.append({"threshold": float(threshold), **rejection_counts(rejected, bad), "retained_mean_quality": float(quality[kept].mean()) if kept.any() else None, "retained_failure_rate": float(bad[kept].mean()) if kept.any() else None})
    return rows


def aucs(values, bad):
    if not bad.any() or bad.all():
        return {"failure_auroc": None, "failure_average_precision": None}
    ranks = rankdata(-values)
    positives = int(bad.sum())
    auroc = (ranks[bad].sum() - positives * (positives + 1) / 2) / (positives * (~bad).sum())
    order = np.argsort(values, kind="stable")
    scores, labels = values[order], bad[order]
    tp, fp, previous_recall, average_precision = 0, 0, 0.0, 0.0
    for _, indices in itertools.groupby(range(len(scores)), key=lambda index: scores[index]):
        indices = list(indices)
        tp += int(labels[indices].sum())
        fp += int((~labels[indices]).sum())
        recall = tp / positives
        average_precision += (recall - previous_recall) * tp / (tp + fp)
        previous_recall = recall
    return {"failure_auroc": float(auroc), "failure_average_precision": float(average_precision)}


def patient_components(cases):
    """join all reused patients, including connected subjects in brain pairs."""
    parent = {}
    def find(subject):
        parent.setdefault(subject, subject)
        while parent[subject] != subject:
            subject = parent[subject]
        return subject
    for case in cases:
        subjects = case["identity"]["subjects"]
        for subject in subjects[1:]:
            first, second = find(subjects[0]), find(subject)
            parent[max(first, second)] = min(first, second)
        find(subjects[0])
    return [find(case["identity"]["subjects"][0]) for case in cases]


def analyze(cfg, output_dir):
    """summarize case, label, and landmark associations without fitting on test."""
    cases = read_cases(cfg)
    grouped = {}
    case_rows, label_rows, landmark_rows = [], [], []
    for case in cases:
        grouped.setdefault(group_key(case), []).append(case)
        identity, scores = case["identity"], case["scores"]
        flat = {key: identity[key] for key in ("dataset", "solver", "rf", "producer", "trial", "split", "sample_id", "orig_id")}
        flat.update({"scorer": case["scorer"], "subjects": identity["subjects"], "primary_initial_mean": feature_value(case, "initial_mean"), "primary_final_mean": feature_value(case, "final_mean"), "record_path": case["record_path"], "initial_map_path": scores["initial_map_path"], "final_map_path": scores["final_map_path"]})
        flat["analysis_feature"] = str(cfg.eval.registration_score.analysis.feature)
        flat["analysis_feature_value"] = feature_value(case, cfg.eval.registration_score.analysis.feature)
        definition = cfg.eval.registration_score.analysis.definitions[identity["dataset"]]
        flat["quality_metric"] = str(definition.metric)
        flat["quality"] = scores["quality"][definition.metric]
        flat["initial_quality"] = scores["identity_quality"][definition.metric]
        for state in ("initial", "final"):
            for key in ("count", "roi_count", "mean", "std", "min", "max", "coverage"):
                flat[f"dense_{state}_{key}"] = scores[state][key]
            for quantile, value in scores[state]["quantiles"].items():
                flat[f"dense_{state}_q{quantile}"] = value
        case_rows.append(flat)
        for row in scores["labels"]:
            label_rows.append({**{key: flat[key] for key in ("dataset", "solver", "rf", "producer", "trial", "split", "sample_id", "scorer")}, "label": row["label"], "initial_mean": row["initial"]["mean"], "final_mean": row["final"]["mean"], "final_coverage": row["final"]["coverage"], "dice": row["dice"] if "dice" in row else None})
        for row in scores["landmarks"]:
            landmark_rows.append({**{key: flat[key] for key in ("dataset", "solver", "rf", "producer", "trial", "split", "sample_id", "scorer")}, "landmark_index": row["landmark_index"], "center_voxel_xyz": row["center_voxel_xyz"], "initial_score": row["initial"]["score"] if row["initial"]["valid"] else None, "final_score": row["final"]["score"] if row["final"]["valid"] else None, "initial_support_fraction": row["initial"]["support_fraction"], "final_support_fraction": row["final"]["support_fraction"], "tre_mm": row["tre_mm"], "initial_tre_mm": row["initial_tre_mm"]})
    summary_rows = []
    for key, group in sorted(grouped.items()):
        raw_quality, quality, bad = quality_values(group, cfg)
        scores = [feature_value(case, cfg.eval.registration_score.analysis.feature) for case in group]
        values, missing = ranking_scores(group, cfg.eval.registration_score.analysis.feature)
        summary = {
            "dataset": key[0], "solver": key[1], "rf": key[2], "scorer": key[3], "producer": key[4],
            "split": cfg.eval.registration_score.analysis.split, "feature": cfg.eval.registration_score.analysis.feature,
            **correlation(scores, quality), **(aucs(values, bad) if bad is not None else {"failure_auroc": None, "failure_average_precision": None}),
            "n_unique_cases": len({case["identity"]["sample_id"] for case in group}),
            "n_patient_components": len(set(patient_components(group))),
            "n_bad": int(bad.sum()) if bad is not None else None,
        }
        summary_rows.append(summary)
        local = {"summary": summary, "threshold_sweep": threshold_sweep(values, missing, bad, raw_quality) if cfg.eval.registration_score.analysis.split == "val" and bad is not None else [], "by_producer_and_trial": [], "local_correlations": {}}
        for producer in sorted({case["identity"]["producer"] for case in group}):
            for trial in sorted({case["identity"]["trial"] for case in group if case["identity"]["producer"] == producer}):
                subset = [case for case in group if case["identity"]["producer"] == producer and case["identity"]["trial"] == trial]
                _, subset_quality, _ = quality_values(subset, cfg)
                local["by_producer_and_trial"].append({"producer": producer, "trial": trial, **correlation([feature_value(case, cfg.eval.registration_score.analysis.feature) for case in subset], subset_quality)})
        for unit, quality_key, sign in (("labels", "dice", 1), ("landmarks", "tre_mm", -1)):
            score_values, quality_list = [], []
            for case in group:
                for row in case["scores"][unit]:
                    if quality_key not in row:
                        continue
                    score_values.append(row["final"]["mean"] if unit == "labels" else row["final"]["score"] if row["final"]["valid"] else None)
                    quality_list.append(sign * row[quality_key])
            local["local_correlations"][unit] = correlation(score_values, np.asarray(quality_list))
        destination = output_dir / "analysis" / cfg.eval.registration_score.analysis.split / "_".join(map(str, key))
        write_json(destination.with_suffix(".json"), local)
        if local["threshold_sweep"]:
            write_csv(destination.with_name(destination.name + "_threshold_sweep.csv"), local["threshold_sweep"], list(local["threshold_sweep"][0]))
    write_csv(output_dir / "analysis" / cfg.eval.registration_score.analysis.split / "summary.csv", summary_rows, list(summary_rows[0]))
    for name, rows in (("cases", case_rows), ("labels", label_rows), ("landmarks", landmark_rows)):
        if rows:
            write_csv(output_dir / "analysis" / cfg.eval.registration_score.analysis.split / f"{name}.csv", rows, list(rows[0]))


def choose_threshold(cases, cfg):
    raw_quality, _, bad = quality_values(cases, cfg)
    assert bad is not None, "set the dataset failure_threshold from validation before fitting score thresholds"
    values, missing = ranking_scores(cases, cfg.eval.registration_score.analysis.feature)
    sweep = threshold_sweep(values, missing, bad, raw_quality)
    assert bad.any() and (~bad).any(), "threshold fitting requires both acceptable and poor validation registrations"
    eligible = [row for row in sweep if row["false_rejection_rate"] <= float(cfg.eval.registration_score.analysis.max_false_rejection_rate)]
    assert eligible, "unsupported good registrations alone exceed the permitted false-rejection rate"
    return max(eligible, key=lambda row: (row["failure_sensitivity"], -row["false_rejection_rate"], -row["threshold"]))


def fit_thresholds(cfg, output_dir):
    """fit frozen thresholds on validation, with patient-grouped out-of-fold checks."""
    assert cfg.eval.registration_score.analysis.split == "val", "never fit thresholds on the test split"
    thresholds_path = output_dir / "validation_thresholds.json"
    assert not thresholds_path.exists(), "frozen thresholds are immutable; use a new Hydra run directory"
    cases = read_cases(cfg)
    grouped = {}
    for case in cases:
        grouped.setdefault(group_key(case), []).append(case)
    artifact = {"schema_version": 1, "split": "val", "feature": cfg.eval.registration_score.analysis.feature, "analysis_config": OmegaConf.to_container(cfg.eval.registration_score.analysis, resolve=True), "groups": []}
    for key, group in sorted(grouped.items()):
        assert cfg.eval.registration_score.analysis.definitions[key[0]].failure_threshold is not None, f"set {key[0]} failure_threshold from validation before fitting score thresholds"
        components = patient_components(group)
        unique = sorted(set(components), key=lambda name: hashlib.sha256(f"{cfg.eval.registration_score.analysis.fold_seed}:{name}".encode()).hexdigest())
        assert len(unique) >= int(cfg.eval.registration_score.analysis.n_folds) >= 2, f"too few patient components for grouped folds: {key}"
        folds = {name: index % int(cfg.eval.registration_score.analysis.n_folds) for index, name in enumerate(unique)}
        cross_validation = []
        for fold in range(int(cfg.eval.registration_score.analysis.n_folds)):
            train = [case for case, component in zip(group, components) if folds[component] != fold]
            test = [case for case, component in zip(group, components) if folds[component] == fold]
            _, _, train_bad = quality_values(train, cfg)
            if not train_bad.any() or train_bad.all():
                cross_validation.append({"fold": fold, "status": "training_partition_has_one_class", "train_subjects": sorted({subject for case in train for subject in case["identity"]["subjects"]}), "held_out_subjects": sorted({subject for case in test for subject in case["identity"]["subjects"]})})
                continue
            fitted = choose_threshold(train, cfg)
            values, missing = ranking_scores(test, cfg.eval.registration_score.analysis.feature)
            _, _, bad = quality_values(test, cfg)
            cross_validation.append({"fold": fold, "status": "evaluated", "threshold": fitted["threshold"], **rejection_counts(missing | (values < fitted["threshold"]), bad), "train_subjects": sorted({subject for case in train for subject in case["identity"]["subjects"]}), "held_out_subjects": sorted({subject for case in test for subject in case["identity"]["subjects"]})})
        scorer = group[0]["scorer"]
        signature = group[0]["identity"]["provenance"][scorer]
        assert all(case["identity"]["provenance"][scorer] == signature for case in group)
        artifact["groups"].append({
            "key": list(key), "operating_point": choose_threshold(group, cfg), "scorer_provenance": signature,
            "validation_records": sorted({case["record_path"] for case in group}),
            "patient_folds": folds, "grouped_cross_validation": cross_validation,
            "definition": OmegaConf.to_container(cfg.eval.registration_score.analysis.definitions[key[0]], resolve=True),
        })
    write_json(thresholds_path, artifact)


def apply_thresholds(cfg, output_dir):
    """apply validation-frozen decisions without refitting or selecting on test."""
    assert cfg.eval.registration_score.analysis.split == "test", "frozen threshold application expects the test split"
    artifact = json.loads(Path(cfg.eval.registration_score.analysis.thresholds_path).read_text())
    assert artifact["split"] == "val" and artifact["feature"] == cfg.eval.registration_score.analysis.feature
    cases = read_cases(cfg)
    groups = {tuple(row["key"]): row for row in artifact["groups"]}
    rows = []
    evaluations = {}
    for case in cases:
        frozen = groups[group_key(case)]
        assert case["identity"]["provenance"][case["scorer"]] == frozen["scorer_provenance"], "test scorer or scoring protocol differs from validation"
        value = feature_value(case, artifact["feature"])
        rejected = value is None or value < frozen["operating_point"]["threshold"]
        definition = frozen["definition"]
        quality = float(case["scores"]["quality"][definition["metric"]])
        sign = 1 if definition["higher_is_better"] else -1
        bad = sign * quality < sign * definition["failure_threshold"]
        evaluations.setdefault(group_key(case), []).append((rejected, bad, quality))
        rows.append({"dataset": case["identity"]["dataset"], "solver": case["identity"]["solver"], "rf": case["identity"]["rf"], "producer": case["identity"]["producer"], "trial": case["identity"]["trial"], "sample_id": case["identity"]["sample_id"], "scorer": case["scorer"], "score": value, "threshold": frozen["operating_point"]["threshold"], "rejected": rejected, "unsupported": value is None, "record_path": case["record_path"]})
    write_csv(output_dir / "analysis/test/frozen_decisions.csv", rows, list(rows[0]))
    summary = []
    for key, values in sorted(evaluations.items()):
        rejected, bad, quality = map(np.asarray, zip(*values))
        rejected, bad = rejected.astype(bool), bad.astype(bool)
        retained = ~rejected
        summary.append({"key": list(key), **rejection_counts(rejected, bad), "retained_mean_quality": float(quality[retained].mean()) if retained.any() else None, "threshold": groups[key]["operating_point"]["threshold"], "definition": groups[key]["definition"]})
    write_json(output_dir / "analysis/test/frozen_summary.json", {"thresholds_path": str(Path(cfg.eval.registration_score.analysis.thresholds_path).resolve()), "groups": summary})
