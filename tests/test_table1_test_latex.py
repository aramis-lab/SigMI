import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

from utils.scripts import generate_table1_test_latex as table_module

from utils.scripts.generate_table1_test_latex import (
    BASE_METRICS, DATASETS, FAMILIES, INFONCE_METRICS, METRICS,
    SIGMI_METRICS, STEMS, TABLE_MEASURES, _cell, _manifest_selections,
    _measure, _semantic_registration, _table, _unique_object,
    _validate_sample_coverage, _verify_artifact_hashes, _verify_rendered_table,
)


def _manifest(tmp_path):
    refresh = {
        f"{dataset}_{family}_{metric}"
        for dataset in DATASETS for family in FAMILIES
        for metric in (SIGMI_METRICS[2], *INFONCE_METRICS)
    } | {f"trusted_ca_{metric}" for metric in BASE_METRICS + SIGMI_METRICS[:2]}
    result = {"schema_version": 1, "repo": str(tmp_path), "reuse": {}, "cells": {}}
    for stem in sorted(STEMS):
        if stem not in refresh:
            result["reuse"][stem] = {"run_dir": str(tmp_path / "old" / stem), "artifact_sha256": {}}
        else:
            replace = stem.startswith("trusted_ca_") and stem.split("_", 2)[2] in BASE_METRICS + SIGMI_METRICS[:2]
            result["cells"][stem] = {
                "stem": stem, "state": "planned", "selected_attempt": None,
                "attempts": [], "replaces": [str(Path("old") / stem)] if replace else [],
            }
    return result


def _verified(manifest, stem, tmp_path):
    run = str(tmp_path / "new" / stem)
    manifest["cells"][stem].update(
        state="verified", selected_attempt=0,
        attempts=[{"number": 0, "state": "verified", "run_dir": run,
                   "verification": {"run_dir": run, "artifact_sha256": {}}}],
    )


def _records():
    completed = {}
    for dataset in DATASETS:
        for family in FAMILIES:
            for index, metric in enumerate(METRICS):
                scores = {
                    measure: ((0.5 + index * 0.01) if measure == "dice" else (20 - index), 0.12)
                    for measure in TABLE_MEASURES[dataset]
                }
                completed[(dataset, family, metric)] = {"scores": scores}
    baseline = {
        (dataset, measure): {"case": 0.4 if measure == "dice" else 5.6}
        for dataset in DATASETS for measure in TABLE_MEASURES[dataset]
    }
    return completed, baseline


def test_manifest_covers_all_144_variants_and_never_falls_back_for_pending_replacements(tmp_path):
    manifest = _manifest(tmp_path)
    selections, pending = _manifest_selections(manifest)
    assert len(STEMS) == 144
    assert len(METRICS) == 12
    assert len(selections) == 88
    assert len(pending) == 56
    assert "trusted_ca_sigmi9_mask07" not in selections
    assert set(selections) | set(pending) == set(STEMS)


def test_complete_manifest_selects_exactly_144_unique_runs(tmp_path):
    manifest = _manifest(tmp_path)
    for stem in manifest["cells"]:
        _verified(manifest, stem, tmp_path)
    selections, pending = _manifest_selections(manifest)
    assert len(selections) == 144
    assert not pending


def test_manifest_rejects_missing_cell(tmp_path):
    manifest = _manifest(tmp_path)
    del manifest["cells"]["trusted_syn_infonce9_mask07"]
    with pytest.raises(AssertionError):
        _manifest_selections(manifest)


def test_manifest_rejects_duplicate_source_path(tmp_path):
    manifest = _manifest(tmp_path)
    first, second = list(manifest["reuse"])[:2]
    manifest["reuse"][second]["run_dir"] = manifest["reuse"][first]["run_dir"]
    with pytest.raises(AssertionError, match="duplicate selected run"):
        _manifest_selections(manifest)


def test_manifest_rejects_ambiguous_verified_attempts(tmp_path):
    manifest = _manifest(tmp_path)
    stem = "trusted_syn_infonce9_mask07"
    _verified(manifest, stem, tmp_path)
    manifest["cells"][stem]["attempts"].append(copy.deepcopy(manifest["cells"][stem]["attempts"][0]))
    with pytest.raises(AssertionError, match="ambiguous verified attempts"):
        _manifest_selections(manifest)


def test_manifest_rejects_stale_replacement_as_selected_source(tmp_path):
    manifest = _manifest(tmp_path)
    stem = "trusted_ca_sigmi9_mask07"
    _verified(manifest, stem, tmp_path)
    stale = str(tmp_path / manifest["cells"][stem]["replaces"][0])
    attempt = manifest["cells"][stem]["attempts"][0]
    attempt["run_dir"] = stale
    attempt["verification"]["run_dir"] = stale
    with pytest.raises(AssertionError, match="stale predecessor"):
        _manifest_selections(manifest)


def test_duplicate_json_keys_fail_instead_of_latest_key_winning():
    with pytest.raises(AssertionError, match="duplicate manifest key"):
        json.loads('{"cell": 1, "cell": 2}', object_pairs_hook=_unique_object)


def test_selected_artifact_hashes_reject_changed_result(tmp_path):
    names = [".hydra/config.yaml", "registration_eval/results.json", "registration_eval/sample_metrics.csv"]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original")
    hashes = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() for name in names}
    _verify_artifact_hashes(tmp_path, hashes)
    (tmp_path / "registration_eval/results.json").write_text("changed")
    with pytest.raises(AssertionError, match="selected artifact changed"):
        _verify_artifact_hashes(tmp_path, hashes)


@pytest.mark.parametrize("problem", ["missing", "extra", "duplicate", "not_computed", "wrong_count"])
def test_scored_sample_validation_rejects_incomplete_or_ambiguous_cases(problem):
    rows = [{"sample_id": "a", "local_metrics_computed": "True"},
            {"sample_id": "b", "local_metrics_computed": "True"}]
    results = {"num_samples": 2, "num_local_metric_samples": 2, "num_skipped_local_metric_samples": 0}
    if problem == "missing":
        rows.pop()
    elif problem == "extra":
        rows.append({"sample_id": "c", "local_metrics_computed": "True"})
    elif problem == "duplicate":
        rows[1]["sample_id"] = "a"
    elif problem == "not_computed":
        rows[1]["local_metrics_computed"] = "False"
    else:
        results["num_samples"] = 1
    with pytest.raises(AssertionError):
        _validate_sample_coverage(rows, results, {"a", "b"}, Path("test"))


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_metric_is_rejected(value):
    with pytest.raises(AssertionError):
        _measure([{"metric": value}], "metric")


def test_paper_cell_units_precision_population_sd_and_highlighting():
    assert _cell((0.81234, 0.03456), "dice") == "$81.23~(3.46)$"
    assert _cell((3.14159, 0.23456), "tre", "best") == "$\\mathbf{3.14}~(0.23)$"
    assert _cell((0.8, 0.1), "dice", "second") == "$\\underline{80.00}~(10.00)$"


def test_full_table_matches_paper_structure_and_includes_every_variant():
    completed, baseline = _records()
    text = _table(completed, baseline)
    assert r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llcccc@{}}" in text
    assert r"\setlength{\tabcolsep}{3pt}" in text
    assert text.count(r"\multirow{12}") == 3
    assert "Incomplete preview" not in text
    assert r"\pm" not in text
    assert r"\resizebox" not in text
    for metric in ("InfoNCE-R9", "InfoNCE-R17", "InfoNCE-R33", "SigMI-R33"):
        assert text.count(metric) == 3
    assert r"\mathbf{9.00}" in text
    assert r"\underline{10.00}" in text
    assert r"\mathbf{61.00}" in text
    assert r"\underline{60.00}" in text


def test_partial_preview_labels_missing_cells_and_suppresses_partial_group_rankings():
    completed, baseline = _records()
    completed = {key: record for key, record in completed.items() if key[2] != INFONCE_METRICS[-1]}
    text = _table(completed, baseline)
    assert "Incomplete preview: 132/144 cells available." in text
    assert text.count(r"\textemdash{}") == 13
    assert r"\mathbf{" not in text
    assert r"\underline{" not in text


def test_semantic_comparison_removes_only_disabled_legacy_stages():
    registration = {
        "solver": {"name": "convex_adam", "grid_spacing": 2, "affine_fit": {"enabled": False}},
        "metric": {"name": "mindssc"}, "data": {}, "dataset": {}, "evaluation": {}, "exports": {},
    }
    normalized = _semantic_registration(registration)
    assert "affine_fit" not in normalized["solver"]
    changed = copy.deepcopy(registration)
    changed["solver"]["grid_spacing"] = 5
    assert _semantic_registration(changed) != normalized
    registration["solver"]["affine_fit"]["enabled"] = True
    with pytest.raises(AssertionError, match="active removed stage"):
        _semantic_registration(registration)


def test_final_mode_refuses_to_write_an_incomplete_table(tmp_path, monkeypatch):
    output = tmp_path / "final.tex"
    monkeypatch.setattr(sys, "argv", [
        "table", "--manifest", str(tmp_path / "manifest.json"),
        "--output", str(output), "--require-complete",
    ])
    monkeypatch.setattr(table_module, "_scan_manifest", lambda repo, manifest: ({}, {}))
    with pytest.raises(AssertionError, match="incomplete Table 1"):
        table_module.main()
    assert not output.exists()


def test_rendered_144_scores_are_checked_against_selected_statistics():
    completed, baseline = _records()
    report = _verify_rendered_table(_table(completed, baseline), completed)
    assert report["validated_score_positions"] == 144
    assert report["validated_score_values"] == 144
    assert report["pending_score_positions"] == 0


def test_rendered_wrong_value_is_rejected():
    completed, baseline = _records()
    text = _table(completed, baseline).replace("$50.00~(12.00)$", "$99.99~(12.00)$", 1)
    with pytest.raises(AssertionError, match="rendered value differs"):
        _verify_rendered_table(text, completed)


def test_rendered_pending_cells_must_stay_empty():
    completed, baseline = _records()
    completed = {key: value for key, value in completed.items() if key[2] != INFONCE_METRICS[-1]}
    text = _table(completed, baseline)
    report = _verify_rendered_table(text, completed)
    assert report["pending_score_positions"] == 12
    text = text.replace(r"\textemdash{}", "$99.99~(12.00)$")
    with pytest.raises(AssertionError, match="pending cell contains a stale score"):
        _verify_rendered_table(text, completed)
