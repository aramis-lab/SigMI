import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn.functional as F

from eval.registration_score.analysis import (
    analyze, apply_thresholds, aucs, choose_threshold, feature_value, fit_thresholds,
    patient_components, threshold_sweep, group_key, correlation,
    quality_values,
)
from eval.registration_score.runner import (
    collect, file_digest, prepare, selected_arm, source_config,
)
from eval.registration_score.clusters import cluster_summary
from eval.registration_score import runner
from eval.registration_score.spatial import (
    centered_patches, dense_scores, landmark_scores, map_summary,
    prepared_pair, window_fraction, warp_volume,
)
from utils.offline_logging import write_json
from discriminator.fully_convolutional import FullyConvolutional3DSigLIP
from eval.metrics.sigmi import SigMIMetric
from eval.metrics.infonce import InfoNCEMetric


class ToyMetric:
    def __init__(self):
        self.model = SimpleNamespace(receptive_field=3)
        self.scale = 2.5

    def _encode_values(self, values, stride):
        assert stride == 1
        mean = F.avg_pool3d(values, self.model.receptive_field, stride=1)
        center = values[:, :, 1:-1, 1:-1, 1:-1]
        return torch.cat((mean, center.square()), dim=1)

    def _similarity(self, first, second):
        return self.scale * (first * second).sum(dim=1, keepdim=True)


def scoring_config():
    return OmegaConf.create({
        "patch_batch_size": 2, "support_tolerance": 1e-5,
        "quantiles": [0.1, 0.5, 0.9],
    })


def case(score, quality, subjects, dataset="abdomen"):
    return {
        "identity": {"dataset": dataset, "subjects": subjects},
        "scores": {"final": {"mean": score}, "quality": {"dice": quality}},
    }


def monoconfig(values):
    root = {"eval": {"registration_score": values}}
    for key in ("device", "project_root"):
        if key in values:
            root[key] = values.pop(key)
    return OmegaConf.create(root)


def analysis_config():
    return monoconfig({"analysis": {
        "split": "val", "feature": "final_mean", "max_false_rejection_rate": 0.0,
        "definitions": {"abdomen": {"metric": "dice", "higher_is_better": True, "failure_threshold": 0.7}},
    }})


def test_dense_whole_image_matches_zero_padded_patches_on_non_cubic_volume():
    generator = torch.Generator().manual_seed(19)
    first = torch.rand((1, 1, 9, 11, 8), generator=generator)
    second = torch.rand(first.shape, generator=generator)
    support = torch.ones_like(first, dtype=torch.bool)
    support[:, :, 4, 5, 3] = False
    labels = np.zeros(first.shape[2:], dtype=np.int16)
    labels[0:8, 1:10, 1:7] = 2
    metric = ToyMetric()
    cfg = scoring_config()
    maps = dense_scores(metric, first, second, support, labels, cfg)
    start = maps["crop_start_xyz"]
    padded_first = F.pad(first, (1,) * 6)
    padded_second = F.pad(second, (1,) * 6)
    for center in ((0, 1, 1), (1, 2, 2), (3, 4, 2), (6, 8, 5), (8, 10, 7)):
        slices = (slice(None), slice(None), *(slice(x, x + 3) for x in center))
        expected = metric._similarity(metric._encode_values(padded_first[slices], 1), metric._encode_values(padded_second[slices], 1)).item()
        index = tuple(np.asarray(center) - start)
        assert maps["score"][index] == pytest.approx(expected, abs=1e-6)
        assert maps["valid"][index]
    assert maps["valid"].all()
    assert np.isfinite(maps["score"]).all()
    assert maps["support_fraction"][0, 1, 1] < 1


def test_integral_support_matches_direct_pooling():
    mask = torch.rand(1, 1, 8, 9, 10, generator=torch.Generator().manual_seed(7)) > 0.2
    assert torch.allclose(window_fraction(mask, 3), F.avg_pool3d(mask.float(), 3, stride=1))


def test_warp_preserves_xyz_axis_and_does_not_clip_out_of_bounds():
    values = torch.arange(6).float()[None, None, :, None, None].expand(1, 1, 6, 7, 8).clone()
    field = torch.zeros(3, 6, 7, 8)
    field[0] = 1
    warped = warp_volume(values, field)
    assert torch.allclose(warped[:, :, :-1], values[:, :, 1:], atol=1e-6)
    assert torch.count_nonzero(warped[:, :, -1]) == 0


def test_landmark_uses_exact_subvoxel_center_not_nearest_dense_score():
    x, y, z = torch.meshgrid(torch.arange(8), torch.arange(9), torch.arange(10), indexing="ij")
    values = (x + 2 * y + 3 * z).float()[None, None]
    centers = torch.tensor([[3.25, 4.5, 5.125], [0.0, 0.0, 0.0]])
    patches = centered_patches(values, centers[:1], 3)
    assert patches[0, 0, 1, 1, 1].item() == pytest.approx(3.25 + 2 * 4.5 + 3 * 5.125)
    metric = ToyMetric()
    rows = landmark_scores(metric, values, values, torch.ones_like(values, dtype=torch.bool), centers, scoring_config())
    expected = metric._similarity(metric._encode_values(patches, 1), metric._encode_values(patches, 1)).item()
    assert rows[0]["score"] == pytest.approx(expected)
    assert rows[0]["valid"]
    assert rows[1]["valid"]
    assert rows[1]["support_fraction"] < 1


def test_invalid_support_keeps_fixed_roi_denominator():
    maps = {"score": np.array([1, 10, np.nan], np.float32), "valid": np.array([True, False, False])}
    result = map_summary(maps, np.ones(3, bool), [0.5])
    assert result["mean"] == 1
    assert result["coverage"] == pytest.approx(1 / 3)
    assert result["roi_count"] == 3
    maps["valid"][:] = False
    assert map_summary(maps, np.ones(3, bool), [0.5])["mean"] is None


def test_normalization_happens_before_warping():
    values = torch.arange(6).float()[None, None, :, None, None].expand(1, 1, 6, 7, 8).clone()
    sample = {"fixed": values, "moving": values + 100, "fixed_mask": torch.ones_like(values, dtype=torch.bool), "moving_mask": torch.ones_like(values, dtype=torch.bool), "fixed_nifti_affine": torch.eye(4), "moving_nifti_affine": torch.eye(4)}
    field = torch.zeros(3, 6, 7, 8)
    field[0] = 2
    fixed, moving, warped, _, support = prepared_pair(sample, field, "cpu", 1e-5)
    assert torch.allclose(fixed, moving)
    assert warped.max().item() == 1
    assert not support[:, :, -2:].any()


def test_connected_subject_pairs_never_split_across_folds():
    cases = [case(1, .8, ["A", "B"]), case(1, .8, ["C", "D"]), case(1, .8, ["B", "C"]), case(1, .8, ["E"])]
    groups = patient_components(cases)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_threshold_handles_ties_and_rejects_missing_scores():
    cases = [case(None, .2, ["a"]), case(1, .3, ["b"]), case(2, .8, ["c"]), case(2, .9, ["d"])]
    selected = choose_threshold(cases, analysis_config())
    assert selected["failure_sensitivity"] == 1
    assert selected["false_rejection_rate"] == 0
    assert 1 < selected["threshold"] <= 2
    assert aucs(np.array([1., 1., 2., 2.]), np.array([True, False, True, False]))["failure_auroc"] == .5


def test_unset_failure_cutoff_still_allows_quality_correlations():
    cfg = analysis_config()
    cfg.eval.registration_score.analysis.definitions.abdomen.failure_threshold = None
    cases = [case(1, .8, ["a"]), case(2, .9, ["b"])]
    raw, quality, bad = quality_values(cases, cfg)
    assert bad is None
    assert np.allclose(raw, [.8, .9])
    with pytest.raises(AssertionError, match="failure_threshold from validation"):
        choose_threshold(cases, cfg)


def test_test_split_cannot_fit_thresholds(tmp_path):
    cfg = analysis_config()
    cfg.eval.registration_score.analysis.split = "test"
    with pytest.raises(AssertionError, match="never fit"):
        fit_thresholds(cfg, tmp_path / "run")


def test_landmark_primary_feature_uses_central_patches():
    record = case(99, .8, ["a"], dataset="resect")
    record["scores"]["final_landmark_mean"] = 2
    assert feature_value(record, "final_mean") == 2


@pytest.mark.parametrize("loss", ["siglip", "infonce"])
def test_real_model_local_score_matches_head_formula_and_direct_patch(loss):
    torch.set_num_threads(1)
    torch.manual_seed(13)
    model = FullyConvolutional3DSigLIP(embedding_dim=4, n_negatives_per_positive=3, siglip_temp_init=2.5, siglip_temp_learnable=False, siglip_bias_init=-2.0, siglip_bias_learnable=False, blocks_per_stage=1, stage_channels=(2, 2, 2, 2), kernel_sizes=(3, 1), loss=loss).eval()
    cfg = OmegaConf.create({"stride": 1, "memory_efficient_stride": 2, "cost_volume": "negative_pmi" if loss == "siglip" else "negative_dot_product", "inference_dtype": "float32"})
    metric = SigMIMetric(cfg, model) if loss == "siglip" else InfoNCEMetric(cfg, model)
    first, second = torch.rand(1, 1, 12, 13, 14), torch.rand(1, 1, 12, 13, 14)
    labels = np.zeros((12, 13, 14), np.int16)
    labels[5:7, 5:8, 5:9] = 1
    maps = dense_scores(metric, first, second, torch.ones_like(first, dtype=torch.bool), labels, scoring_config())
    center = torch.tensor([[5., 6., 7.]])
    with torch.inference_mode():
        a = model.encode(centered_patches(first, center, 9))
        b = model.encode(centered_patches(second, center, 9))
        cosine = (F.normalize(a, dim=1) * F.normalize(b, dim=1)).sum(dim=1).item()
    expected = 2.5 * cosine + (-2.0 + np.log(3) if loss == "siglip" else 0)
    index = tuple(center[0].numpy().astype(int) - maps["crop_start_xyz"])
    assert maps["score"][index] == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("rf", [9, 17, 33])
def test_pipeline_config_composes_score_subtree_for_both_splits(rf, monkeypatch):
    monkeypatch.setenv("SCRATCH", "/tmp")
    OmegaConf.register_new_resolver("oc.eval", eval, replace=True)
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1] / "config")):
        cfg = compose(config_name="pipeline", overrides=["run.name=score_test", f"eval/registration_score=rf{rf}", "eval.registration_score.registration.split=test"])
    resolved = OmegaConf.to_container(cfg, resolve=True)
    score_cfg = resolved["eval"]["registration_score"]
    assert score_cfg["receptive_field"] == rf
    assert score_cfg["analysis"]["split"] == "test"
    assert score_cfg["metrics"]["sigmi"]["name"] == "sigmi"
    assert score_cfg["metrics"]["infonce"]["name"] == "infonce"
    assert "train" in resolved
    assert "output" not in resolved


def test_test_selects_only_validation_winner_and_resets_case_ids(tmp_path):
    paths = []
    for number in range(2):
        path = tmp_path / f"trial_{number}.yaml"
        OmegaConf.save(OmegaConf.create({"device": "cpu", "eval": {"split": "val", "registration": {"dataset": {"split": "val", "sample_ids": ["validation-only"], "n_samples": None}}}}), path)
        paths.append({"number": number, "config_path": str(path), "config_sha256": file_digest(path)})
    plan = {"arms": [{"rf": 9, "selected_trial": 1, "trials": paths}]}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    cfg = monoconfig({"device": "cpu", "receptive_field": 9, "registration": {"plan_path": str(plan_path), "arm_index": 0, "split": "test", "trial_numbers": None, "sample_ids": None}})
    _, _, trials = selected_arm(cfg)
    assert [trial["number"] for trial in trials] == [1]
    source = source_config(cfg, trials[0])
    assert source.eval.registration.dataset.split == "test"
    assert source.eval.registration.dataset.sample_ids is None
    cfg.eval.registration_score.receptive_field = 17
    with pytest.raises(AssertionError, match="matching"):
        selected_arm(cfg)
    assert selected_arm(cfg, require_matching_rf=False)[1]["rf"] == 9


def test_plan_freezes_source_configs_and_generates_rf_specific_commands(tmp_path):
    arm = tmp_path / "arm"
    study = arm / "registration_hpo"
    trial_dir = study / "search/trial_0"
    (trial_dir / "registration_eval").mkdir(parents=True)
    (arm / ".hydra").mkdir()
    source = OmegaConf.create({"eval": {"registration": {"data": {"name": "abdomen"}, "solver": {"name": "convex_adam"}, "dataset": {"split": "val"}}}})
    OmegaConf.save(source, arm / ".hydra/config.yaml")
    OmegaConf.save(OmegaConf.create(["eval/metric@eval.registration.metric=sigmi9_mask07"]), arm / ".hydra/overrides.yaml")
    OmegaConf.save(source, trial_dir / "config.yaml")
    write_json(trial_dir / "registration_eval/results.json", {})
    write_json(study / "study_summary.json", {"n_trials": 1, "selected_trial": {"trial_number": 0}})
    cfg = monoconfig({"project_root": str(tmp_path), "registration": {"plan_path": str(tmp_path / "registration_score_plan.json"), "study_dirs": [str(study)], "discover_table1_presets": False, "dispatch_manifest": None, "script_configs": []}})
    prepare(cfg, tmp_path)
    plan = json.loads(Path(cfg.eval.registration_score.registration.plan_path).read_text())
    assert plan["arms"][0]["rf"] == 9
    assert plan["arms"][0]["trials"][0]["config_sha256"] == file_digest(trial_dir / "config.yaml")
    assert "eval/registration_score=rf9" in (tmp_path / "registration_score_plan.txt").read_text()
    with pytest.raises(AssertionError, match="frozen"):
        prepare(cfg, tmp_path)
    hydra_run = tmp_path / "hydra_run"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "registration_score_eval.py"), "run.name=score_test", "eval.registration_score.mode=prepare", f"project_root={tmp_path}", "eval.registration_score.registration.discover_table1_presets=false", f"eval.registration_score.registration.study_dirs={json.dumps([str(study)])}", f"hydra.run.dir={hydra_run}"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (hydra_run / ".hydra/config.yaml").exists()
    assert (hydra_run / "registration_score_plan.json").exists()
    assert (hydra_run / "registration_score_plan.txt").exists()


def test_clusters_preserve_crop_offset_and_physical_volume():
    scores = np.ones((4, 5, 6), np.float32)
    scores[1:3, 2, 3] = -2
    scores[0, 0, 0] = -3
    valid = np.ones_like(scores, bool)
    valid[0, 0, 0] = False
    maps = {"score": scores, "valid": valid, "labels": np.ones_like(scores, np.int16), "crop_start_xyz": np.array([10, 20, 30]), "affine": np.diag([2., 3., 4., 1.])}
    result = cluster_summary(maps, 0, 1, 0)
    assert len(result["clusters"]) == 1
    cluster = result["clusters"][0]
    assert cluster["volume_mm3"] == pytest.approx(48)
    assert cluster["centroid_voxel_xyz"] == [11.5, 22, 33]
    assert cluster["centroid_world_xyz_mm"] == [23, 66, 132]


class TinyHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.receptive_field = 3
        self.register_buffer("siglip_temp", torch.tensor(2.5))
        self.register_buffer("siglip_bias", torch.tensor(-1.))
        self.register_buffer("pi_train", torch.tensor(0.25))


class WorkflowMetric(ToyMetric):
    def __init__(self, name):
        super().__init__()
        self.model = TinyHead()
        self.name = name


class WorkflowDataset:
    def __init__(self, sample):
        self.sample = sample
        self.rows = [{"sample_id": sample["sample_id"]}]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        self.rows[index]
        return self.sample.copy()


def test_collection_saves_actual_cross_scores_and_resumes_without_registration(tmp_path, monkeypatch):
    checkpoint = tmp_path / "last-1.ckpt"
    checkpoint.write_bytes(b"fake checkpoint identity")
    inputs = []
    for role in ("fixed", "moving"):
        path = tmp_path / f"{role}.nii.gz"
        path.write_bytes(role.encode())
        inputs.append(path)
    values = torch.rand(1, 1, 7, 8, 9, generator=torch.Generator().manual_seed(11))
    labels = torch.zeros_like(values, dtype=torch.int16)
    labels[:, :, 2:5, 2:6, 2:7] = 1
    sample = {"sample_id": "case1", "orig_id": "patient1", "metadata": {}, "fixed": values, "moving": values.clone(), "fixed_mask": torch.ones_like(values, dtype=torch.bool), "moving_mask": torch.ones_like(values, dtype=torch.bool), "fixed_label_map": labels, "moving_label_map": labels.clone(), "fixed_nifti_affine": torch.eye(4, dtype=torch.float64), "moving_nifti_affine": torch.eye(4, dtype=torch.float64), "fixed_path": inputs[0], "moving_path": inputs[1]}
    metric_cfg = {"name": "sigmi", "checkpoint_dir": str(tmp_path), "checkpoint_glob": "last-*.ckpt"}
    source_path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"seed": 42, "device": "cpu", "eval": {"split": "val", "registration": {"data": {"name": "abdomen"}, "dataset": {"split": "val", "sample_ids": None, "n_samples": None}, "evaluation": {"format": "learn2reg_abdomen_mrct_2021"}, "metric": metric_cfg, "solver": {"name": "convex_adam"}, "exports": {"lumir_learn2reg_2025": {"output_dir": "exports/lumir_learn2reg_2025"}}}}}), source_path)
    trial = {"number": 0, "config_path": str(source_path), "config_sha256": file_digest(source_path), "artifact_dir": str(tmp_path / "old_eval")}
    plan_path = tmp_path / "plan.json"
    write_json(plan_path, {"sha256": "plan-identity", "arms": [{"key": "abdomen_ca_sigmi3", "rf": 3, "producer": "sigmi", "selected_trial": 0, "trials": [trial]}]})
    cfg = monoconfig({"device": "cpu", "receptive_field": 3, "registration": {"plan_path": str(plan_path), "arm_index": 0, "split": "val", "trial_numbers": None, "sample_ids": None, "field_source": "rerun", "rerun_seed_policy": "source_seed_per_case", "saved_field_root": None}, "scoring": {**OmegaConf.to_container(scoring_config()), "normalization": "whole_image_minmax_before_warp", "inference_dtype": "float32"}, "metrics": {"sigmi": metric_cfg, "infonce": {**metric_cfg, "name": "infonce"}}})
    calls = []
    def register(**kwargs):
        calls.append(kwargs["sample"]["sample_id"])
        return {"displacement": torch.zeros(3, 7, 8, 9), "history": [{"loss": 1000000.0}]}
    monkeypatch.setattr(runner, "RegistrationDataset", lambda *args: WorkflowDataset(sample))
    monkeypatch.setattr(runner, "build_metric", lambda cfg, model: WorkflowMetric(cfg.name))
    monkeypatch.setattr(runner, "build_solver", lambda *args, **kwargs: SimpleNamespace(register=register))
    monkeypatch.setattr(runner, "seed_everything", lambda source: None)
    monkeypatch.setattr(runner, "evaluate_registration", lambda *args: {"learn2reg_abdomen_mrct_dice": 1.0})
    collect(cfg, tmp_path / "scores")
    path = tmp_path / "scores/val/abdomen_ca_sigmi3/trial_0/cases/case1.json"
    record = json.loads(path.read_text())
    assert set(record["scorers"]) == {"sigmi", "infonce"}
    assert record["field_metadata"]["origin"] == "rerun"
    assert 0 < record["scorers"]["sigmi"]["final"]["mean"] < 10
    assert record["scorers"]["sigmi"]["labels"][0]["dice"] == 1
    with np.load(record["scorers"]["sigmi"]["final_map_path"]) as arrays:
        assert arrays["labels"].shape == (7, 8, 9)
        assert arrays["valid"].all()
    collect(cfg, tmp_path / "scores")
    assert calls == ["case1"]


def test_validation_fit_and_test_application_use_provided_splits(tmp_path):
    config_root = Path(__file__).resolve().parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_root)):
        cfg = compose(config_name="pipeline", overrides=["run.name=score_test", f"project_root={tmp_path}", "eval.registration_score.analysis.max_false_rejection_rate=0.0"])
    plan = {"sha256": "plan", "arms": [{"key": "abdomen_ca_sigmi9", "rf": 9, "producer": "sigmi", "selected_trial": 1, "trials": [{"number": 0}, {"number": 1}]}]}
    cfg.eval.registration_score.registration.plan_path = str(tmp_path / "plan.json")
    cfg.eval.registration_score.analysis.collection_dirs = [str(tmp_path / "collections")]
    write_json(cfg.eval.registration_score.registration.plan_path, plan)
    provenance = {"sigmi": {"checkpoint_sha256": "fixed-head", "temperature": 1}}
    for split, patients, trials in (("val", ["A", "B", "C", "D"], [0, 1]), ("test", ["X", "Y"], [1])):
        write_json((tmp_path / "collections") / "completed" / split / "abdomen_ca_sigmi9.json", {"plan_sha256": "plan", "trials": trials})
        for trial in trials:
            directory = (tmp_path / "collections") / split / "abdomen_ca_sigmi9" / f"trial_{trial}"
            write_json(directory / "collection.json", {"sample_ids": patients, "sample_subset_requested": False})
            for index, patient in enumerate(patients):
                quality = .4 if (index + trial) % 2 else .9
                score = 1. if quality < .7 else 3.
                stats = {"mean": score, "count": 4, "roi_count": 4, "std": 0., "min": score, "max": score, "coverage": 1., "quantiles": {"0.1": score}}
                identity = {"split": split, "plan_sha256": "plan", "dataset": "abdomen", "solver": "convex_adam", "rf": 9, "producer": "sigmi", "trial": trial, "sample_id": patient, "orig_id": patient, "subjects": [patient], "provenance": provenance}
                record = {"identity": identity, "scorers": {"sigmi": {"initial": stats, "final": stats, "quality": {"learn2reg_abdomen_mrct_dice": quality}, "identity_quality": {"learn2reg_abdomen_mrct_dice": .3}, "labels": [], "landmarks": [], "initial_map_path": "initial.npz", "final_map_path": "final.npz"}}}
                write_json(directory / "cases" / f"{patient}.json", record)
    fit_thresholds(cfg, tmp_path / "run")
    cfg.eval.registration_score.analysis.thresholds_path = str(tmp_path / "run/validation_thresholds.json")
    frozen = json.loads(Path(cfg.eval.registration_score.analysis.thresholds_path).read_text())
    assert frozen["groups"][0]["operating_point"]["failure_sensitivity"] == 1
    for fold in frozen["groups"][0]["grouped_cross_validation"]:
        assert not set(fold["train_subjects"]) & set(fold["held_out_subjects"])
    analyze(cfg, tmp_path / "run")
    assert ((tmp_path / "run") / "analysis/val/cases.csv").exists()
    cfg.eval.registration_score.registration.split = "test"
    apply_thresholds(cfg, tmp_path / "run")
    report = json.loads(((tmp_path / "run") / "analysis/test/frozen_summary.json").read_text())
    assert report["groups"][0]["failure_sensitivity"] == 1
    threshold_bytes = Path(cfg.eval.registration_score.analysis.thresholds_path).read_bytes()
    apply_thresholds(cfg, tmp_path / "run")
    assert Path(cfg.eval.registration_score.analysis.thresholds_path).read_bytes() == threshold_bytes
    path = (tmp_path / "collections") / "test/abdomen_ca_sigmi9/trial_1/cases/X.json"
    record = json.loads(path.read_text())
    record["identity"]["subjects"] = ["A"]
    write_json(path, record)
    apply_thresholds(cfg, tmp_path / "run")
    report = json.loads(((tmp_path / "run") / "analysis/test/frozen_summary.json").read_text())
    assert len(report["groups"]) == 1
    assert report["groups"][0]["n"] == 2
    assert report["groups"][0]["failure_sensitivity"] == 1
    assert Path(cfg.eval.registration_score.analysis.thresholds_path).read_bytes() == threshold_bytes


def test_analysis_separates_registration_producers():
    first = {"identity": {"dataset": "abdomen", "solver": "convex_adam", "rf": 9, "producer": "sigmi"}, "scorer": "sigmi"}
    second = {"identity": {**first["identity"], "producer": "infonce"}, "scorer": "sigmi"}
    assert group_key(first) == ("abdomen", "convex_adam", 9, "sigmi", "sigmi")
    assert group_key(first) != group_key(second)


@pytest.mark.parametrize("scores, quality, spearman, pearson", [
    ([1, 2, 3], [1, 2, 3], 1.0, 1.0),
    ([1, 2, 3], [3, 2, 1], -1.0, -1.0),
    ([1, 2, 3], [1, 3, 2], 0.5, 0.5),
    ([1, 1, 2], [1, 2, 3], np.sqrt(3) / 2, np.sqrt(3) / 2),
])
def test_spearman_and_pearson(scores, quality, spearman, pearson):
    result = correlation(scores, np.asarray(quality, dtype=np.float64))
    assert result["rho"] == pytest.approx(spearman)
    assert result["pearson_r"] == pytest.approx(pearson)


def test_nonlinear_monotonic_scores_have_matching_ranks_but_imperfect_pearson():
    result = correlation([1, 2, 3], np.array([1., 4., 100.]))
    assert result["rho"] == pytest.approx(1)
    assert 0 < result["pearson_r"] < 0.9


def test_correlations_exclude_missing_and_report_undefined_constant_scores():
    result = correlation([1, None, 3], np.array([1., 2., 3.]))
    assert result["rho"] == pytest.approx(1)
    assert result["pearson_r"] == pytest.approx(1)
    assert result["n_valid"] == 2 and result["n_missing"] == 1
    constant = correlation([1, 1], np.array([1., 2.]))
    assert constant["rho"] is None and constant["pearson_r"] is None
