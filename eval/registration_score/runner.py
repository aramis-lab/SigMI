import csv
import hashlib
import json
import logging
from pathlib import Path
import re
import shlex
from time import perf_counter
from uuid import uuid4

import numpy as np
import nibabel as nib
from omegaconf import OmegaConf
import torch

from eval.metrics.factory import build_metric
from eval.registration.datasets import RegistrationDataset
from eval.registration.evaluations import evaluate_registration
from eval.registration.exports import _lumir_learn2reg_2025_filename
from eval.registration.evaluations.learn2reg_abdomen_mrct_2021 import _warp_label_map
from eval.registration_score.spatial import (
    annotation_roi, dense_scores, distribution, landmark_scores, map_summary,
    prepared_pair,
)
from eval.registration.solvers.factory import build_solver
from utils.determinism import seed_everything
from utils.offline_logging import write_json


logger = logging.getLogger(__name__)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_arrays(path, arrays):
    """publish a compressed array bundle atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def save_shared_json(path, value):
    """publish cache metadata with a distinct temporary file for each writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def prepare(cfg, output_dir):
    """freeze completed trial identities without changing any experiment artifacts."""
    plan_path = output_dir / "registration_score_plan.json"
    assert not plan_path.exists(), "collection plans are frozen; use a new Hydra run directory"
    root = Path(cfg.project_root)
    sources = {}
    if cfg.eval.registration_score.registration.discover_table1_presets:
        for path in sorted((root / "config/eval/registration/table1").glob("*sigmi*_mask07.yaml")):
            match = re.search(r"^# source: (.*study_summary.json)$", path.read_text(), re.MULTILINE)
            if match:
                sources[path.stem] = root / match.group(1)
    if cfg.eval.registration_score.registration.dispatch_manifest is not None:
        manifest = json.loads(Path(cfg.eval.registration_score.registration.dispatch_manifest).read_text())
        for run in manifest["runs"] + manifest["priority_dev_runs"]:
            for arm in sorted(Path(run["run_dir"]).glob("[0-9]*_*")):
                overrides = arm / ".hydra/overrides.yaml"
                if not overrides.is_file():
                    continue
                match = re.search(r"eval/metric@eval.registration.metric=((?:sigmi|infonce)(?:9|17|33)_mask07)", overrides.read_text())
                if match:
                    sources[f"{run['dataset']}_{run['family']}_{match.group(1)}"] = arm / "registration_hpo/study_summary.json"
    for directory in cfg.eval.registration_score.registration.study_dirs:
        directory = Path(directory)
        overrides = OmegaConf.load(directory.parent / ".hydra/overrides.yaml")
        metric = next(item.split("=", 1)[1] for item in overrides if item.startswith("eval/metric@eval.registration.metric="))
        source = OmegaConf.load(directory.parent / ".hydra/config.yaml")
        sources[f"{source.eval.registration.data.name}_{source.eval.registration.solver.name}_{metric}"] = directory / "study_summary.json"
    assert sources or len(cfg.eval.registration_score.registration.script_configs), "provide HPO study directories, a dispatch manifest, or registration script configs"
    arms = []
    pending = []
    for key, summary_path in sorted(sources.items()):
        if not summary_path.exists():
            pending.append({"key": key, "path": str(summary_path)})
            continue
        summary = json.loads(summary_path.read_text())
        selected = int(summary["selected_trial"]["trial_number"])
        match = re.search(r"(sigmi|infonce)(9|17|33)_mask07$", key)
        assert match, key
        trials = []
        for path in sorted((summary_path.parent / "search").glob("trial_*/config.yaml")):
            if not (path.parent / "registration_eval/results.json").is_file():
                continue
            source = OmegaConf.load(path)
            assert source.eval.registration.dataset.split == "val"
            trials.append({"number": int(path.parent.name.removeprefix("trial_")), "config_path": str(path.resolve()), "config_sha256": file_digest(path), "artifact_dir": str((path.parent / "registration_eval").resolve())})
        assert any(trial["number"] == selected for trial in trials)
        assert len(trials) == int(summary["n_trials"]), f"HPO trial artifacts incomplete: {summary_path}"
        arms.append({"key": key, "rf": int(match.group(2)), "producer": match.group(1), "selected_trial": selected, "trials": trials, "summary_path": str(summary_path.resolve())})
    for entry in cfg.eval.registration_score.registration.script_configs:
        path = Path(entry.config_path)
        source = OmegaConf.load(path)
        assert source.eval.registration.dataset.split == "val"
        arms.append({"key": entry.key, "rf": int(entry.rf), "producer": entry.producer, "selected_trial": 0, "trials": [{"number": 0, "config_path": str(path.resolve()), "config_sha256": file_digest(path), "artifact_dir": str(Path(entry.artifact_dir).resolve())}], "summary_path": None})
    assert len({arm["key"] for arm in arms}) == len(arms)
    plan = {"schema_version": 1, "arms": arms, "pending": pending}
    plan["sha256"] = digest(plan)
    write_json(plan_path, plan)
    logger.info(f"Prepared score plan arms={len(arms)} incomplete_studies={len(pending)} path={plan_path}")
    commands = []
    for rf in (9, 17, 33):
        indices = [str(index) for index, arm in enumerate(arms) if arm["rf"] == rf]
        if indices:
            commands.append(f"pixi run python registration_score_eval.py -m run.name=registration_scores eval/registration_score=rf{rf} eval.registration_score.registration.arm_index={','.join(indices)} eval.registration_score.registration.field_source=rerun eval.registration_score.registration.split=val eval.registration_score.registration.plan_path={shlex.quote(str(plan_path.resolve()))}")
    command_path = plan_path.with_suffix(".txt")
    command_path.write_text("\n\n".join(commands) + "\n")


def selected_arm(cfg, require_matching_rf=True):
    plan = json.loads(Path(cfg.eval.registration_score.registration.plan_path).read_text())
    arm = plan["arms"][int(cfg.eval.registration_score.registration.arm_index)]
    if require_matching_rf:
        assert int(cfg.eval.registration_score.receptive_field) == arm["rf"], "select the matching eval/registration_score group"
    assert cfg.eval.registration_score.registration.split in ("val", "test")
    trials = arm["trials"]
    if cfg.eval.registration_score.registration.split == "test":
        assert cfg.eval.registration_score.registration.trial_numbers is None, "test uses the validation-selected trial only"
        trials = [trial for trial in trials if trial["number"] == arm["selected_trial"]]
    elif cfg.eval.registration_score.registration.trial_numbers is not None:
        numbers = set(int(number) for number in cfg.eval.registration_score.registration.trial_numbers)
        trials = [trial for trial in trials if trial["number"] in numbers]
        assert {trial["number"] for trial in trials} == numbers
    return plan, arm, trials


def source_config(cfg, trial):
    path = Path(trial["config_path"])
    assert file_digest(path) == trial["config_sha256"], f"source trial config changed: {path}"
    source = OmegaConf.load(path)
    source.device = cfg.device
    source.eval.split = cfg.eval.registration_score.registration.split
    source.eval.registration.dataset.split = cfg.eval.registration_score.registration.split
    if cfg.eval.registration_score.registration.split == "test":
        source.eval.registration.dataset.sample_ids = None
        source.eval.registration.dataset.n_samples = None
    if cfg.eval.registration_score.registration.sample_ids is not None:
        source.eval.registration.dataset.sample_ids = cfg.eval.registration_score.registration.sample_ids
        source.eval.registration.dataset.n_samples = None
    assert source.eval.registration.dataset.split == cfg.eval.registration_score.registration.split
    return source


def sample_subjects(sample, dataset):
    """retain both subjects of a brain pair and one patient for other datasets."""
    if dataset == "lumir":
        return sorted({f"lumir:{sample['metadata'][key]}" for key in ("fixed_subject_id", "moving_subject_id")})
    return [f"{dataset}:{sample['orig_id']}"]


def scoring_signature(cfg):
    return {
        "scoring": OmegaConf.to_container(cfg.eval.registration_score.scoring, resolve=True),
        "rf": int(cfg.eval.registration_score.receptive_field),
        "spatial_code_sha256": file_digest(Path(__file__).with_name("spatial.py")),
        "runner_code_sha256": file_digest(Path(__file__)),
    }


def scorer_provenance(cfg, metric_cfg, metric):
    paths = list(Path(metric_cfg.checkpoint_dir).glob(metric_cfg.checkpoint_glob))
    assert len(paths) == 1, "use an unambiguous checkpoint glob"
    model = metric.model
    temperature = float(model.siglip_temp.detach().cpu())
    if metric.name == "sigmi":
        bias = float(model.siglip_bias.detach().cpu())
        prior = float(model.pi_train)
        correction = -float(np.log(prior / (1 - prior)))
    else:
        assert metric.name == "infonce"
        bias, prior, correction = 0.0, None, 0.0
    return {
        **scoring_signature(cfg), "name": metric.name, "checkpoint_path": str(paths[0].resolve()),
        "checkpoint_sha256": file_digest(paths[0]), "temperature": temperature,
        "learned_bias": bias, "training_prior": prior, "prior_correction": correction,
        "score_definition": "temperature * cosine + learned_bias + prior_correction",
        "metric_config": OmegaConf.to_container(metric_cfg, resolve=True),
    }


def estimate(cfg, output_dir):
    """count spatial storage and archived registration time before GPU collection."""
    _, arm, trials = selected_arm(cfg, require_matching_rf=False)
    source = source_config(cfg, trials[0])
    registration = source.eval.registration
    dataset = RegistrationDataset(registration.data, registration.dataset, int(source.seed))
    fields = 0
    maps = 0
    shapes = []
    for sample in dataset:
        voxels = int(np.prod(sample["fixed"].shape[2:]))
        fields += voxels * 3 * 4
        maps += voxels * (4 + 1 + 4 + 2)
        shapes.append({"sample_id": sample["sample_id"], "shape_xyz": list(sample["fixed"].shape[2:])})
    times = []
    for trial in trials:
        path = Path(trial["artifact_dir"]) / "sample_metrics.csv"
        if path.is_file():
            with path.open() as handle:
                times.append(sum(float(row["registration_runtime_seconds"]) for row in csv.DictReader(handle)))
    report = {
        "arm": arm["key"], "split": cfg.eval.registration_score.registration.split, "trials": len(trials), "cases_per_trial": len(dataset),
        "uncompressed_final_field_bytes": fields * len(trials),
        "uncompressed_score_map_bytes": maps * len(cfg.eval.registration_score.metrics) * (len(trials) + 1),
        "archived_validation_registration_seconds": sum(times) if len(times) == len(trials) else None,
        "scoring_runtime_seconds": None,
        "runtime_note": "scoring throughput requires a GPU canary; compression ratio is data-dependent; test case counts differ from validation",
        "shapes": shapes,
    }
    write_json(output_dir / "estimates" / f"{arm['key']}_{cfg.eval.registration_score.registration.split}.json", report)
    logger.info(f"Score collection estimate: {report}")


def final_field(cfg, source, trial, sample, solver, registration_metric, directory, output_dir):
    """reuse canonical saved fields or explicitly rerun into the separate score tree."""
    path = output_dir / "fields" / cfg.eval.registration_score.registration.split / directory / f"{sample['sample_id']}.npz"
    identity = {"source_config_sha256": trial["config_sha256"], "split": cfg.eval.registration_score.registration.split, "sample_id": sample["sample_id"], "inputs": sample["score_inputs"], "affine": sample["fixed_nifti_affine"].tolist(), "seed_policy": cfg.eval.registration_score.registration.rerun_seed_policy}
    identity_path = path.with_suffix(".json")
    input_path = path if cfg.eval.registration_score.registration.saved_field_root is None else Path(cfg.eval.registration_score.registration.saved_field_root) / cfg.eval.registration_score.registration.split / directory / path.name
    if input_path.exists():
        field_metadata = json.loads(input_path.with_suffix(".json").read_text())
        assert field_metadata["identity"] == identity, f"field identity mismatch: {path}"
        with np.load(input_path, allow_pickle=False) as arrays:
            assert np.allclose(arrays["affine"], sample["fixed_nifti_affine"].numpy())
            field = torch.from_numpy(arrays["displacement_xyz"].copy())
        if input_path != path:
            write_json(identity_path, field_metadata)
            save_arrays(path, {"displacement_xyz": field.numpy(), "affine": sample["fixed_nifti_affine"].numpy()})
    else:
        exported = Path(trial["artifact_dir"]) / source.eval.registration.exports.lumir_learn2reg_2025.output_dir
        if cfg.eval.registration_score.registration.split == "val" and source.eval.registration.evaluation.format == "lumir_learn2reg_2025" and (exported / _lumir_learn2reg_2025_filename(sample)).exists():
            image = nib.load(exported / _lumir_learn2reg_2025_filename(sample))
            assert np.allclose(image.affine, sample["fixed_nifti_affine"].numpy())
            field = torch.from_numpy(image.get_fdata(dtype=np.float32)).permute(3, 0, 1, 2).contiguous()
            origin = "archived_lumir_export"
        else:
            assert cfg.eval.registration_score.registration.field_source == "rerun", f"saved field missing: {path}; explicitly select eval.registration_score.registration.field_source=rerun"
            seed_everything(source)
            solution = solver.register(metric=registration_metric, sample=sample, sample_dir=None)
            field = solution["displacement"]
            origin = "rerun"
        field_metadata = {"identity": identity, "origin": origin, "seed_policy": cfg.eval.registration_score.registration.rerun_seed_policy, "seed": int(source.seed), "registration_code": {str(p.relative_to(Path(__file__).parents[2])): file_digest(p) for p in sorted((Path(__file__).parents[2] / "eval/registration").rglob("*.py"))}}
        if origin == "rerun":
            field_metadata["solver_history"] = solution["history"]
        write_json(identity_path, field_metadata)
        save_arrays(path, {"displacement_xyz": field.numpy(), "affine": sample["fixed_nifti_affine"].numpy()})
    assert field.dtype == torch.float32 and field.shape == (3, *sample["fixed"].shape[2:])
    assert torch.isfinite(field).all()
    return field, path, field_metadata


def initial_cache(cfg, sample, dataset, metric, provenance, fixed, moving, support, labels, centers, output_dir):
    """reuse an initial map only when inputs, geometry, annotations, and scorer agree."""
    identity = {
        "inputs": sample["score_inputs"], "scorer": provenance, "affine": sample["fixed_nifti_affine"].tolist(),
        "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
        "support_sha256": hashlib.sha256(support.cpu().numpy().tobytes()).hexdigest(),
        "centers": centers.tolist(), "sample_id": sample["sample_id"], "dataset": dataset,
    }
    path = (output_dir / "initial") / cfg.eval.registration_score.registration.split / f"{digest(identity)}.npz"
    metadata_path = path.with_suffix(".json")
    if path.exists():
        metadata = json.loads(metadata_path.read_text())
        assert metadata["identity"] == identity
        with np.load(path, allow_pickle=False) as arrays:
            maps = {name: arrays[name].copy() for name in arrays.files}
        landmarks = metadata["landmarks"]
    else:
        maps = dense_scores(metric, fixed, moving, support, labels, cfg.eval.registration_score.scoring)
        maps["affine"] = sample["fixed_nifti_affine"].numpy()
        maps["full_shape_xyz"] = np.asarray(labels.shape)
        landmarks = landmark_scores(metric, fixed, moving, support, centers, cfg.eval.registration_score.scoring)
        # include the landmark records inside the atomic bundle; metadata is written first
        save_shared_json(metadata_path, {"identity": identity, "landmarks": landmarks})
        save_arrays(path, maps)
    return path, maps, landmarks


def quality_labels(sample, displacement):
    """compute foreground Dice per fixed label independently of score support."""
    warped = _warp_label_map(sample["moving_label_map"][0, 0].numpy(), displacement.numpy())
    fixed = sample["fixed_label_map"][0, 0].numpy()
    result = {}
    for label in np.unique(fixed[fixed > 0]):
        first, second = fixed == label, warped == label
        result[str(int(label))] = float(2 * (first & second).sum() / (first.sum() + second.sum()))
    return result


def score_record(cfg, initial, final, initial_landmarks, final_landmarks, quality, identity_quality, labels_quality, centers, evaluation_format):
    mask = final["labels"] > 0
    record = {
        "initial": map_summary(initial, mask, cfg.eval.registration_score.scoring.quantiles),
        "final": map_summary(final, mask, cfg.eval.registration_score.scoring.quantiles),
        "quality": quality, "identity_quality": identity_quality,
        "labels": [], "landmarks": [],
    }
    for label in np.unique(final["labels"][mask]):
        label_mask = final["labels"] == label
        label_record = {"label": int(label), "initial": map_summary(initial, label_mask, cfg.eval.registration_score.scoring.quantiles), "final": map_summary(final, label_mask, cfg.eval.registration_score.scoring.quantiles)}
        if evaluation_format != "curious2018":
            label_record["dice"] = labels_quality[str(int(label))]
        record["labels"].append(label_record)
    for state in ("initial", "final"):
        means = [row[state]["mean"] for row in record["labels"]]
        record[f"{state}_macro_mean"] = float(np.mean(means)) if all(value is not None for value in means) else None
    record["mean_change"] = record["final"]["mean"] - record["initial"]["mean"]
    for before, after in zip(initial_landmarks, final_landmarks):
        index = after["landmark_index"]
        if evaluation_format == "curious2018":
            tre = quality["curious2018_tre_detailed_mm"][index]
            initial_tre = identity_quality["curious2018_tre_detailed_mm"][index]
        else:
            assert evaluation_format == "trusted"
            tre, initial_tre = quality["trusted_tre_mm"], identity_quality["trusted_tre_mm"]
        record["landmarks"].append({"landmark_index": index, "center_voxel_xyz": centers[index].tolist(), "initial": before, "final": after, "tre_mm": tre, "initial_tre_mm": initial_tre})
    if evaluation_format == "curious2018":
        for state, landmarks in (("initial", initial_landmarks), ("final", final_landmarks)):
            values = np.asarray([row["score"] for row in landmarks if row["valid"]], dtype=np.float32)
            record[f"{state}_landmark_distribution"] = distribution(values, cfg.eval.registration_score.scoring.quantiles)
            record[f"{state}_landmark_mean"] = record[f"{state}_landmark_distribution"]["mean"]
            record[f"{state}_landmark_coverage"] = len(values) / len(landmarks)
        record["primary"] = {"unit": "landmark_centered_patches", "initial": record["initial_landmark_distribution"], "final": record["final_landmark_distribution"]}
    else:
        record["primary"] = {"unit": "fixed_foreground_voxel_centers", "initial": record["initial"], "final": record["final"]}
    return record


def collect(cfg, output_dir):
    """replay archived registrations into a separate, cross-scored analysis tree."""
    assert cfg.eval.registration_score.scoring.normalization == "whole_image_minmax_before_warp"
    assert cfg.eval.registration_score.registration.field_source in ("saved", "rerun")
    assert cfg.eval.registration_score.registration.rerun_seed_policy == "source_seed_per_case"
    plan, arm, trials = selected_arm(cfg)
    scorers = {name: build_metric(metric_cfg, model=None) for name, metric_cfg in cfg.eval.registration_score.metrics.items()}
    for metric in scorers.values():
        assert metric.model.receptive_field == int(cfg.eval.registration_score.receptive_field)
        metric.inference_dtype = cfg.eval.registration_score.scoring.inference_dtype
        metric.model.to(cfg.device)
    provenance = {name: scorer_provenance(cfg, cfg.eval.registration_score.metrics[name], metric) for name, metric in scorers.items()}
    for trial in trials:
        source = source_config(cfg, trial)
        registration = source.eval.registration
        dataset = RegistrationDataset(registration.data, registration.dataset, int(source.seed))
        seed_everything(source)
        registration_metric = build_metric(registration.metric, model=None)
        producer_paths = list(Path(registration.metric.checkpoint_dir).glob(registration.metric.checkpoint_glob))
        assert len(producer_paths) == 1
        assert file_digest(producer_paths[0]) == provenance[arm["producer"]]["checkpoint_sha256"], "registration producer and scoring checkpoint differ"
        solver = build_solver(registration, cfg.device, model=None)
        directory = f"{arm['key']}/trial_{trial['number']}"
        output = output_dir / cfg.eval.registration_score.registration.split / directory
        output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(source, output / "registration_config.yaml", resolve=True)
        OmegaConf.save(cfg, output / "score_config.yaml", resolve=True)
        for sample in dataset:
            sample["score_inputs"] = {role: {"path": str(sample[f"{role}_path"]), "sha256": file_digest(sample[f"{role}_path"])} for role in ("fixed", "moving")}
            identity = {
                "schema_version": 1, "plan_sha256": plan["sha256"], "dataset": str(registration.data.name),
                "solver": str(registration.solver.name), "rf": int(cfg.eval.registration_score.receptive_field),
                "producer": arm["producer"], "trial": trial["number"], "split": cfg.eval.registration_score.registration.split,
                "sample_id": str(sample["sample_id"]), "orig_id": str(sample["orig_id"]),
                "subjects": sample_subjects(sample, str(registration.data.name)),
                "source_config_path": trial["config_path"], "source_config_sha256": trial["config_sha256"],
                "effective_registration_config_sha256": digest(OmegaConf.to_container(source, resolve=True)),
                "provenance": provenance,
                "inputs": sample["score_inputs"],
            }
            record_path = output / "cases" / f"{sample['sample_id']}.json"
            if record_path.exists():
                saved = json.loads(record_path.read_text())
                assert saved["identity"] == identity, f"stale score record: {record_path}"
                assert Path(saved["field_path"]).exists()
                assert all(Path(scores[key]).exists() for scores in saved["scorers"].values() for key in ("initial_map_path", "final_map_path"))
                continue
            start_time = perf_counter()
            field, field_path, field_metadata = final_field(cfg, source, trial, sample, solver, registration_metric, directory, output_dir)
            quality = evaluate_registration(registration.evaluation.format, sample, field)
            identity_quality = evaluate_registration(registration.evaluation.format, sample, torch.zeros_like(field))
            labels_quality = {} if registration.evaluation.format == "curious2018" else quality_labels(sample, field)
            if labels_quality:
                quality["foreground_macro_dice"] = float(np.mean(list(labels_quality.values())))
                initial_labels_quality = quality_labels(sample, torch.zeros_like(field))
                identity_quality["foreground_macro_dice"] = float(np.mean(list(initial_labels_quality.values())))
            labels, centers = annotation_roi(sample, registration.evaluation.format, int(cfg.eval.registration_score.receptive_field))
            fixed, moving, warped, initial_support, final_support = prepared_pair(sample, field, cfg.device, float(cfg.eval.registration_score.scoring.support_tolerance))
            record = {"identity": identity, "field_path": str(field_path.resolve()), "field_metadata": field_metadata, "sample_metadata": sample["metadata"], "scorers": {}}
            archived_path = Path(trial["artifact_dir"]) / "metrics" / f"{sample['sample_id']}.json"
            record["archived_validation_metrics"] = json.loads(archived_path.read_text()) if cfg.eval.registration_score.registration.split == "val" and archived_path.is_file() else None
            for name, metric in scorers.items():
                initial_path, initial, initial_landmarks = initial_cache(cfg, sample, str(registration.data.name), metric, provenance[name], fixed, moving, initial_support, labels, centers, output_dir)
                final = dense_scores(metric, fixed, warped, final_support, labels, cfg.eval.registration_score.scoring)
                final["affine"] = sample["fixed_nifti_affine"].numpy()
                final["full_shape_xyz"] = np.asarray(labels.shape)
                final_landmarks = landmark_scores(metric, fixed, warped, final_support, centers, cfg.eval.registration_score.scoring)
                final_path = output / "maps" / f"{sample['sample_id']}_{name}.npz"
                save_arrays(final_path, final)
                scores = score_record(cfg, initial, final, initial_landmarks, final_landmarks, quality, identity_quality, labels_quality, centers, registration.evaluation.format)
                scores.update({"initial_map_path": str(initial_path.resolve()), "final_map_path": str(final_path.resolve())})
                record["scorers"][name] = scores
            record["collection_seconds"] = perf_counter() - start_time
            write_json(record_path, record)
            logger.info(f"Collected annotation scores arm={arm['key']} trial={trial['number']} case={sample['sample_id']} seconds={record['collection_seconds']:.2f}")
        write_json(output / "collection.json", {"sample_ids": [str(row["sample_id"]) for row in dataset.rows], "split": cfg.eval.registration_score.registration.split, "trial": trial["number"], "plan_sha256": plan["sha256"], "sample_subset_requested": cfg.eval.registration_score.registration.sample_ids is not None})
        del registration_metric, solver
    write_json(output_dir / "completed" / cfg.eval.registration_score.registration.split / f"{arm['key']}.json", {"plan_sha256": plan["sha256"], "trials": [trial["number"] for trial in trials]})
