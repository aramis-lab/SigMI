import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from eval.registration.evaluations import aggregate_registration_metrics


OUTPUTS_MULTIRUN_DIR = Path("outputs_multirun")
RESULTS_DIR_NAME = "areg_results"
RUN_ID_DISPLAY_CHARS = 10
VISUAL_COMPARISON_SAMPLE_LIMIT = 3
STRATIFIED_DICE_PATTERNS = (
    "_id_dice_mean",
    "_ood_dice_mean",
    "_multimodal_dice_mean",
)
FOLD_METADATA_FILENAME = re.compile(
    r"(?P<source_stem>.+)_fold_(?P<fold_index>\d+)\.json"
)
SOURCE_LABEL_CONFIG_KEYS = [
    "discriminator.architecture",
    "discriminator.embedding_dim",
    "train.data_pipeline.grouping.group_size",
    "train.data_pipeline.spacing.train.mode",
    "train.data_pipeline.patch_size",
    "train.data_pipeline.patching.count",
    "train.data_pipeline.patching.strategy",
    "train.data_pipeline.deformation_augmentation_joint.affine.enabled",
    "train.data_pipeline.deformation_augmentation_joint.non_linear.enabled",
    "train.effective_train_batch_size",
    "train.trainer_kwargs.accumulate_grad_batches",
    "train.trainer_kwargs.max_steps",
    "run.name",
]
REGISTRATION_SETTING_KEYS = [
    "+ablations/registration_benchmark",
    "+ablations/registration_solver",
    "eval.registration.metric.name",
    "eval.registration.solver.name",
    "eval.registration.evaluation.format",
    "eval.registration.data.name",
    "eval.registration.data.metadata.filename",
    "eval.registration.dataset.synthesize_moving_image",
    "eval.registration.dataset.transform_types",
    "eval.registration.dataset.n_samples",
    "eval.split",
]
LEGACY_REGISTRATION_CONFIG_KEYS = {
    "eval.registration.data.registration.output_dir": (
        "eval.registration.data.registration_synthetic.output_dir"
    ),
    "eval.registration.dataset.transform_types": (
        "eval.registration.data.registration_synthetic.transform_types"
    ),
    "eval.registration.dataset.n_samples": (
        "eval.registration.data.registration_synthetic.n_samples"
    ),
}


@dataclass
class RunSelection:
    multirun_dir: Path
    run_dirs: list[Path]
    output_dir: Path


@dataclass
class RegistrationRunAnalysis:
    eval_run_dir: Path
    eval_multirun_name: str
    eval_run_name: str
    source_run_dir: Path | None
    source_multirun_name: str
    source_run_name: str
    label: str
    status: str
    eval_overrides: dict
    eval_config: dict
    source_overrides: dict
    source_config: dict
    summary: dict
    sample_metrics: pd.DataFrame


def _parse_args():
    parser = argparse.ArgumentParser(
        description="analyze local registration eval outputs from hydra runs"
    )
    parser.add_argument(
        "run_ids",
        nargs="+",
        help=(
            "registration eval multirun names, eval run names inside outputs_multirun, "
            "or paths to either"
        ),
    )
    return parser.parse_args()


def _is_hydra_run_dir(path):
    return (
        path.is_dir()
        and (path / ".hydra").is_dir()
        and path.name.split("_", maxsplit=1)[0].isdigit()
    )


def _run_dirs(multirun_dir):
    run_dirs = [
        path for path in multirun_dir.iterdir() if _is_hydra_run_dir(path)
    ]
    return sorted(run_dirs, key=lambda path: int(path.name.split("_", maxsplit=1)[0]))


def _resolve_run_name(run_name):
    matches = [
        multirun_dir / run_name
        for multirun_dir in OUTPUTS_MULTIRUN_DIR.iterdir()
        if (multirun_dir / run_name).exists()
    ]
    assert len(matches) > 0, f"run or multirun directory does not exist: {run_name}"
    assert len(matches) == 1, f"run name is ambiguous across multiruns: {run_name}"
    return matches[0]


def _resolve_input(run_id):
    path = Path(run_id)
    if path.exists():
        resolved_path = path
    elif (OUTPUTS_MULTIRUN_DIR / run_id).exists():
        resolved_path = OUTPUTS_MULTIRUN_DIR / run_id
    else:
        resolved_path = _resolve_run_name(run_id)

    if _is_hydra_run_dir(resolved_path):
        return RunSelection(
            multirun_dir=resolved_path.parent,
            run_dirs=[resolved_path],
            output_dir=resolved_path,
        )

    assert resolved_path.is_dir(), f"input is not a directory: {resolved_path}"
    run_dirs = _run_dirs(resolved_path)
    assert len(run_dirs) > 0, f"no run directories found in {resolved_path}"
    return RunSelection(
        multirun_dir=resolved_path,
        run_dirs=run_dirs,
        output_dir=resolved_path,
    )


def _load_overrides(run_dir):
    overrides_path = run_dir / ".hydra" / "overrides.yaml"
    if not overrides_path.exists():
        return {}

    override_items = OmegaConf.to_container(OmegaConf.load(overrides_path), resolve=False)
    overrides = {}
    for item in override_items:
        key, value = item.split("=", maxsplit=1)
        overrides[key] = value
    return overrides


def _flatten_config(value, prefix=""):
    if isinstance(value, dict):
        items = {}
        for key, child_value in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            items.update(_flatten_config(child_value, child_prefix))
        return items

    if isinstance(value, list):
        return {prefix: repr(value)}

    return {prefix: value}


def _load_config(run_dir):
    config_path = run_dir / ".hydra" / "config.yaml"
    assert config_path.exists(), f"missing hydra config: {config_path}"
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
    return _flatten_config(config)


def _normalize_registration_config(config):
    """map historical synthetic-registration fields when they are present."""
    normalized = dict(config)
    for current_key, legacy_key in LEGACY_REGISTRATION_CONFIG_KEYS.items():
        if current_key not in normalized and legacy_key in normalized:
            normalized[current_key] = normalized[legacy_key]
    return normalized


def _normalize_registration_overrides(overrides):
    """map historical registration overrides to their current analysis keys."""
    normalized = dict(overrides)
    for current_key, legacy_key in LEGACY_REGISTRATION_CONFIG_KEYS.items():
        if legacy_key in normalized:
            assert current_key not in normalized, (
                f"registration overrides contain both schema versions: "
                f"current={current_key}, legacy={legacy_key}"
            )
            normalized[current_key] = normalized.pop(legacy_key)
    return normalized


def _resolve_config_text(value, config):
    resolved = str(value).replace("$\\{", "${").replace("\\}", "}")
    for _ in range(8):
        before = resolved
        for key, replacement in config.items():
            resolved = resolved.replace(f"${{{key}}}", str(replacement))
        if resolved == before:
            break
    assert "${" not in resolved, f"unresolved config interpolation: {resolved}"
    return resolved


def _source_run_dir(eval_run_dir, eval_overrides, eval_config):
    if not eval_config["eval.registration.metric.requires_checkpoint"]:
        return None

    source_path = eval_overrides.get(
        "eval.target.hydra_run_dir", eval_config["eval.target.hydra_run_dir"]
    )
    source_path = _resolve_config_text(source_path, eval_config)
    source_run_dir = Path(source_path)
    assert source_run_dir.exists(), f"source run directory does not exist: {source_run_dir}"
    return source_run_dir


def _read_registration_summary(eval_run_dir):
    results_path = eval_run_dir / "registration_eval" / "results.json"
    if not results_path.exists():
        return "missing registration results", {}

    with results_path.open("r") as f:
        summary = json.load(f)
    if len(summary) == 0:
        return "empty registration results", summary
    return "ok", summary


def _read_sample_metrics(eval_run_dir):
    metrics_path = eval_run_dir / "registration_eval" / "sample_metrics.csv"
    if not metrics_path.exists():
        return pd.DataFrame()

    return pd.read_csv(metrics_path)


def _varying_override_keys(run_overrides):
    keys = sorted({key for overrides in run_overrides for key in overrides})
    varying_keys = []
    for key in keys:
        values = {overrides.get(key, "") for overrides in run_overrides}
        if len(values) > 1:
            varying_keys.append(key)
    return varying_keys


def _varying_config_label_keys(run_configs):
    varying_keys = []
    for key in SOURCE_LABEL_CONFIG_KEYS:
        values = {config.get(key, "") for config in run_configs}
        if len(values) > 1:
            varying_keys.append(key)
    return varying_keys


def _short_key_names(keys):
    split_keys = {key: key.split(".") for key in keys}
    short_names = {}
    for key, parts in split_keys.items():
        for n_parts in range(1, len(parts) + 1):
            candidate = ".".join(parts[-n_parts:])
            matching_keys = [
                other_key
                for other_key, other_parts in split_keys.items()
                if ".".join(other_parts[-n_parts:]) == candidate
            ]
            if len(matching_keys) == 1:
                short_names[key] = candidate
                break
    return short_names


def _short_run_id(run_name):
    if len(run_name) <= RUN_ID_DISPLAY_CHARS:
        return run_name
    return f"{run_name[:RUN_ID_DISPLAY_CHARS]}..."


def _short_multirun_name(run_name):
    parts = run_name.rsplit("_", maxsplit=2)
    if len(parts) == 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return f"{parts[-2]}_{parts[-1]}"
    return _short_run_id(run_name)


def _source_label(
    source_run_dir,
    overrides,
    config,
    varying_key_names,
    shared_source_fallback,
):
    parts = [
        f"{short_key}={overrides[key] if key in overrides else config[key]}"
        for key, short_key in varying_key_names.items()
        if key in overrides or key in config
    ]
    if len(parts) == 0:
        if shared_source_fallback != "":
            return shared_source_fallback
        return _short_run_id(source_run_dir.name)
    return ", ".join(parts)


def _baseline_label(eval_overrides, eval_config):
    benchmark = eval_overrides.get("+ablations/registration_benchmark", "")
    if benchmark != "":
        return benchmark
    return (
        f"metric={eval_config['eval.registration.metric.name']}, "
        f"solver={eval_config['eval.registration.solver.name']}"
    )


def _deduplicate_labels(labels, source_run_dirs, eval_run_dirs):
    label_counts = pd.Series(labels).value_counts()
    deduplicated = []
    for label, source_run_dir, eval_run_dir in zip(
        labels, source_run_dirs, eval_run_dirs, strict=True
    ):
        if label_counts[label] == 1:
            deduplicated.append(label)
            continue
        multirun_name = (
            _short_multirun_name(source_run_dir.parent.name)
            if source_run_dir is not None
            else _short_multirun_name(eval_run_dir.parent.name)
        )
        deduplicated.append(f"{label} ({multirun_name})")
    return deduplicated


def _registration_setting(eval_overrides, eval_config):
    row = {}
    for key in REGISTRATION_SETTING_KEYS:
        row[key] = eval_overrides.get(key, eval_config.get(key, ""))
    row["eval.target.run_id"] = eval_overrides.get(
        "eval.target.run_id", eval_config["eval.target.run_id"]
    )
    return row


def _setting_name(eval_overrides, eval_config):
    solver_override = eval_overrides.get("+ablations/registration_solver", "")
    solver = (
        solver_override
        if solver_override != ""
        else eval_config["eval.registration.solver.name"]
    )
    metric = eval_config["eval.registration.metric.name"]
    evaluation_format = eval_config["eval.registration.evaluation.format"]
    data_name = eval_config["eval.registration.data.name"]
    transform_types = eval_overrides.get(
        "eval.registration.dataset.transform_types",
        eval_config["eval.registration.dataset.transform_types"],
    )
    n_samples = eval_overrides.get(
        "eval.registration.dataset.n_samples",
        eval_config["eval.registration.dataset.n_samples"],
    )
    return (
        f"metric={metric}, solver={solver}, format={evaluation_format}, "
        f"data={data_name}, transforms={transform_types}, n={n_samples}"
    )


def _analyze_runs(eval_run_dirs):
    eval_overrides = [
        _normalize_registration_overrides(_load_overrides(eval_run_dir))
        for eval_run_dir in eval_run_dirs
    ]
    eval_configs = [
        _normalize_registration_config(_load_config(eval_run_dir))
        for eval_run_dir in eval_run_dirs
    ]
    source_run_dirs = [
        _source_run_dir(eval_run_dir, overrides, config)
        for eval_run_dir, overrides, config in zip(
            eval_run_dirs, eval_overrides, eval_configs, strict=True
        )
    ]
    source_configs = [
        _load_config(source_run_dir) if source_run_dir is not None else {}
        for source_run_dir in source_run_dirs
    ]
    source_overrides = [
        _load_overrides(source_run_dir) if source_run_dir is not None else {}
        for source_run_dir in source_run_dirs
    ]
    checkpoint_configs = [
        config
        for config, source_run_dir in zip(source_configs, source_run_dirs, strict=True)
        if source_run_dir is not None
    ]
    checkpoint_overrides = [
        overrides
        for overrides, source_run_dir in zip(
            source_overrides, source_run_dirs, strict=True
        )
        if source_run_dir is not None
    ]
    varying_keys = sorted(
        set(_varying_override_keys(checkpoint_overrides))
        | set(_varying_config_label_keys(checkpoint_configs))
    )
    varying_key_names = _short_key_names(varying_keys)
    checkpoint_source_dirs = {
        source_run_dir
        for source_run_dir in source_run_dirs
        if source_run_dir is not None
    }
    checkpoint_source_is_shared = len(checkpoint_source_dirs) == 1
    labels = []
    for source_run_dir, overrides, config, eval_override, eval_config in zip(
        source_run_dirs,
        source_overrides,
        source_configs,
        eval_overrides,
        eval_configs,
        strict=True,
    ):
        if source_run_dir is None:
            labels.append(_baseline_label(eval_override, eval_config))
        else:
            labels.append(
                _source_label(
                    source_run_dir,
                    overrides,
                    config,
                    varying_key_names,
                    shared_source_fallback=(
                        _baseline_label(eval_override, eval_config)
                        if checkpoint_source_is_shared
                        else ""
                    ),
                )
            )
    labels = _deduplicate_labels(labels, source_run_dirs, eval_run_dirs)

    analyses = []
    for (
        eval_run_dir,
        source_run_dir,
        eval_override,
        eval_config,
        overrides,
        config,
        label,
    ) in zip(
        eval_run_dirs,
        source_run_dirs,
        eval_overrides,
        eval_configs,
        source_overrides,
        source_configs,
        labels,
        strict=True,
    ):
        status, summary = _read_registration_summary(eval_run_dir)
        sample_metrics = _read_sample_metrics(eval_run_dir)
        analyses.append(
            RegistrationRunAnalysis(
                eval_run_dir=eval_run_dir,
                eval_multirun_name=eval_run_dir.parent.name,
                eval_run_name=eval_run_dir.name,
                source_run_dir=source_run_dir,
                source_multirun_name=source_run_dir.parent.name
                if source_run_dir is not None
                else "",
                source_run_name=source_run_dir.name if source_run_dir is not None else "",
                label=label,
                status=status,
                eval_overrides=eval_override,
                eval_config=eval_config,
                source_overrides=overrides,
                source_config=config,
                summary=summary,
                sample_metrics=sample_metrics,
            )
        )
    return analyses


def _summary_metrics(summary):
    """retain every scalar registration summary emitted by an evaluator."""
    scalar_metrics = {
        key: value
        for key, value in summary.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }
    return {
        key: scalar_metrics[key]
        for key in sorted(scalar_metrics, key=_metric_sort_key)
    }


def _sample_stats(sample_metrics):
    if len(sample_metrics) == 0:
        return {}

    stats = {}
    for column in sample_metrics.columns:
        if pd.api.types.is_numeric_dtype(sample_metrics[column]) and not pd.api.types.is_bool_dtype(
            sample_metrics[column]
        ):
            stats[f"{column}_std"] = float(sample_metrics[column].std(ddof=0))
    if "n_landmarks" in sample_metrics.columns:
        stats["mean_n_landmarks"] = float(sample_metrics["n_landmarks"].mean())
    if "final_loss" in sample_metrics.columns:
        stats["final_loss_mean"] = float(sample_metrics["final_loss"].mean())
        stats["final_loss_std"] = float(sample_metrics["final_loss"].std(ddof=0))
    if "registration_runtime_seconds" in sample_metrics.columns:
        stats["registration_runtime_seconds_std"] = float(
            sample_metrics["registration_runtime_seconds"].std(ddof=0)
        )
    if "mean_original_resolution_patch_count" in sample_metrics.columns:
        stats["mean_original_resolution_patch_count_std"] = float(
            sample_metrics["mean_original_resolution_patch_count"].std(ddof=0)
        )
    return stats


def _fold_identity(analysis):
    filename = analysis.eval_config.get(
        "eval.registration.data.metadata.filename",
        "",
    )
    match = FOLD_METADATA_FILENAME.fullmatch(str(filename))
    if match is None:
        return None
    return (
        f"{match.group('source_stem')}.json",
        int(match.group("fold_index")),
    )


def _fold_group_key(analysis, source_filename):
    dataset_split = analysis.eval_overrides.get(
        "eval.registration.dataset.split",
        analysis.eval_config.get("eval.registration.dataset.split", ""),
    )
    return (
        analysis.eval_multirun_name,
        analysis.label,
        analysis.source_multirun_name,
        analysis.source_run_name,
        _setting_name(analysis.eval_overrides, analysis.eval_config),
        source_filename,
        dataset_split,
        analysis.eval_config.get("seed", ""),
    )


def _sample_metric_rows(sample_metrics):
    return [
        {
            key: value
            for key, value in row.items()
            if not pd.isna(value)
        }
        for row in sample_metrics.to_dict("records")
    ]


def _pooled_fold_summary(analyses):
    assert all(analysis.status == "ok" for analysis in analyses)
    assert all(len(analysis.sample_metrics) > 0 for analysis in analyses)
    evaluation_formats = {
        analysis.eval_config["eval.registration.evaluation.format"]
        for analysis in analyses
    }
    assert len(evaluation_formats) == 1

    rows = [
        row
        for analysis in analyses
        for row in _sample_metric_rows(analysis.sample_metrics)
    ]
    evaluated_rows = [row for row in rows if row["local_metrics_computed"]]
    runtimes = [row["registration_runtime_seconds"] for row in rows]
    patch_counts = [
        row["mean_original_resolution_patch_count"] for row in rows
    ]
    summary = {
        "num_sample_evaluations": len(rows),
        "num_unique_samples": len({str(row["sample_id"]) for row in rows}),
        "num_local_metric_samples": len(evaluated_rows),
        "num_skipped_local_metric_samples": len(rows) - len(evaluated_rows),
        "registration_runtime_mean_seconds": float(pd.Series(runtimes).mean()),
        "registration_runtime_median_seconds": float(
            pd.Series(runtimes).median()
        ),
        "registration_runtime_total_seconds": float(sum(runtimes)),
        "macro_mean_original_resolution_patch_count": float(
            pd.Series(patch_counts).mean()
        ),
    }
    if len(evaluated_rows) > 0:
        summary.update(
            aggregate_registration_metrics(
                evaluation_format=evaluation_formats.pop(),
                rows=evaluated_rows,
            )
        )
    return summary


def _fold_aggregate_rows(analyses):
    grouped = {}
    for analysis in analyses:
        fold_identity = _fold_identity(analysis)
        if fold_identity is None or analysis.status != "ok":
            continue
        source_filename, fold_index = fold_identity
        key = _fold_group_key(analysis, source_filename)
        grouped.setdefault(key, []).append((fold_index, analysis))

    rows = []
    for key, fold_analyses in sorted(grouped.items()):
        if len(fold_analyses) < 2:
            continue
        fold_analyses.sort(key=lambda item: item[0])
        fold_indices = [fold_index for fold_index, _ in fold_analyses]
        assert len(fold_indices) == len(set(fold_indices))
        assert fold_indices == list(range(fold_indices[-1] + 1))
        analyses_for_group = [analysis for _, analysis in fold_analyses]
        first = analyses_for_group[0]
        row = {
            "eval_multirun": _short_multirun_name(first.eval_multirun_name),
            "label": first.label,
            "source_multirun": _short_multirun_name(
                first.source_multirun_name
            ),
            "source_run": _short_run_id(first.source_run_name),
            "registration_setting": _setting_name(
                first.eval_overrides,
                first.eval_config,
            ),
            "source_metadata_filename": key[5],
            "dataset_split": key[6],
            "folds": ",".join(str(index) for index in fold_indices),
            "num_folds": len(fold_indices),
        }
        row.update(_pooled_fold_summary(analyses_for_group))
        rows.append(row)
    return rows


def _combined_summary_rows(analyses):
    rows = []
    for analysis in analyses:
        row = {
            "eval_multirun": _short_multirun_name(analysis.eval_multirun_name),
            "eval_run": _short_run_id(analysis.eval_run_name),
            "source_multirun": _short_multirun_name(analysis.source_multirun_name)
            if analysis.source_multirun_name != ""
            else "",
            "source_run": _short_run_id(analysis.source_run_name)
            if analysis.source_run_name != ""
            else "",
            "label": analysis.label,
            "registration_setting": _setting_name(
                analysis.eval_overrides, analysis.eval_config
            ),
            "status": analysis.status,
        }
        row.update(_registration_setting(analysis.eval_overrides, analysis.eval_config))
        if analysis.status == "ok":
            row.update(_summary_metrics(analysis.summary))
            row.update(_sample_stats(analysis.sample_metrics))
        rows.append(row)
    return rows


def _format_markdown_value(value):
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.5f}"
    return str(value).replace("$", r"\$")


def _format_markdown_image(path, report_dir):
    image_path = path.resolve().relative_to(report_dir.resolve(), walk_up=True)
    return f'<img src="{image_path.as_posix()}" width="320">'


def _format_metric_value(value, bold):
    formatted = _format_markdown_value(value)
    if bold and formatted != "":
        return f"**{formatted}**"
    return formatted


def _format_metric_with_std(value, std_value, bold):
    value_text = _format_metric_value(value, bold=bold)
    if std_value == "" or pd.isna(std_value):
        return value_text
    return f"{value_text} +/- {_format_markdown_value(std_value)}"


def _markdown_table(df):
    display_df = df.copy()
    display_df = display_df.map(_format_markdown_value)
    return display_df.to_markdown(index=False)


def _comparison_metric_columns(analyses):
    """select scalar evaluator outputs that describe registration quality."""
    excluded = {
        "num_samples",
        "registration_runtime_mean_seconds",
        "registration_runtime_median_seconds",
        "registration_runtime_total_seconds",
        "macro_mean_original_resolution_patch_count",
    }
    metric_columns = set()
    for analysis in analyses:
        if analysis.status != "ok":
            continue
        for key, value in _summary_metrics(analysis.summary).items():
            if key in excluded or key.startswith("num_") or key.endswith("_num_samples"):
                continue
            if key.endswith("_std"):
                continue
            metric_columns.add(key)
    return sorted(metric_columns, key=_metric_sort_key)


def _metric_sort_key(metric):
    """put the paper-facing mean accuracy metrics before diagnostics."""
    if "initial" in metric:
        return 5, metric
    if "tre_mean" in metric:
        return 0, metric
    if "dice_mean" in metric and not any(
        pattern in metric for pattern in STRATIFIED_DICE_PATTERNS
    ):
        return 1, metric
    if "_mean" in metric and ("hd95" in metric or "hausdorff" in metric):
        return 2, metric
    if any(pattern in metric for pattern in STRATIFIED_DICE_PATTERNS):
        return 3, metric
    return 4, metric


def _higher_is_better(metric):
    return "dice" in metric or "improvement" in metric


def _metric_std(metric, summary_metrics, sample_stats):
    summary_std_key = f"{metric}_std"
    if summary_std_key in summary_metrics:
        return summary_metrics[summary_std_key]
    if metric.endswith("_mean"):
        sample_std_key = f"{metric.removesuffix('_mean')}_std"
        if sample_std_key in summary_metrics:
            return summary_metrics[sample_std_key]
        if sample_std_key in sample_stats:
            return sample_stats[sample_std_key]
    return sample_stats.get(summary_std_key, "")


def _comparison_table(analyses):
    metric_columns = _comparison_metric_columns(analyses)
    rows = []
    for analysis in analyses:
        row = {"label": analysis.label}
        if analysis.status == "ok":
            metrics = _summary_metrics(analysis.summary)
            sample_stats = _sample_stats(analysis.sample_metrics)
            row["num_samples"] = metrics.get("num_samples", "")
            for metric in metric_columns:
                row[metric] = metrics.get(metric, "")
                row[f"{metric}_display_std"] = _metric_std(
                    metric, metrics, sample_stats
                )
            row["final_loss_mean"] = sample_stats.get("final_loss_mean", "")
            row["final_loss_std"] = sample_stats.get("final_loss_std", "")
            row["registration_runtime_mean_seconds"] = metrics.get(
                "registration_runtime_mean_seconds", ""
            )
            row["registration_runtime_seconds_std"] = sample_stats.get(
                "registration_runtime_seconds_std", ""
            )
            row["registration_runtime_median_seconds"] = metrics.get(
                "registration_runtime_median_seconds", ""
            )
            row["registration_runtime_total_seconds"] = metrics.get(
                "registration_runtime_total_seconds", ""
            )
            row["macro_mean_original_resolution_patch_count"] = metrics.get(
                "macro_mean_original_resolution_patch_count", ""
            )
            row["mean_original_resolution_patch_count_std"] = sample_stats.get(
                "mean_original_resolution_patch_count_std", ""
            )
        row["source_multirun"] = _short_multirun_name(analysis.source_multirun_name)
        row["source_run"] = _short_run_id(analysis.source_run_name)
        row["registration_setting"] = _setting_name(
            analysis.eval_overrides, analysis.eval_config
        )
        row["status"] = analysis.status
        rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return "No registration eval runs found."

    best_values = {}
    for column in metric_columns:
        if "initial" in column:
            continue
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(values) == 0:
            continue
        if _higher_is_better(column):
            best_values[column] = values.max()
        else:
            best_values[column] = values.min()

    display_rows = []
    for row in df.to_dict("records"):
        display_row = {
            "label": _format_markdown_value(row.get("label", "")),
        }
        for column in metric_columns:
            value = row.get(column, "")
            numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            bold = (
                column in best_values
                and not pd.isna(numeric_value)
                and numeric_value == best_values[column]
            )
            display_row[column] = _format_metric_with_std(
                value=value,
                std_value=row.get(f"{column}_display_std", ""),
                bold=bold,
            )
        display_row["num_samples"] = _format_markdown_value(
            row.get("num_samples", "")
        )
        display_row["mean_n_landmarks"] = _format_markdown_value(
            row.get("mean_n_landmarks", "")
        )
        display_row["final_loss"] = _format_metric_with_std(
            value=row.get("final_loss_mean", ""),
            std_value=row.get("final_loss_std", ""),
            bold=False,
        )
        display_row["runtime_mean_seconds"] = _format_metric_with_std(
            value=row.get("registration_runtime_mean_seconds", ""),
            std_value=row.get("registration_runtime_seconds_std", ""),
            bold=False,
        )
        display_row["runtime_median_seconds"] = _format_markdown_value(
            row.get("registration_runtime_median_seconds", "")
        )
        display_row["runtime_total_seconds"] = _format_markdown_value(
            row.get("registration_runtime_total_seconds", "")
        )
        display_row["macro_mean_original_resolution_patch_count"] = (
            _format_metric_with_std(
                value=row.get("macro_mean_original_resolution_patch_count", ""),
                std_value=row.get(
                    "mean_original_resolution_patch_count_std", ""
                ),
                bold=False,
            )
        )
        for column in ["source_multirun", "source_run", "registration_setting", "status"]:
            display_row[column] = _format_markdown_value(row.get(column, ""))
        display_rows.append(display_row)
    return pd.DataFrame(display_rows).to_markdown(index=False)


def _setting_comparison_sections(analyses):
    setting_names = sorted(
        {_setting_name(analysis.eval_overrides, analysis.eval_config) for analysis in analyses}
    )
    sections = []
    for setting_name in setting_names:
        setting_analyses = [
            analysis
            for analysis in analyses
            if _setting_name(analysis.eval_overrides, analysis.eval_config) == setting_name
        ]
        sections.extend(
            [
                f"### {setting_name}",
                "",
                _comparison_table(setting_analyses),
                "",
            ]
        )
    return sections


def _visual_sample_ids(analyses):
    sample_ids = []
    for analysis in analyses:
        if len(analysis.sample_metrics) == 0:
            continue
        for row in analysis.sample_metrics.to_dict("records"):
            sample_id = str(row["sample_id"])
            if sample_id not in sample_ids:
                sample_ids.append(sample_id)
    return sample_ids


def _visual_sample_metric_text(analysis, sample_id):
    if "sample_id" not in analysis.sample_metrics.columns:
        return ""
    sample_rows = analysis.sample_metrics[
        analysis.sample_metrics["sample_id"].astype(str) == sample_id
    ]
    if len(sample_rows) == 0:
        return ""
    row = sample_rows.iloc[0]
    excluded = {
        "registration_runtime_seconds",
        "final_loss",
        "mean_original_resolution_patch_count",
        "local_metrics_computed",
    }
    metrics = [
        f"{column}={_format_markdown_value(row[column])}"
        for column in row.index
        if column not in excluded
        and pd.api.types.is_number(row[column])
        and not isinstance(row[column], bool)
    ]
    return "<br>".join(metrics)


def _sample_visualization_rows(analyses, report_dir):
    sample_ids = _visual_sample_ids(analyses)
    rows = []
    for sample_id in sample_ids:
        row = {"sample_id": sample_id}
        n_images = 0
        for analysis in analyses:
            image_path = (
                analysis.eval_run_dir
                / "registration_eval"
                / "visualizations"
                / sample_id
                / "registration_slices.png"
            )
            if image_path.exists():
                row[analysis.label] = (
                    f"{_format_markdown_image(image_path, report_dir)}<br>"
                    f"{_visual_sample_metric_text(analysis, sample_id)}"
                )
                n_images += 1
            else:
                row[analysis.label] = ""
        if n_images >= 2:
            rows.append(row)
    return rows[:VISUAL_COMPARISON_SAMPLE_LIMIT]


def _visual_comparison_table(analyses, report_dir):
    rows = _sample_visualization_rows(analyses, report_dir)
    if len(rows) == 0:
        return "No shared registration slice visualizations found for this setting."
    return pd.DataFrame(rows).to_markdown(index=False)


def _visual_comparison_sections(analyses, report_dir):
    setting_names = sorted({
        _setting_name(analysis.eval_overrides, analysis.eval_config)
        for analysis in analyses
    })
    sections = [
        "### All Runs",
        "",
        _visual_comparison_table(analyses, report_dir),
        "",
    ]
    for setting_name in setting_names:
        setting_analyses = [
            analysis
            for analysis in analyses
            if _setting_name(analysis.eval_overrides, analysis.eval_config) == setting_name
        ]
        sections.extend(
            [
                f"### {setting_name}",
                "",
                _visual_comparison_table(setting_analyses, report_dir),
                "",
            ]
        )
    return sections


def _registration_settings_table(analyses):
    rows = []
    for analysis in analyses:
        row = {
            "label": analysis.label,
            "eval_multirun": _short_multirun_name(analysis.eval_multirun_name),
            "eval_run": _short_run_id(analysis.eval_run_name),
        }
        row.update(_registration_setting(analysis.eval_overrides, analysis.eval_config))
        rows.append(row)
    return _markdown_table(pd.DataFrame(rows))


def _selection_report_line(selection, labels_by_eval_run_dir):
    if len(selection.run_dirs) == 1:
        run_dir = selection.run_dirs[0]
        label = labels_by_eval_run_dir[run_dir]
        return f"- `{label}`: `{run_dir}`"
    multirun_name = _short_multirun_name(selection.multirun_dir.name)
    return f"- `{multirun_name}`: `{selection.multirun_dir}`"


def _write_report(
    output_dir,
    selections,
    analyses,
    combined_summary_df,
    fold_aggregate_df,
):
    report_path = output_dir / RESULTS_DIR_NAME / "report.md"
    report_dir = report_path.parent
    missing = combined_summary_df[combined_summary_df["status"] != "ok"]
    labels_by_eval_run_dir = {
        analysis.eval_run_dir: analysis.label for analysis in analyses
    }
    input_lines = [
        _selection_report_line(selection, labels_by_eval_run_dir)
        for selection in selections
    ]

    sections = [
        f"# {_short_multirun_name(output_dir.name)} registration report",
        "",
        f"- output directory: `{output_dir}`",
        f"- eval run dirs found: {len(analyses)}",
        f"- incomplete or missing registration summaries: {len(missing)}",
        f"- generated in: `{output_dir / RESULTS_DIR_NAME}`",
        "",
        "## Inputs",
        "",
        *input_lines,
        "",
        "## Registration Comparison",
        "",
        _comparison_table(analyses),
        "",
        "## Per-Setting Comparisons",
        "",
        *_setting_comparison_sections(analyses),
        "## Visual Comparisons",
        "",
        *_visual_comparison_sections(analyses, report_dir),
        "## Registration Settings",
        "",
        _registration_settings_table(analyses),
        "",
        "## Cross-Fold Aggregate",
        "",
        (
            "Metrics are pooled over fold test sample evaluations. Repeated "
            "sample IDs are retained because each occurrence uses a different "
            "fold-selected hyperparameter set."
        ),
        "",
        (
            _markdown_table(fold_aggregate_df)
            if len(fold_aggregate_df) > 0
            else "No multi-fold groups found."
        ),
        "",
        "## Combined Summary",
        "",
        _markdown_table(combined_summary_df),
        "",
        "## Individual Run Summaries",
        "",
    ]
    for analysis in analyses:
        sections.extend(
            [
                f"### {analysis.label}",
                "",
                f"- eval run: `{analysis.eval_run_dir}`",
                f"- source run: `{analysis.source_run_dir}`",
                "",
            ]
        )
        if analysis.status == "ok":
            summary_row = _summary_metrics(analysis.summary)
            summary_row.update(_sample_stats(analysis.sample_metrics))
            summary_df = pd.DataFrame([summary_row])
            sections.append(_markdown_table(summary_df))
        else:
            sections.append(analysis.status)
        sections.append("")

    sections.extend(
        [
            "## CSV Exports",
            "",
            "- [combined_summary.csv](combined_summary.csv)",
            "- [fold_aggregate.csv](fold_aggregate.csv)",
            "",
        ]
    )
    report_path.write_text("\n".join(sections))


def main():
    args = _parse_args()
    selections = [_resolve_input(run_id) for run_id in args.run_ids]

    output_dir = selections[0].output_dir
    results_dir = output_dir / RESULTS_DIR_NAME
    results_dir.mkdir(exist_ok=True)

    eval_run_dirs = [run_dir for selection in selections for run_dir in selection.run_dirs]
    analyses = _analyze_runs(eval_run_dirs)
    assert len(analyses) > 0, f"no run directories found in {args.run_ids}"

    combined_summary_df = pd.DataFrame(_combined_summary_rows(analyses))
    combined_summary_df.to_csv(results_dir / "combined_summary.csv", index=False)
    fold_aggregate_df = pd.DataFrame(_fold_aggregate_rows(analyses))
    fold_aggregate_df.to_csv(results_dir / "fold_aggregate.csv", index=False)
    _write_report(
        output_dir,
        selections,
        analyses,
        combined_summary_df,
        fold_aggregate_df,
    )

    print(f"wrote {results_dir / 'report.md'}")


if __name__ == "__main__":
    main()
