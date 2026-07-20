import argparse
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

MPLCONFIGDIR = Path("/tmp") / f"deepmi-matplotlib-{os.getuid()}"
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib
import pandas as pd
from omegaconf import OmegaConf


matplotlib.use("Agg")

import matplotlib.pyplot as plt

AUROC_METRIC_NAME = "val/auroc"
REGISTRATION_METRIC_NAME = "val/registration_tre_mean_mm"
OUTPUTS_MULTIRUN_DIR = Path("outputs_multirun")
RESULTS_DIR_NAME = "mr_results"
TIMESTAMP_RE = re.compile(r"^\[(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+\]")
VAL_LOG_RE = re.compile(r"val at step (?P<step>\d+)")
RUN_ID_DISPLAY_CHARS = 10
LABEL_EXCLUDED_OVERRIDE_KEYS = {"train", "discriminator"}
LABEL_CONFIG_KEYS = [
    "train.data.processing.grouping.group_size",
    "discriminator.embedding_dim",
    "run.name",
    "train.effective_train_batch_size",
    "train.trainer_kwargs.accumulate_grad_batches",
    "train.trainer_kwargs.max_steps",
]


@dataclass
class RunAnalysis:
    run_dir: Path
    multirun_name: str
    run_name: str
    label: str
    status: str
    overrides: dict
    config: dict
    points: pd.DataFrame
    max_value: float | None
    max_step: int | None
    last_value: float | None
    last_step: int | None
    min_registration_tre: float | None
    min_registration_tre_step: int | None
    last_registration_tre: float | None
    last_registration_tre_step: int | None


@dataclass
class RunSelection:
    multirun_dir: Path
    run_dirs: list[Path]
    output_dir: Path


def _parse_args():
    parser = argparse.ArgumentParser(
        description="analyze hydra multiruns from local csv logs"
    )
    parser.add_argument(
        "run_ids",
        nargs="+",
        help=(
            "multirun names, run names inside outputs_multirun, or paths to either"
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
        path
        for path in multirun_dir.iterdir()
        if _is_hydra_run_dir(path)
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
    if not config_path.exists():
        return {}

    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
    return _flatten_config(config)


def _read_metric_points(run_dir):
    metrics_path = run_dir / "csv" / "metrics.csv"
    empty_columns = [
        "step",
        AUROC_METRIC_NAME,
        REGISTRATION_METRIC_NAME,
        "wall_time_hours",
    ]
    if not metrics_path.exists():
        return "missing csv", pd.DataFrame(columns=empty_columns)

    df = pd.read_csv(metrics_path)
    if AUROC_METRIC_NAME not in df.columns:
        return f"missing {AUROC_METRIC_NAME}", pd.DataFrame(columns=empty_columns)

    metric_columns = ["step", AUROC_METRIC_NAME]
    if REGISTRATION_METRIC_NAME in df.columns:
        metric_columns.append(REGISTRATION_METRIC_NAME)
    points = df[metric_columns].dropna(subset=["step", AUROC_METRIC_NAME])
    if len(points) == 0:
        return f"no {AUROC_METRIC_NAME} rows yet", pd.DataFrame(columns=empty_columns)

    points = points.astype({"step": int, AUROC_METRIC_NAME: float})
    if REGISTRATION_METRIC_NAME not in points.columns:
        points[REGISTRATION_METRIC_NAME] = float("nan")
    else:
        points[REGISTRATION_METRIC_NAME] = points[
            REGISTRATION_METRIC_NAME
        ].astype(float)
    wall_times = _wall_times_by_step(run_dir)
    points["wall_time_hours"] = points["step"].map(wall_times)
    return "ok", points


def _wall_times_by_step(run_dir):
    log_path = run_dir / "train_discriminator.log"
    if not log_path.exists():
        return {}

    start_time = None
    wall_times = {}
    for line in log_path.read_text().splitlines():
        timestamp_match = TIMESTAMP_RE.match(line)
        if timestamp_match is None:
            continue

        timestamp = datetime.strptime(
            timestamp_match.group("timestamp"), "%Y-%m-%d %H:%M:%S"
        )
        if start_time is None:
            start_time = timestamp

        val_match = VAL_LOG_RE.search(line)
        if val_match is None:
            continue

        step = int(val_match.group("step"))
        wall_times[step] = (timestamp - start_time).total_seconds() / 3600
        wall_times[step - 1] = wall_times[step]

    return wall_times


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
    for key in LABEL_CONFIG_KEYS:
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


def _run_label(run_dir, overrides, config, varying_key_names):
    parts = [
        f"{short_key}={overrides[key] if key in overrides else config[key]}"
        for key, short_key in varying_key_names.items()
        if key in overrides or key in config
    ]
    if len(parts) == 0:
        fallback_keys = [
            key for key in overrides if key not in LABEL_EXCLUDED_OVERRIDE_KEYS
        ]
        fallback_key_names = _short_key_names(fallback_keys)
        parts = [
            f"{fallback_key_names[key]}={overrides[key]}"
            for key in fallback_keys
        ]
    if len(parts) == 0:
        return _short_run_id(run_dir.name)
    return ", ".join(parts)


def _short_run_id(run_name):
    if len(run_name) <= RUN_ID_DISPLAY_CHARS:
        return run_name
    return f"{run_name[:RUN_ID_DISPLAY_CHARS]}..."


def _short_multirun_name(run_name):
    parts = run_name.rsplit("_", maxsplit=2)
    if len(parts) == 3 and parts[-2].isdigit() and parts[-1].isdigit():
        return f"{parts[-2]}_{parts[-1]}"
    return _short_run_id(run_name)


def _deduplicate_labels(labels, run_dirs):
    label_counts = pd.Series(labels).value_counts()
    deduplicated = []
    for label, run_dir in zip(labels, run_dirs, strict=True):
        if label_counts[label] == 1:
            deduplicated.append(label)
            continue
        multirun_name = _short_multirun_name(run_dir.parent.name)
        deduplicated.append(f"{label} ({multirun_name})")
    return deduplicated


def _analyze_runs(run_dirs):
    run_overrides = [_load_overrides(run_dir) for run_dir in run_dirs]
    run_configs = [_load_config(run_dir) for run_dir in run_dirs]
    varying_keys = sorted(
        set(_varying_override_keys(run_overrides))
        | set(_varying_config_label_keys(run_configs))
    )
    varying_key_names = _short_key_names(varying_keys)
    analyses = []
    labels = [
        _run_label(run_dir, overrides, config, varying_key_names)
        for run_dir, overrides, config in zip(
            run_dirs, run_overrides, run_configs, strict=True
        )
    ]
    labels = _deduplicate_labels(labels, run_dirs)

    for run_dir, overrides, config, label in zip(
        run_dirs, run_overrides, run_configs, labels, strict=True
    ):
        status, points = _read_metric_points(run_dir)

        if len(points) == 0:
            max_value = None
            max_step = None
            last_value = None
            last_step = None
            min_registration_tre = None
            min_registration_tre_step = None
            last_registration_tre = None
            last_registration_tre_step = None
        else:
            max_row = points.loc[points[AUROC_METRIC_NAME].idxmax()]
            last_row = points.iloc[-1]
            max_value = float(max_row[AUROC_METRIC_NAME])
            max_step = int(max_row["step"])
            last_value = float(last_row[AUROC_METRIC_NAME])
            last_step = int(last_row["step"])
            registration_points = points.dropna(subset=[REGISTRATION_METRIC_NAME])
            if len(registration_points) == 0:
                min_registration_tre = None
                min_registration_tre_step = None
                last_registration_tre = None
                last_registration_tre_step = None
            else:
                min_registration_row = registration_points.loc[
                    registration_points[REGISTRATION_METRIC_NAME].idxmin()
                ]
                last_registration_row = registration_points.iloc[-1]
                min_registration_tre = float(
                    min_registration_row[REGISTRATION_METRIC_NAME]
                )
                min_registration_tre_step = int(min_registration_row["step"])
                last_registration_tre = float(
                    last_registration_row[REGISTRATION_METRIC_NAME]
                )
                last_registration_tre_step = int(last_registration_row["step"])

        analyses.append(
            RunAnalysis(
                run_dir=run_dir,
                multirun_name=run_dir.parent.name,
                run_name=run_dir.name,
                label=label,
                status=status,
                overrides=overrides,
                config=config,
                points=points,
                max_value=max_value,
                max_step=max_step,
                last_value=last_value,
                last_step=last_step,
                min_registration_tre=min_registration_tre,
                min_registration_tre_step=min_registration_tre_step,
                last_registration_tre=last_registration_tre,
                last_registration_tre_step=last_registration_tre_step,
            )
        )

    return analyses


def _plot_metric(analyses, path, x_column, metric_name, title, x_label):
    fig, ax = plt.subplots(figsize=(12, 7))
    plotted = False
    for analysis in analyses:
        points = analysis.points.dropna(subset=[x_column, metric_name])
        if len(points) == 0:
            continue
        ax.plot(
            points[x_column],
            points[metric_name],
            marker="o",
            linewidth=1.5,
            markersize=3,
            label=analysis.label,
        )
        plotted = True

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(metric_name)
    ax.grid(True, alpha=0.3)
    if plotted:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _summary_rows(analyses):
    return [
        {
            "multirun": _short_multirun_name(analysis.multirun_name),
            "run": _short_run_id(analysis.run_name),
            "label": analysis.label,
            "status": analysis.status,
            "n_val_auroc_points": len(analysis.points),
            "n_wall_time_points": analysis.points["wall_time_hours"].notna().sum(),
            "max_val_auroc": analysis.max_value,
            "max_val_auroc_step": analysis.max_step,
            "last_val_auroc": analysis.last_value,
            "last_val_auroc_step": analysis.last_step,
            "n_registration_tre_points": analysis.points[
                REGISTRATION_METRIC_NAME
            ].notna().sum(),
            "min_registration_tre_mean_mm": analysis.min_registration_tre,
            "min_registration_tre_mean_mm_step": analysis.min_registration_tre_step,
            "last_registration_tre_mean_mm": analysis.last_registration_tre,
            "last_registration_tre_mean_mm_step": analysis.last_registration_tre_step,
        }
        for analysis in analyses
    ]


def _best_rows(summary_df):
    if len(summary_df) == 0:
        return pd.DataFrame()

    metrics = [
        ("best max val/auroc", "max_val_auroc", False, "max_val_auroc_step"),
        ("best latest val/auroc", "last_val_auroc", False, "last_val_auroc_step"),
        (
            "best min registration TRE",
            "min_registration_tre_mean_mm",
            True,
            "min_registration_tre_mean_mm_step",
        ),
        (
            "best latest registration TRE",
            "last_registration_tre_mean_mm",
            True,
            "last_registration_tre_mean_mm_step",
        ),
        ("most validation points", "n_val_auroc_points", False, "last_val_auroc_step"),
    ]
    rows = []
    for name, column, ascending, step_column in metrics:
        candidates = summary_df.dropna(subset=[column]).sort_values(
            column, ascending=ascending
        )
        if len(candidates) == 0:
            continue
        row = candidates.iloc[0]
        rows.append(
            {
                "criterion": name,
                "label": row["label"],
                "value": row[column],
                "step": row[step_column],
            }
        )
    return pd.DataFrame(rows)


def _config_diff_rows(analyses):
    keys = sorted({key for analysis in analyses for key in analysis.config})
    rows = []
    for key in keys:
        values = {
            analysis.label: analysis.config.get(key, "")
            for analysis in analyses
        }
        normalized_values = {repr(value) for value in values.values()}
        if len(normalized_values) == 1:
            continue
        row = {"config_key": key}
        row.update(values)
        rows.append(row)
    return rows


def _format_markdown_float(value):
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.5f}"
    return str(value).replace("$", r"\$")


def _markdown_table(df):
    display_df = df.copy()
    display_df = display_df.map(_format_markdown_float)
    return display_df.to_markdown(index=False)


def _selection_report_line(selection, labels_by_run_dir):
    if len(selection.run_dirs) == 1:
        run_dir = selection.run_dirs[0]
        label = labels_by_run_dir[run_dir]
        return f"- `{label}`: `{run_dir}`"
    multirun_name = _short_multirun_name(selection.multirun_dir.name)
    return f"- `{multirun_name}`: `{selection.multirun_dir}`"


def _write_report(output_dir, selections, analyses, summary_df, config_diff_df):
    report_path = output_dir / RESULTS_DIR_NAME / "report.md"
    best_df = _best_rows(summary_df)
    missing = summary_df[summary_df["status"] != "ok"]
    labels_by_run_dir = {analysis.run_dir: analysis.label for analysis in analyses}
    input_lines = [
        _selection_report_line(selection, labels_by_run_dir)
        for selection in selections
    ]

    sections = [
        f"# {_short_multirun_name(output_dir.name)} report",
        "",
        f"- output directory: `{output_dir}`",
        f"- run dirs found: {len(analyses)}",
        f"- incomplete or missing metric logs: {len(missing)}",
        f"- generated in: `{output_dir / RESULTS_DIR_NAME}`",
        "",
        "## Inputs",
        "",
        *input_lines,
        "",
        "## Validation AUROC",
        "",
        "![validation auroc by step](auroc_curves.png)",
        "",
        "![validation auroc by wall time](auroc_curves_wall_time.png)",
        "",
        "## Registration Performance",
        "",
        "![registration TRE by step](registration_tre_curves.png)",
        "",
        "![registration TRE by wall time](registration_tre_curves_wall_time.png)",
        "",
        "## Best So Far",
        "",
        _markdown_table(best_df) if len(best_df) > 0 else "No AUROC values yet.",
        "",
        "## Run Summary",
        "",
        _markdown_table(summary_df),
        "",
        "## Differing Config Values",
        "",
        _markdown_table(config_diff_df)
        if len(config_diff_df) > 0
        else "No differing config values found.",
        "",
        "## Image Exports",
        "",
        "- [AUROC by step](auroc_curves.png)",
        "- [AUROC by wall time](auroc_curves_wall_time.png)",
        "- [registration TRE by step](registration_tre_curves.png)",
        "- [registration TRE by wall time](registration_tre_curves_wall_time.png)",
        "",
        "## CSV Exports",
        "",
        "- [summary.csv](summary.csv)",
        "- [config_diffs.csv](config_diffs.csv)",
        "",
    ]
    report_path.write_text("\n".join(sections))


def main():
    args = _parse_args()
    selections = [_resolve_input(run_id) for run_id in args.run_ids]

    output_dir = selections[0].output_dir
    results_dir = output_dir / RESULTS_DIR_NAME
    results_dir.mkdir(exist_ok=True)

    run_dirs = [run_dir for selection in selections for run_dir in selection.run_dirs]
    analyses = _analyze_runs(run_dirs)
    assert len(analyses) > 0, f"no run directories found in {args.run_ids}"

    _plot_metric(
        analyses,
        results_dir / "auroc_curves.png",
        x_column="step",
        metric_name=AUROC_METRIC_NAME,
        title="validation auroc by step",
        x_label="global step",
    )
    _plot_metric(
        analyses,
        results_dir / "auroc_curves_wall_time.png",
        x_column="wall_time_hours",
        metric_name=AUROC_METRIC_NAME,
        title="validation auroc by wall time",
        x_label="elapsed wall time from run log start (hours)",
    )
    _plot_metric(
        analyses,
        results_dir / "registration_tre_curves.png",
        x_column="step",
        metric_name=REGISTRATION_METRIC_NAME,
        title="registration TRE by step",
        x_label="global step",
    )
    _plot_metric(
        analyses,
        results_dir / "registration_tre_curves_wall_time.png",
        x_column="wall_time_hours",
        metric_name=REGISTRATION_METRIC_NAME,
        title="registration TRE by wall time",
        x_label="elapsed wall time from run log start (hours)",
    )

    summary_df = pd.DataFrame(_summary_rows(analyses))
    summary_df.to_csv(results_dir / "summary.csv", index=False)

    config_diff_df = pd.DataFrame(_config_diff_rows(analyses))
    config_diff_df.to_csv(results_dir / "config_diffs.csv", index=False)
    _write_report(output_dir, selections, analyses, summary_df, config_diff_df)

    print(f"wrote {results_dir / 'report.md'}")


if __name__ == "__main__":
    main()
