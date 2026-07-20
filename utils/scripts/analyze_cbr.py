import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf


OUTPUTS_MULTIRUN_DIR = Path("outputs_multirun")
RESULTS_DIR_NAME = "acbr_results"
RUN_ID_DISPLAY_CHARS = 10
SOURCE_LABEL_CONFIG_KEYS = [
    "discriminator.architecture",
    "discriminator.embedding_dim",
    "train.data.processing.grouping.group_size",
    "train.data.processing.spacing.train.mode",
    "train.data.processing.patch_size",
    "train.effective_train_batch_size",
    "train.trainer_kwargs.accumulate_grad_batches",
    "train.trainer_kwargs.max_steps",
    "run.name",
]


@dataclass
class RunSelection:
    multirun_dir: Path
    run_dirs: list[Path]
    output_dir: Path


@dataclass
class CbrRunAnalysis:
    eval_run_dir: Path
    eval_multirun_name: str
    eval_run_name: str
    source_run_dir: Path
    source_multirun_name: str
    source_run_name: str
    label: str
    status: str
    source_overrides: dict
    source_config: dict
    summary: pd.DataFrame


def _parse_args():
    parser = argparse.ArgumentParser(
        description="analyze local CBR eval outputs from hydra runs"
    )
    parser.add_argument(
        "run_ids",
        nargs="+",
        help=(
            "eval multirun names, eval run names inside outputs_multirun, "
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


def _source_run_dir(eval_run_dir):
    eval_overrides = _load_overrides(eval_run_dir)
    eval_config = _load_config(eval_run_dir)
    source_path = eval_overrides.get(
        "eval.target.hydra_run_dir",
        eval_config.get("eval.target.hydra_run_dir", ""),
    )
    assert source_path != "", f"missing eval.target.hydra_run_dir in {eval_run_dir}"
    source_path = str(source_path).replace("${project_root}", str(Path.cwd()))
    source_run_dir = Path(source_path)
    assert source_run_dir.exists(), f"source run directory does not exist: {source_run_dir}"
    return source_run_dir


def _read_cbr_summary(eval_run_dir):
    summary_path = eval_run_dir / "cbr_eval" / "summary" / "avg_table.csv"
    if not summary_path.exists():
        return "missing cbr summary", pd.DataFrame()

    summary = pd.read_csv(summary_path)
    if len(summary) == 0:
        return "empty cbr summary", summary
    return "ok", summary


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


def _source_label(source_run_dir, overrides, config, varying_key_names):
    parts = [
        f"{short_key}={overrides[key] if key in overrides else config[key]}"
        for key, short_key in varying_key_names.items()
        if key in overrides or key in config
    ]
    if len(parts) == 0:
        return _short_run_id(source_run_dir.name)
    return ", ".join(parts)


def _deduplicate_labels(labels, source_run_dirs):
    label_counts = pd.Series(labels).value_counts()
    deduplicated = []
    for label, source_run_dir in zip(labels, source_run_dirs, strict=True):
        if label_counts[label] == 1:
            deduplicated.append(label)
            continue
        multirun_name = _short_multirun_name(source_run_dir.parent.name)
        deduplicated.append(f"{label} ({multirun_name})")
    return deduplicated


def _analyze_runs(eval_run_dirs):
    source_run_dirs = [_source_run_dir(eval_run_dir) for eval_run_dir in eval_run_dirs]
    source_overrides = [_load_overrides(source_run_dir) for source_run_dir in source_run_dirs]
    source_configs = [_load_config(source_run_dir) for source_run_dir in source_run_dirs]
    varying_keys = sorted(
        set(_varying_override_keys(source_overrides))
        | set(_varying_config_label_keys(source_configs))
    )
    varying_key_names = _short_key_names(varying_keys)
    labels = [
        _source_label(source_run_dir, overrides, config, varying_key_names)
        for source_run_dir, overrides, config in zip(
            source_run_dirs, source_overrides, source_configs, strict=True
        )
    ]
    labels = _deduplicate_labels(labels, source_run_dirs)

    analyses = []
    for eval_run_dir, source_run_dir, overrides, config, label in zip(
        eval_run_dirs,
        source_run_dirs,
        source_overrides,
        source_configs,
        labels,
        strict=True,
    ):
        status, summary = _read_cbr_summary(eval_run_dir)
        analyses.append(
            CbrRunAnalysis(
                eval_run_dir=eval_run_dir,
                eval_multirun_name=eval_run_dir.parent.name,
                eval_run_name=eval_run_dir.name,
                source_run_dir=source_run_dir,
                source_multirun_name=source_run_dir.parent.name,
                source_run_name=source_run_dir.name,
                label=label,
                status=status,
                source_overrides=overrides,
                source_config=config,
                summary=summary,
            )
        )
    return analyses


def _metric_columns(summary_df):
    return [
        column
        for column in summary_df.columns
        if column.startswith("recall@") or column == "mean_rank"
    ]


def _combined_summary_rows(analyses):
    rows = []
    for analysis in analyses:
        if len(analysis.summary) == 0:
            rows.append(
                {
                    "eval_multirun": _short_multirun_name(analysis.eval_multirun_name),
                    "eval_run": _short_run_id(analysis.eval_run_name),
                    "source_multirun": _short_multirun_name(analysis.source_multirun_name),
                    "source_run": _short_run_id(analysis.source_run_name),
                    "label": analysis.label,
                    "status": analysis.status,
                    "spacing": "",
                }
            )
            continue
        for row in analysis.summary.to_dict("records"):
            output_row = {
                "eval_multirun": _short_multirun_name(analysis.eval_multirun_name),
                "eval_run": _short_run_id(analysis.eval_run_name),
                "source_multirun": _short_multirun_name(analysis.source_multirun_name),
                "source_run": _short_run_id(analysis.source_run_name),
                "label": analysis.label,
                "status": analysis.status,
            }
            output_row.update(row)
            rows.append(output_row)
    return rows


def _format_markdown_value(value):
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.5f}"
    return str(value).replace("$", r"\$")


def _format_metric_value(value, bold):
    formatted = _format_markdown_value(value)
    if bold and formatted != "":
        return f"**{formatted}**"
    return formatted


def _markdown_table(df):
    display_df = df.copy()
    display_df = display_df.map(_format_markdown_value)
    return display_df.to_markdown(index=False)


def _comparison_table(spacing, analyses):
    rows = []
    for analysis in analyses:
        spacing_rows = analysis.summary[analysis.summary["spacing"] == spacing]
        if len(spacing_rows) == 0:
            continue
        row = {
            "label": analysis.label,
        }
        row.update(spacing_rows.iloc[0].to_dict())
        row["source_multirun"] = _short_multirun_name(analysis.source_multirun_name)
        row["source_run"] = _short_run_id(analysis.source_run_name)
        rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return "No completed runs for this spacing."

    metric_columns = _metric_columns(df)
    best_values = {}
    for column in metric_columns:
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(values) == 0:
            continue
        best_values[column] = values.min() if column == "mean_rank" else values.max()

    display_rows = []
    for row in df.to_dict("records"):
        display_row = {}
        for column, value in row.items():
            if column in best_values:
                numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
                bold = not pd.isna(numeric_value) and numeric_value == best_values[column]
                display_row[column] = _format_metric_value(value, bold)
            else:
                display_row[column] = _format_markdown_value(value)
        display_rows.append(display_row)
    return pd.DataFrame(display_rows).to_markdown(index=False)


def _spacing_sort_key(spacing):
    return [
        float(part.replace("p", "."))
        for part in str(spacing).split("x")
    ]


def _selection_report_line(selection, labels_by_eval_run_dir):
    if len(selection.run_dirs) == 1:
        run_dir = selection.run_dirs[0]
        label = labels_by_eval_run_dir[run_dir]
        return f"- `{label}`: `{run_dir}`"
    multirun_name = _short_multirun_name(selection.multirun_dir.name)
    return f"- `{multirun_name}`: `{selection.multirun_dir}`"


def _write_report(output_dir, selections, analyses, combined_summary_df):
    report_path = output_dir / RESULTS_DIR_NAME / "report.md"
    missing = combined_summary_df[combined_summary_df["status"] != "ok"]
    labels_by_eval_run_dir = {
        analysis.eval_run_dir: analysis.label for analysis in analyses
    }
    input_lines = [
        _selection_report_line(selection, labels_by_eval_run_dir)
        for selection in selections
    ]
    spacings = sorted(
        {
            spacing
            for analysis in analyses
            for spacing in analysis.summary.get("spacing", [])
        },
        key=_spacing_sort_key,
    )

    sections = [
        f"# {_short_multirun_name(output_dir.name)} CBR report",
        "",
        f"- output directory: `{output_dir}`",
        f"- eval run dirs found: {len(analyses)}",
        f"- incomplete or missing CBR summaries: {len(missing)}",
        f"- generated in: `{output_dir / RESULTS_DIR_NAME}`",
        "",
        "## Inputs",
        "",
        *input_lines,
        "",
        "## Combined Summary",
        "",
        _markdown_table(combined_summary_df),
        "",
        "## Fixed-Spacing Comparisons",
        "",
    ]
    for spacing in spacings:
        sections.extend(
            [
                f"### {spacing}",
                "",
                _comparison_table(spacing, analyses),
                "",
            ]
        )

    sections.extend(
        [
            "## Individual Run Summaries",
            "",
        ]
    )
    for analysis in analyses:
        sections.extend(
            [
                f"### {analysis.label}",
                "",
                f"- eval run: `{analysis.eval_run_dir}`",
                f"- source run: `{analysis.source_run_dir}`",
                "",
                _markdown_table(analysis.summary)
                if len(analysis.summary) > 0
                else analysis.status,
                "",
            ]
        )

    sections.extend(
        [
            "## CSV Exports",
            "",
            "- [combined_summary.csv](combined_summary.csv)",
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
    _write_report(output_dir, selections, analyses, combined_summary_df)

    print(f"wrote {results_dir / 'report.md'}")


if __name__ == "__main__":
    main()
