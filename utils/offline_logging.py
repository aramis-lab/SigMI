import json
from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def write_json(path, data):
    """atomically replace a local json artifact.

    interrupted writes never expose a partial result to resume logic.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    with temporary_path.open("w") as f:
        json.dump(data, f, indent=2)
    temporary_path.replace(path)


def write_csv(path, rows, columns):
    """write a local csv artifact with a stable column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(path, index=False)


def save_figure(fig, path, dpi=150):
    """save a matplotlib figure after creating its parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)


def read_metric_history(metrics_path, metric_names):
    """read scalar history from the lightning csv logger.

    the returned rows are plain python values so plotting stays independent
    from the logger implementation.
    """
    metrics_path = Path(metrics_path)
    if not metrics_path.exists():
        return []

    df = pd.read_csv(metrics_path)
    history = []
    for _, csv_row in df.iterrows():
        if pd.isna(csv_row["step"]):
            continue
        row = {"step": int(csv_row["step"])}
        for metric_name in metric_names:
            if metric_name in df.columns and not pd.isna(csv_row[metric_name]):
                row[metric_name] = float(csv_row[metric_name])
        history.append(row)
    return history


def plot_metric_curves(path, metric_names, title, history):
    """plot a compact local metric curve from scalar history."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for metric_name in metric_names:
        points = [
            (row["step"], row[metric_name])
            for row in history
            if metric_name in row and isfinite(row[metric_name])
        ]
        if len(points) == 0:
            continue
        steps, values = zip(*points)
        ax.plot(steps, values, marker="o", linewidth=1.5, label=metric_name)

    ax.set_title(title)
    ax.set_xlabel("global step")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def plot_dual_axis_metric_curves(
    path,
    left_metric,
    right_metric,
    left_label,
    right_label,
    title,
    history,
):
    """plot two differently scaled validation metrics in one compact chart."""
    fig, left_ax = plt.subplots(figsize=(8, 5))
    right_ax = left_ax.twinx()
    for axis, metric_name, label, color in (
        (left_ax, left_metric, left_label, "tab:blue"),
        (right_ax, right_metric, right_label, "tab:orange"),
    ):
        points = [
            (row["step"], row[metric_name])
            for row in history
            if metric_name in row and isfinite(row[metric_name])
        ]
        if len(points) > 0:
            steps, values = zip(*points)
            axis.plot(
                steps,
                values,
                marker="o",
                linewidth=1.5,
                label=label,
                color=color,
            )
        axis.set_ylabel(label, color=color)
        axis.tick_params(axis="y", labelcolor=color)

    left_ax.set_title(title)
    left_ax.set_xlabel("global step")
    left_ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def plot_multi_metric_dual_axis_curves(
    path,
    left_metrics,
    right_metric,
    left_label,
    right_label,
    title,
    history,
):
    """plot several related metrics against one differently scaled metric."""
    fig, left_ax = plt.subplots(figsize=(8, 5))
    right_ax = left_ax.twinx()
    colors = ("tab:blue", "tab:green", "tab:purple")
    for metric_name, color in zip(left_metrics, colors):
        points = [
            (row["step"], row[metric_name])
            for row in history
            if metric_name in row and isfinite(row[metric_name])
        ]
        if len(points) == 0:
            continue
        steps, values = zip(*points)
        left_ax.plot(
            steps,
            values,
            marker="o",
            linewidth=1.5,
            label=metric_name,
            color=color,
        )

    right_points = [
        (row["step"], row[right_metric])
        for row in history
        if right_metric in row and isfinite(row[right_metric])
    ]
    if len(right_points) > 0:
        steps, values = zip(*right_points)
        right_ax.plot(
            steps,
            values,
            marker="o",
            linewidth=1.5,
            label=right_metric,
            color="tab:orange",
        )

    left_ax.set_ylabel(left_label)
    right_ax.set_ylabel(right_label, color="tab:orange")
    right_ax.tick_params(axis="y", labelcolor="tab:orange")
    left_ax.set_title(title)
    left_ax.set_xlabel("global step")
    left_ax.grid(True, alpha=0.3)
    handles, labels = left_ax.get_legend_handles_labels()
    right_handles, right_labels = right_ax.get_legend_handles_labels()
    left_ax.legend(handles + right_handles, labels + right_labels)
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)
