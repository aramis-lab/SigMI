from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from lightning.pytorch.callbacks import Callback


LOSS_COMPONENT_METRICS = [
    "train/bce_loss",
    "train/infonce_loss",
    "train/reconstruction_loss",
    "train/loss",
    "val/bce_loss",
    "val/infonce_loss",
    "val/reconstruction_loss",
    "val/loss",
]
MAIN_CURVE_METRICS = [
    "train/bce_loss",
    "val/bce_loss",
    "val/precision",
    "val/recall",
    "val/auroc",
]


class LocalCurvePlotCallback(Callback):
    """keep a tiny local view of the main validation curves.

    the csv logger has the raw scalar data; this keeps quick pngs in the run dir.
    """

    def __init__(self, output_dir, cfg):
        self.output_dir = Path(output_dir)
        self.cfg = cfg

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return

        history = self._read_csv_history()
        metrics = trainer.callback_metrics
        row = {"step": int(pl_module.global_step)}
        for metric_name in MAIN_CURVE_METRICS + LOSS_COMPONENT_METRICS:
            if metric_name in metrics:
                row[metric_name] = float(metrics[metric_name].detach().cpu().item())

        history.append(row)
        curves_dir = self.output_dir / self.cfg.local_logging.curves.dir
        curves_dir.mkdir(parents=True, exist_ok=True)

        self._plot_curves(
            curves_dir / "loss.png",
            ["train/bce_loss", "val/bce_loss"],
            "bce loss",
            history,
        )
        self._plot_curves(
            curves_dir / "loss_components.png",
            LOSS_COMPONENT_METRICS,
            "ce, infonce, reconstruction, and total loss",
            history,
        )
        self._plot_curves(
            curves_dir / "precision_recall.png",
            ["val/recall", "val/precision"],
            "validation precision and recall",
            history,
        )
        self._plot_curves(
            curves_dir / "auroc.png",
            ["val/auroc"],
            "validation auroc",
            history,
        )

    def _read_csv_history(self):
        metrics_path = self.output_dir / self.cfg.local_logging.csv.name / "metrics.csv"
        if not metrics_path.exists():
            return []

        df = pd.read_csv(metrics_path)
        history = []
        for _, csv_row in df.iterrows():
            if pd.isna(csv_row["step"]):
                continue
            row = {"step": int(csv_row["step"])}
            for metric_name in MAIN_CURVE_METRICS + LOSS_COMPONENT_METRICS:
                if metric_name in df.columns and not pd.isna(csv_row[metric_name]):
                    row[metric_name] = float(csv_row[metric_name])
            history.append(row)
        return history

    def _plot_curves(self, path, metric_names, title, history):
        fig, ax = plt.subplots(figsize=(8, 5))
        for metric_name in metric_names:
            points = [
                (row["step"], row[metric_name])
                for row in history
                if metric_name in row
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
        fig.savefig(path, dpi=150)
        plt.close(fig)
