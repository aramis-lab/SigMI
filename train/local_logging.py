from pathlib import Path

from lightning.pytorch.callbacks import Callback

from utils.offline_logging import (
    plot_dual_axis_metric_curves,
    plot_metric_curves,
    read_metric_history,
)


LOSS_COMPONENT_METRICS = [
    "train/bce_loss",
    "train/infonce_loss",
    "train/loss",
    "val/bce_loss",
    "val/infonce_loss",
    "val/loss",
]
MAIN_CURVE_METRICS = [
    "train/bce_loss",
    "val/bce_loss",
    "val/precision",
    "val/recall",
    "val/auroc",
    "val/registration_tre_mean_mm",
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
            "ce, infonce, and total loss",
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
        plot_dual_axis_metric_curves(
            curves_dir / "auroc_registration_tre.png",
            left_metric="val/auroc",
            right_metric="val/registration_tre_mean_mm",
            left_label="validation AUROC",
            right_label="mean registration TRE (mm)",
            title="validation AUROC vs registration TRE",
            history=history,
        )

    def _read_csv_history(self):
        metrics_path = self.output_dir / self.cfg.local_logging.csv.name / "metrics.csv"
        return read_metric_history(
            metrics_path,
            MAIN_CURVE_METRICS + LOSS_COMPONENT_METRICS,
        )

    def _plot_curves(self, path, metric_names, title, history):
        plot_metric_curves(path, metric_names, title, history)
