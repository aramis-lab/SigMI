from pathlib import Path

from lightning.pytorch.callbacks import Callback

from utils.offline_logging import (
    plot_dual_axis_metric_curves,
    plot_metric_curves,
    plot_multi_metric_dual_axis_curves,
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
CONTROLLED_DEFORMATION_METRICS = [
    "val/controlled_deformation_translation_fraction_monotonically_increasing",
    "val/controlled_deformation_rotation_fraction_monotonically_increasing",
    "val/controlled_deformation_nonlinear_fraction_monotonically_increasing",
    "val/controlled_deformation_nonlinear_single_fraction_monotonically_increasing",
]
REGISTRATION_EVALUATED_METRIC = "val/registration_evaluated"
CONTROLLED_DEFORMATION_EVALUATED_METRIC = (
    "val/controlled_deformation_evaluated"
)
EXPENSIVE_EVALUATED_METRICS = [
    REGISTRATION_EVALUATED_METRIC,
    CONTROLLED_DEFORMATION_EVALUATED_METRIC,
]


def evaluated_validation_history(history, evaluated_metrics):
    """keep only steps where the requested expensive validations ran."""
    rows_by_step = {}
    for row in history:
        rows_by_step.setdefault(row["step"], {"step": row["step"]}).update(row)
    return [
        row
        for _, row in sorted(rows_by_step.items())
        if all(row.get(metric_name) == 1.0 for metric_name in evaluated_metrics)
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
        for metric_name in (
            MAIN_CURVE_METRICS
            + LOSS_COMPONENT_METRICS
            + CONTROLLED_DEFORMATION_METRICS
            + EXPENSIVE_EVALUATED_METRICS
        ):
            if metric_name in metrics:
                row[metric_name] = float(metrics[metric_name].detach().cpu().item())

        history.append(row)
        registration_history = evaluated_validation_history(
            history,
            [REGISTRATION_EVALUATED_METRIC],
        )
        controlled_deformation_history = evaluated_validation_history(
            history,
            [CONTROLLED_DEFORMATION_EVALUATED_METRIC],
        )
        joint_extensive_history = evaluated_validation_history(
            history,
            EXPENSIVE_EVALUATED_METRICS,
        )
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
            history=registration_history,
        )
        plot_metric_curves(
            curves_dir / "controlled_deformation_fraction_increasing.png",
            CONTROLLED_DEFORMATION_METRICS,
            "fraction of monotonically increasing patch-pair curves",
            controlled_deformation_history,
        )
        plot_metric_curves(
            curves_dir / "controlled_deformation_fraction_increasing_vs_auroc.png",
            [*CONTROLLED_DEFORMATION_METRICS, "val/auroc"],
            "monotonically increasing patch-pair fraction vs validation AUROC",
            controlled_deformation_history,
        )
        plot_multi_metric_dual_axis_curves(
            (
                curves_dir
                / "controlled_deformation_fraction_increasing_vs_registration_tre.png"
            ),
            left_metrics=CONTROLLED_DEFORMATION_METRICS,
            right_metric="val/registration_tre_mean_mm",
            left_label="monotonically increasing fraction",
            right_label="mean registration TRE (mm)",
            title="monotonically increasing patch-pair fraction vs registration TRE",
            history=joint_extensive_history,
        )

    def _read_csv_history(self):
        metrics_path = self.output_dir / self.cfg.local_logging.csv.name / "metrics.csv"
        return read_metric_history(
            metrics_path,
            (
                MAIN_CURVE_METRICS
                + LOSS_COMPONENT_METRICS
                + CONTROLLED_DEFORMATION_METRICS
                + EXPENSIVE_EVALUATED_METRICS
            ),
        )

    def _plot_curves(self, path, metric_names, title, history):
        plot_metric_curves(path, metric_names, title, history)
