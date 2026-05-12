from pathlib import Path

import matplotlib.pyplot as plt
from lightning.pytorch.callbacks import Callback


class LocalCurvePlotCallback(Callback):
    """keep a tiny local view of the main validation curves.

    the csv logger has the raw scalar data; this keeps quick pngs in the run dir.
    """

    def __init__(self, output_dir, cfg):
        self.output_dir = Path(output_dir)
        self.cfg = cfg
        self.history = []

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return

        metrics = trainer.callback_metrics
        row = {"step": int(pl_module.global_step)}
        for metric_name in [
            "train/bce_loss",
            "val/bce_loss",
            "val/precision",
            "val/recall",
            "val/auroc",
        ]:
            if metric_name in metrics:
                row[metric_name] = float(metrics[metric_name].detach().cpu().item())

        self.history.append(row)
        curves_dir = self.output_dir / self.cfg.local_logging.curves.dir
        curves_dir.mkdir(parents=True, exist_ok=True)

        self._plot_curves(
            curves_dir / "loss.png",
            ["train/bce_loss", "val/bce_loss"],
            "bce loss",
        )
        self._plot_curves(
            curves_dir / "precision_recall.png",
            ["val/recall", "val/precision"],
            "validation precision and recall",
        )
        self._plot_curves(
            curves_dir / "auroc.png",
            ["val/auroc"],
            "validation auroc",
        )

    def _plot_curves(self, path, metric_names, title):
        fig, ax = plt.subplots(figsize=(8, 5))
        for metric_name in metric_names:
            points = [
                (row["step"], row[metric_name])
                for row in self.history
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
