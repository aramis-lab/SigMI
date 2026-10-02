import csv

import pytest
import torch
from omegaconf import OmegaConf

from train.csv_logging import ResumableCSVLogger
from train.local_logging import (
    LocalCurvePlotCallback,
    evaluated_validation_history,
)


def test_resumable_csv_logger_appends_existing_metrics(tmp_path):
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    metrics_path = csv_dir / "metrics.csv"
    metrics_path.write_text("step,old_metric\n1,0.5\n")

    logger = ResumableCSVLogger(save_dir=tmp_path, name="csv", version="")
    logger.log_metrics({"new_metric": 0.7}, step=2)
    logger.save()

    with metrics_path.open() as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert rows[0]["step"] == "1"
    assert rows[0]["old_metric"] == "0.5"
    assert rows[1]["step"] == "2"
    assert rows[1]["new_metric"] == "0.7"


def test_evaluated_validation_history_filters_each_extensive_evaluation():
    history = [
        {
            "step": 100,
            "val/auroc": 0.8,
            "val/registration_evaluated": 0.0,
            "val/controlled_deformation_evaluated": 1.0,
        },
        {
            "step": 200,
            "val/registration_evaluated": 1.0,
            "val/controlled_deformation_evaluated": 1.0,
        },
        {
            "step": 200,
            "val/auroc": 0.9,
            "val/registration_tre_mean_mm": 2.0,
        },
    ]

    assert evaluated_validation_history(
        history,
        [
            "val/registration_evaluated",
            "val/controlled_deformation_evaluated",
        ],
    ) == [
        {
            "step": 200,
            "val/registration_evaluated": 1.0,
            "val/controlled_deformation_evaluated": 1.0,
            "val/auroc": 0.9,
            "val/registration_tre_mean_mm": 2.0,
        }
    ]


@pytest.mark.parametrize("objective", ["siglip", "infonce"])
def test_local_curve_callback_writes_extensive_validation_comparisons(tmp_path, objective):
    cfg = OmegaConf.create(
        {
            "discriminator": {"loss": objective},
            "local_logging": {
                "csv": {"name": "csv"},
                "curves": {"dir": "curves"},
            }
        }
    )
    callback = LocalCurvePlotCallback(output_dir=tmp_path, cfg=cfg)
    trainer = type(
        "Trainer",
        (),
        {
            "sanity_checking": False,
            "callback_metrics": {
                f"train/{objective}_loss": torch.tensor(0.4),
                f"val/{objective}_loss": torch.tensor(0.3),
                "val/precision": torch.tensor(0.8),
                "val/recall": torch.tensor(0.85),
                "val/auroc": torch.tensor(0.9),
                "val/registration_tre_mean_mm": torch.tensor(2.0),
                "val/registration_evaluated": torch.tensor(1.0),
                "val/controlled_deformation_evaluated": torch.tensor(
                    1.0
                ),
                "val/controlled_deformation_translation_fraction_monotonically_increasing": (
                    torch.tensor(0.8)
                ),
                "val/controlled_deformation_rotation_fraction_monotonically_increasing": (
                    torch.tensor(0.85)
                ),
                "val/controlled_deformation_nonlinear_fraction_monotonically_increasing": (
                    torch.tensor(0.95)
                ),
                "val/controlled_deformation_nonlinear_single_fraction_monotonically_increasing": (
                    torch.tensor(0.9)
                ),
            },
        },
    )()
    pl_module = type("Module", (), {"global_step": 1000})()

    callback.on_validation_end(trainer=trainer, pl_module=pl_module)

    curves_dir = tmp_path / "curves"
    assert (
        curves_dir / "controlled_deformation_fraction_increasing.png"
    ).exists()
    assert (
        curves_dir / "controlled_deformation_fraction_increasing_vs_auroc.png"
    ).exists()
    assert (
        curves_dir
        / "controlled_deformation_fraction_increasing_vs_registration_tre.png"
    ).exists()
    assert (curves_dir / "auroc_registration_tre.png").exists()
