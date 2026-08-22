from pathlib import Path

from omegaconf import OmegaConf

from eval import model as eval_model


class _Model:
    def __init__(self):
        self.device = None
        self.training = True

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.training = False
        return self


def test_only_deepmi_metric_names_use_the_external_evaluation_model():
    assert eval_model.metric_uses_evaluation_model("deepmi") is True
    assert eval_model.metric_uses_evaluation_model("deepmi_structural_rep") is True
    assert eval_model.metric_uses_evaluation_model("ssd") is False
    assert eval_model.metric_uses_evaluation_model("locor") is False
    assert eval_model.metric_uses_evaluation_model("mindssc") is False
    assert eval_model.metric_uses_evaluation_model("anatomix") is False


def test_load_evaluation_model_skips_metrics_without_external_model():
    cfg = OmegaConf.create({})

    assert (
        eval_model.load_evaluation_model(
            cfg,
            metric_name="mindssc",
        )
        is None
    )


def test_load_evaluation_model_uses_shared_eval_target(
    tmp_path,
    monkeypatch,
):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "best.ckpt"
    checkpoint_path.touch()
    snapshot_dir = tmp_path / "snapshot"
    hydra_run_dir = tmp_path / "run"
    cfg = OmegaConf.create(
        {
            "device": "cuda:0",
            "eval": {
                "target": {
                    "checkpoint_dir": str(checkpoint_dir),
                    "checkpoint_glob": "best*.ckpt",
                    "snapshot_dir": str(snapshot_dir),
                    "hydra_run_dir": str(hydra_run_dir),
                }
            },
        }
    )
    model = _Model()
    captured = {}

    def load_model(snapshot_path, checkpoint_path, config_path):
        captured.update(
            {
                "snapshot_path": snapshot_path,
                "checkpoint_path": checkpoint_path,
                "config_path": config_path,
            }
        )
        return model

    monkeypatch.setattr(
        eval_model,
        "load_discriminator_from_snapshot",
        load_model,
    )

    loaded = eval_model.load_evaluation_model(
        cfg,
        metric_name="deepmi_structural_rep",
    )

    assert loaded is model
    assert model.device == "cuda:0"
    assert model.training is False
    assert captured == {
        "snapshot_path": snapshot_dir,
        "checkpoint_path": checkpoint_path,
        "config_path": hydra_run_dir / ".hydra" / "config.yaml",
    }
