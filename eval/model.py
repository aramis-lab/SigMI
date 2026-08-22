import logging
from pathlib import Path

from utils.checkpoint import load_discriminator_from_snapshot


logger = logging.getLogger(__name__)


def metric_uses_evaluation_model(metric_name):
    """identify metrics backed by the targeted DeepMI discriminator."""
    return str(metric_name) in ("deepmi", "deepmi_structural_rep")


def load_evaluation_model(cfg, metric_name):
    """load the optional discriminator targeted by a standalone evaluation."""
    if not metric_uses_evaluation_model(metric_name):
        return None
    checkpoint_root = Path(cfg.eval.target.checkpoint_dir)
    checkpoint_paths = sorted(checkpoint_root.glob(cfg.eval.target.checkpoint_glob))
    assert len(checkpoint_paths) == 1, (
        f"checkpoint glob should result in one match; "
        f"checkpoint_dir={checkpoint_root}, "
        f"checkpoint_glob={cfg.eval.target.checkpoint_glob}, "
        f"matches={checkpoint_paths}"
    )
    checkpoint_path = checkpoint_paths[0]
    logger.info(f"Using checkpoint: {checkpoint_path}")
    model = load_discriminator_from_snapshot(
        snapshot_path=Path(cfg.eval.target.snapshot_dir),
        checkpoint_path=checkpoint_path,
        config_path=Path(cfg.eval.target.hydra_run_dir) / ".hydra" / "config.yaml",
    )
    model = model.to(cfg.device)
    model.eval()
    return model
