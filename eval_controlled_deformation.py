import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from eval.registration.controlled_deformation_evaluator import (
    run_controlled_deformation_eval,
)
from utils.checkpoint import load_discriminator_from_snapshot
from utils.determinism import seed_everything
from utils.runtime import log_traceback_and_finish_wandb


logger = logging.getLogger(__name__)

OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def _get_model(cfg):
    if not cfg.eval.controlled_deformation.metric.requires_checkpoint:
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


@hydra.main(
    version_base="1.3",
    config_path=str(Path(__file__).parent / "config"),
    config_name="pipeline",
)
def main(cfg):
    with log_traceback_and_finish_wandb(
        logger=logger,
        error_message=f"controlled deformation eval failed | run_id={cfg.run.id}",
        finish_wandb=False,
    ):
        seed_everything(cfg)
        hydra_output_dir = Path(HydraConfig.get().runtime.output_dir)
        hydra_output_dir.mkdir(parents=True, exist_ok=True)
        controlled_cfg = cfg.eval.controlled_deformation
        output_dir = hydra_output_dir / controlled_cfg.artifact_dir
        model = _get_model(cfg)
        run_controlled_deformation_eval(
            controlled_cfg=controlled_cfg,
            data_cfg=controlled_cfg.data,
            seed=cfg.seed,
            device=cfg.device,
            model=model,
            output_dir=output_dir,
        )


if __name__ == "__main__":
    main()
