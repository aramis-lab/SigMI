import logging
from pathlib import Path

import hydra
import wandb
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from data.dataset import create_metadata
from eval.cbr import (
    run_cbr_eval,
)
from utils.checkpoint import load_discriminator_from_snapshot
from utils.determinism import seed_everything
from utils.runtime import log_traceback_and_finish_wandb


logger = logging.getLogger(__name__)

OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def _get_wandb_run(cfg):
    wandb_kwargs = OmegaConf.to_container(cfg.wandb, resolve=True)
    del wandb_kwargs["enabled"]
    del wandb_kwargs["version"]

    if HydraConfig.get().mode.name == "MULTIRUN":
        job_num = HydraConfig.get().job.num
        wandb_kwargs["name"] = f"{wandb_kwargs['name']}_{job_num}"
        wandb_kwargs["id"] = f"{wandb_kwargs['id']}_{job_num}"

    wandb_kwargs["group"] = cfg.eval.target.run_id
    wandb_kwargs["job_type"] = "cbr_eval"
    wandb_kwargs["tags"] = list(cfg.eval.cbr.wandb_tags)

    return wandb.init(
        **wandb_kwargs,
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def _get_model(cfg):
    """
    instantiate discriminator using code snapshot and config from training run
    """
    checkpoint_root = Path(cfg.eval.target.checkpoint_dir)
    checkpoint_paths = list(checkpoint_root.glob(cfg.eval.target.checkpoint_glob))
    assert len(checkpoint_paths) == 1, "checkpoint glob should result in one match"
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


@hydra.main(version_base="1.3", config_path=str(Path(__file__).parent / "config"), config_name="pipeline")
def main(cfg):
    with log_traceback_and_finish_wandb(
        logger=logger,
        error_message=f"CBR eval job failed | run_id={cfg.run.id}",
        finish_wandb=cfg.wandb.enabled,
    ):
        seed_everything(cfg)
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # dataset metadata
        data_cfg = cfg.eval.cbr.data
        metadata_path = Path(data_cfg.metadata.file)
        if data_cfg.metadata.force_overwrite or not metadata_path.exists():
            create_metadata(
                data_cfg,
                seed=cfg.seed,
                metadata_path=metadata_path,
            )

        wandb_run = _get_wandb_run(cfg) if cfg.wandb.enabled else None
        model = _get_model(cfg)

        run_cbr_eval(
            cfg=cfg,
            model=model,
            metadata_path=metadata_path,
            wandb_run=wandb_run,
            output_dir=output_dir,
        )


if __name__ == "__main__":
    main()
