import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from eval.registration.controlled_deformation_evaluator import (
    run_controlled_deformation_eval,
)
from eval.model import load_evaluation_model
from utils.determinism import seed_everything
from utils.runtime import log_traceback_and_finish_wandb


logger = logging.getLogger(__name__)

OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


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
        model = load_evaluation_model(
            cfg,
            requires_checkpoint=controlled_cfg.metric.requires_checkpoint,
        )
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
