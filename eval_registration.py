import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from eval.model import load_evaluation_model
from eval.registration.evaluator import run_registration_eval
from eval.registration.solvers.factory import validate_solver_metric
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
        error_message=f"registration eval job failed | run_id={cfg.run.id}",
        finish_wandb=False,
    ):
        seed_everything(cfg)
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        validate_solver_metric(cfg.eval.registration)
        model = load_evaluation_model(
            cfg,
            metric_name=(
                None if cfg.eval.registration.metric is None
                else cfg.eval.registration.metric.name
            ),
        )
        run_registration_eval(
            registration_cfg=cfg.eval.registration,
            data_cfg=cfg.eval.registration.data,
            seed=cfg.seed,
            device=cfg.device,
            model=model,
            output_dir=output_dir / cfg.eval.registration.artifact_dir,
        )


if __name__ == "__main__":
    main()
