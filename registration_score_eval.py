import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from eval.registration_score.analysis import analyze, apply_thresholds, fit_thresholds
from eval.registration_score.clusters import analyze_clusters
from eval.registration_score.runner import collect
from eval.registration_score.visualization import visualize


logger = logging.getLogger(__name__)
OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


@hydra.main(version_base="1.3", config_path=str(Path(__file__).parent / "config"), config_name="pipeline")
def main(cfg):
    """collect independent local scores or analyze a frozen collection."""
    actions = {
        "collect": collect,
        "analyze": analyze, "fit": fit_thresholds, "apply": apply_thresholds,
        "clusters": analyze_clusters, "visualize": visualize,
    }
    logger.info(f"Registration score evaluation mode={cfg.eval.registration_score.mode} split={cfg.eval.registration_score.registration.config.dataset.split}")
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    actions[cfg.eval.registration_score.mode](cfg, output_dir)


if __name__ == "__main__":
    main()
