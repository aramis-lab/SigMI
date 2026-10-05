import logging
from pathlib import Path

import torch.nn.functional as F

from eval.metrics.sigmi import SigMIMetric
from utils.checkpoint import load_discriminator_from_snapshot


logger = logging.getLogger(__name__)


def _load_checkpoint(metric_cfg):
    """load the latest numbered last checkpoint from one infonce run."""
    checkpoint_path = max(
        Path(metric_cfg.checkpoint_dir).glob(metric_cfg.checkpoint_glob),
        key=lambda path: int(path.stem.removeprefix("last-")),
    )
    logger.info(f"Using InfoNCE checkpoint: {checkpoint_path}")
    return load_discriminator_from_snapshot(
        snapshot_path=Path(metric_cfg.snapshot_dir),
        checkpoint_path=checkpoint_path,
        config_path=Path(metric_cfg.config_path),
    )


class InfoNCEMetric(SigMIMetric):
    """use frozen infonce embeddings as a temperature-scaled dot-product metric."""

    name = "infonce"
    cost_volume_kinds = ("negative_dot_product",)

    def __init__(self, metric_cfg, model):
        if model is None:
            model = _load_checkpoint(metric_cfg)
        super().__init__(metric_cfg=metric_cfg, model=model)
        assert self.model.loss == "infonce", "infonce requires an InfoNCE checkpoint"

    def _similarity(self, fixed_features, moving_features):
        """match training's normalized dot products without bias or PMI correction."""
        fixed_features = F.normalize(fixed_features.float(), dim=1)
        moving_features = F.normalize(moving_features.float(), dim=1)
        dot_product = (fixed_features * moving_features).sum(dim=1, keepdim=True)
        return self.model.siglip_temp.float() * dot_product
