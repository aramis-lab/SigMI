from eval.registration.metrics.anatomix import AnatomixMetric
from eval.registration.metrics.deepmi import DeepMIMetric
from eval.registration.metrics.locor import LocorMetric
from eval.registration.metrics.mindssc import MINDSSCMetric
from eval.registration.metrics.ssd import SSDMetric


def build_metric(metric_cfg, model):
    metric_name = metric_cfg.name
    if metric_name == "ssd":
        return SSDMetric(metric_cfg=metric_cfg)
    if metric_name == "deepmi":
        return DeepMIMetric(metric_cfg=metric_cfg, model=model)
    if metric_name == "locor":
        return LocorMetric(metric_cfg=metric_cfg)
    if metric_name == "mindssc":
        return MINDSSCMetric(metric_cfg=metric_cfg)
    if metric_name == "anatomix":
        return AnatomixMetric(metric_cfg=metric_cfg)
    raise ValueError(f"Unsupported registration metric: {metric_name}")
