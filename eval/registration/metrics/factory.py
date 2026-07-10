from eval.registration.metrics.deepmi import DeepMIMetric
from eval.registration.metrics.gmi import GlobalMutualInformationMetric
from eval.registration.metrics.locor import LocorMetric
from eval.registration.metrics.ssd import SSDMetric


def build_metric(cfg, model):
    metric_name = cfg.eval.registration.metric.name
    if metric_name == "ssd":
        return SSDMetric(cfg=cfg)
    if metric_name == "deepmi":
        return DeepMIMetric(cfg=cfg, model=model)
    if metric_name == "gmi":
        return GlobalMutualInformationMetric(cfg=cfg)
    if metric_name == "locor":
        return LocorMetric(cfg=cfg)
    raise ValueError(f"Unsupported registration metric: {metric_name}")
