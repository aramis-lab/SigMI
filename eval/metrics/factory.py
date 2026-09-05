from eval.metrics.anatomix import AnatomixMetric
from eval.metrics.deepmi import DeepMIMetric
from eval.metrics.deepmi_structural_rep import DeepMIStructuralRepMetric
from eval.metrics.interface import EncodedMetric
from eval.metrics.local_ncc import LocalNCCMetric
from eval.metrics.locor import LocorMetric
from eval.metrics.mattes_mi import MattesMIMetric
from eval.metrics.mindssc import MINDSSCMetric
from eval.metrics.nmi import NMIMetric
from eval.metrics.srwcr import SRWCRMetric
from eval.metrics.ssd import SSDMetric


def build_metric(metric_cfg, model):
    metric_name = metric_cfg.name
    if metric_name == "local_ncc":
        return LocalNCCMetric(metric_cfg=metric_cfg)
    if metric_name == "mattes_mi":
        return MattesMIMetric(metric_cfg=metric_cfg)
    if metric_name == "nmi":
        return NMIMetric(metric_cfg=metric_cfg)
    if metric_name == "srwcr":
        return SRWCRMetric(metric_cfg=metric_cfg)
    if metric_name == "ssd":
        return SSDMetric(metric_cfg=metric_cfg)
    if metric_name == "deepmi":
        return DeepMIMetric(metric_cfg=metric_cfg, model=model)
    if metric_name == "deepmi_structural_rep":
        return DeepMIStructuralRepMetric(metric_cfg=metric_cfg, model=model)
    if metric_name == "locor":
        return LocorMetric(metric_cfg=metric_cfg)
    if metric_name == "mindssc":
        return MINDSSCMetric(metric_cfg=metric_cfg)
    if metric_name == "anatomix":
        return AnatomixMetric(metric_cfg=metric_cfg)
    raise ValueError(f"Unsupported evaluation metric: {metric_name}")


def build_encoded_metric(metric_cfg, model):
    """build a metric that supports independent encoding and comparison."""
    metric = build_metric(metric_cfg=metric_cfg, model=model)
    assert isinstance(metric, EncodedMetric), (
        f"metric {metric.name} does not support independent encoding"
    )
    return metric
