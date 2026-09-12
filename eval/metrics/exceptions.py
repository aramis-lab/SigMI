class EmptyMetricOverlapError(RuntimeError):
    """signal that metric evaluation has no valid spatial overlap."""


class InvalidMetricSupportError(RuntimeError):
    """signal that valid overlap cannot support the selected metric."""
