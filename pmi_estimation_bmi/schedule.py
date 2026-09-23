"""the same explicit fit schedule drives training and artifact aggregation."""


def fit_schedule(cfg):
    assert set(cfg.batch_sweep_methods) <= set(cfg.methods)
    assert cfg.baseline_batch_size in cfg.batch_sizes
    for batch in cfg.batch_sizes:
        for method in cfg.methods:
            if method in cfg.batch_sweep_methods or batch == cfg.baseline_batch_size:
                yield batch, method
