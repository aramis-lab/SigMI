from pathlib import Path


def maybe_create_metric_stage_visualization_dir(
    sample_dir,
    stage_name,
    direction_index=None,
):
    """create a solver-stage metric artifact directory when requested."""
    if sample_dir is None:
        return None
    path = Path(sample_dir) / "metric_stages" / str(stage_name)
    if direction_index is not None:
        path = path / f"direction_{int(direction_index)}"
    path.mkdir(parents=True, exist_ok=False)
    return path
