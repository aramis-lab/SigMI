from pathlib import Path

import torch

from eval.registration.metrics.interface import tensor_to_mapping


def registration_sample_mapping(sample, role, device):
    """wrap one raw registration sample image as the canonical mapping."""
    assert role in ("fixed", "moving")
    device = torch.device(device)
    image = sample[role].to(device)
    mask = sample[f"{role}_mask"]
    if mask is not None:
        mask = mask.to(device)
    return tensor_to_mapping(
        image=image,
        mask=mask,
        spacing_xyz=sample["spacing_xyz"],
    )


def preprocess_metric_inputs(metric, sample, device):
    """wrap native inputs and delegate mapping preprocessing to the metric."""
    fixed = registration_sample_mapping(sample, role="fixed", device=device)
    moving = registration_sample_mapping(sample, role="moving", device=device)
    return (
        metric.preprocess(fixed, role="fixed"),
        metric.preprocess(moving, role="moving"),
    )


def metric_stage_visualization_dir(
    sample_dir,
    stage_name,
    direction_index=None,
):
    """create the solver-owned directory for one metric stage snapshot."""
    if sample_dir is None:
        return None
    path = Path(sample_dir) / "metric_stages" / str(stage_name)
    if direction_index is not None:
        path = path / f"direction_{int(direction_index)}"
    path.mkdir(parents=True, exist_ok=False)
    return path


class RegistrationSolver:
    """base interface for optimizers that estimate reference-to-moving warps."""

    name = "base"

    def register(self, metric, sample, sample_dir):
        """estimate a transform for one registration sample.

        implementations own the optimization loop and call metrics exclusively
        with coordinate-aware mappings. outputs use the evaluator's tensor
        displacement convention.
        """
        raise NotImplementedError
