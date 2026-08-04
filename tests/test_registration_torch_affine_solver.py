from omegaconf import OmegaConf
import torch

from eval.registration.metrics.interface import RegistrationMetric, mapping_values
from eval.registration.solvers.torch_affine import TorchAffineSolver


class MeanIntensityMetric(RegistrationMetric):
    name = "mean_intensity"

    def __init__(self):
        self.scale = 1.0

    def loss(self, fixed, warped_moving, cache_key=0):
        _ = fixed, cache_key
        return -self.scale * mapping_values(warped_moving).mean(), 1


def test_torch_affine_clamps_delta_updates():
    cfg = OmegaConf.create(
        {
            "solver": {
                "n_steps": 3,
                "learning_rate": 1.0,
                "affine_regularization": 0.0,
                "delta_clamp_abs": 0.01,
            },
            "visualization": {"step_indices": [0]},
        }
    )
    moving = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    sample = {
        "sample_id": "clamp_test",
        "fixed": moving.clone(),
        "moving": moving,
        "fixed_mask": None,
        "moving_mask": None,
        "spacing_xyz": torch.ones(3),
    }

    solution = TorchAffineSolver(registration_cfg=cfg, device="cpu").register(
        metric=MeanIntensityMetric(),
        sample=sample,
        sample_dir=None,
    )

    delta = solution["affine"][:3] - torch.eye(4, dtype=torch.float32)[:3]
    assert torch.all(delta.abs() <= 0.010001)
    assert solution["mean_original_resolution_patch_count"] == 1.0
    assert solution["debug_warped"][0]["displacement"].shape == (3, 4, 4, 4)
