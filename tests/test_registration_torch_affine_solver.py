from omegaconf import OmegaConf
import torch

from eval.registration.metrics.interface import RegistrationMetric
from eval.registration.solvers.torch_affine import TorchAffineSolver


class MeanIntensityMetric(RegistrationMetric):
    name = "mean_intensity"

    def __init__(self):
        self.scale = 1.0

    def loss(self, fixed, warped_moving):
        return -self.scale * warped_moving.mean()


def test_torch_affine_clamps_delta_updates():
    cfg = OmegaConf.create(
        {
            "device": "cpu",
            "eval": {
                "registration": {
                    "solver": {
                        "n_steps": 3,
                        "learning_rate": 1.0,
                        "affine_regularization": 0.0,
                        "delta_clamp_abs": 0.01,
                    },
                    "visualization": {"step_indices": []},
                }
            },
        }
    )
    moving = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    sample = {
        "sample_id": "clamp_test",
        "fixed": torch.zeros_like(moving),
        "moving": moving,
    }

    solution = TorchAffineSolver().register(
        cfg=cfg,
        metric=MeanIntensityMetric(),
        sample=sample,
        sample_dir=None,
    )

    delta = solution["affine"][:3] - torch.eye(4, dtype=torch.float32)[:3]
    assert torch.all(delta.abs() <= 0.010001)
