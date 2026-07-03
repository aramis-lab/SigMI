from omegaconf import OmegaConf
import torch
import torch.nn as nn

from eval.registration.metrics import (
    DeepMIMetric,
    GlobalMutualInformationMetric,
    build_metric,
)
from eval.registration.metrics.gmi import _clamp_unit_range


def _gmi_cfg():
    return OmegaConf.create(
        {
            "eval": {
                "registration": {
                    "metric": {
                        "name": "gmi",
                        "requires_checkpoint": False,
                        "kernel_type": "gaussian",
                        "num_bins": 23,
                        "sigma_ratio": 0.5,
                        "smooth_nr": 1e-7,
                        "smooth_dr": 1e-7,
                    }
                }
            }
        }
    )


def _deepmi_aggr_local_cfg():
    return OmegaConf.create(
        {
            "data": {"processing": {"patch_size": [2, 2, 2]}},
            "eval": {
                "registration": {
                    "metric": {
                        "name": "deepmi",
                        "requires_checkpoint": True,
                        "loss_mode": "aggr_local",
                        "aggr_local": {
                            "include_edge_patches": True,
                            "batch_size": 4,
                        },
                    }
                }
            },
        }
    )


class CountingEmbeddingModel(nn.Module):
    architecture = "siglip"

    def __init__(self):
        super().__init__()
        self.encode_batch_sizes = []

    def encode(self, imgs):
        self.encode_batch_sizes.append(int(imgs.shape[0]))
        flat = imgs.flatten(1)
        mean = flat.mean(dim=1)
        energy = flat.square().mean(dim=1)
        return torch.stack([mean, energy], dim=1)


def test_registration_metric_factory_builds_gmi():
    metric = build_metric(_gmi_cfg(), model=None)
    assert isinstance(metric, GlobalMutualInformationMetric)
    assert metric.name == "gmi"


def test_gmi_loss_prefers_identical_images():
    metric = GlobalMutualInformationMetric(_gmi_cfg())
    fixed = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    identical_loss = metric.loss(fixed=fixed, warped_moving=fixed)
    shifted_loss = metric.loss(fixed=fixed, warped_moving=torch.roll(fixed, shifts=1, dims=2))
    assert identical_loss < shifted_loss


def test_gmi_loss_backpropagates_to_warped_image():
    metric = GlobalMutualInformationMetric(_gmi_cfg())
    fixed = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    warped = torch.roll(fixed, shifts=1, dims=2).clone().requires_grad_(True)
    loss = metric.loss(fixed=fixed, warped_moving=warped)
    loss.backward()
    assert warped.grad is not None
    assert torch.isfinite(warped.grad).all()


def test_gmi_masked_loss_uses_valid_voxels_only():
    metric = GlobalMutualInformationMetric(_gmi_cfg())
    fixed = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    warped = torch.roll(fixed, shifts=1, dims=2)
    valid_mask = torch.zeros_like(fixed, dtype=torch.bool)
    valid_mask[:, :, :2] = True
    masked_loss = metric._masked_loss(
        fixed=fixed,
        warped_moving=warped,
        valid_mask=valid_mask,
    )
    expected_loss = metric.loss(
        fixed=fixed[valid_mask].reshape(1, 1, -1),
        warped_moving=warped[valid_mask].reshape(1, 1, -1),
    )
    assert torch.allclose(masked_loss, expected_loss)


def test_gmi_clamps_small_unit_range_overshoot():
    image = torch.tensor([[[[[-1e-6, 0.5, 1.000001]]]]], dtype=torch.float32)
    clamped = _clamp_unit_range(image)
    assert float(clamped.min()) == 0.0
    assert float(clamped.max()) == 1.0


def test_gmi_rejects_large_images_outside_unit_range():
    image = torch.tensor([[[[[-0.1, 0.5, 1.1]]]]], dtype=torch.float32)
    try:
        _clamp_unit_range(image)
    except AssertionError:
        return
    raise AssertionError("GMI should reject inputs outside [0, 1]")


def test_deepmi_aggr_local_caches_fixed_embeddings_and_keeps_moving_grad():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_aggr_local_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,)).clone().requires_grad_(True)

    loss = metric.loss(fixed=fixed, warped_moving=moving)
    loss.backward()

    assert model.encode_batch_sizes == [4, 4, 4, 4]
    assert moving.grad is not None
    assert torch.isfinite(moving.grad).all()


def test_deepmi_aggr_local_reuses_fixed_cache_for_unchanged_fixed_tensor():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_aggr_local_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,))

    metric.loss(fixed=fixed, warped_moving=moving)
    metric.loss(fixed=fixed, warped_moving=moving)

    assert model.encode_batch_sizes == [4, 4, 4, 4, 4, 4]


def test_deepmi_aggr_local_recomputes_fixed_cache_for_new_fixed_tensor():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_aggr_local_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    changed_fixed = fixed.clone()
    moving = torch.flip(fixed, dims=(2,))

    metric.loss(fixed=fixed, warped_moving=moving)
    metric.loss(fixed=changed_fixed, warped_moving=moving)

    assert model.encode_batch_sizes == [4, 4, 4, 4, 4, 4, 4, 4]


def test_deepmi_aggr_local_recomputes_fixed_cache_for_inplace_fixed_change():
    model = CountingEmbeddingModel()
    metric = DeepMIMetric(_deepmi_aggr_local_cfg(), model=model)
    fixed = torch.linspace(0.0, 1.0, 27, dtype=torch.float32).reshape(1, 1, 3, 3, 3)
    moving = torch.flip(fixed, dims=(2,))

    metric.loss(fixed=fixed, warped_moving=moving)
    fixed[:, :, 0] = fixed[:, :, 0] + 1.0
    metric.loss(fixed=fixed, warped_moving=moving)

    assert model.encode_batch_sizes == [4, 4, 4, 4, 4, 4, 4, 4]
