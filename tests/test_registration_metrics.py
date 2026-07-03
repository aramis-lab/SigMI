from omegaconf import OmegaConf
import torch

from eval.registration.metrics import GlobalMutualInformationMetric, build_metric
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
