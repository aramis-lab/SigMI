from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest
import torch

from eval.registration.datasets import _modality_masks


CONFIG_DIR = Path(__file__).parents[1] / "config"


@pytest.mark.parametrize("dataset", ["resect", "trusted"])
def test_us_only_roi_matches_pooled_nonzero_recipe(dataset):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        data = compose(config_name=f"data/{dataset}").data
    assert data.registration_integration.use_masks is True
    structural, ultrasound = data.modalities
    assert structural.mask_format == "none"
    assert ultrasound.mask_format == "pooled_nonzero"
    assert ultrasound.mask_pool_size == 6
    assert ultrasound.mask_pool_threshold == 0.5
    fixed = torch.ones((1, 1, 13, 14, 15))
    moving = torch.zeros_like(fixed)
    moving[..., :6, :6, :6] = 1
    moving[..., 6:12, :6, :3] = 1  # exactly half occupied must be excluded
    row = {"fixed_modality_id": structural.code, "moving_modality_id": ultrasound.code}
    fixed_mask, moving_mask = _modality_masks(data, row, fixed, moving)
    assert fixed_mask.dtype == torch.bool
    assert fixed_mask.shape == fixed.shape
    assert fixed_mask.all()
    expected = torch.zeros_like(moving, dtype=torch.bool)
    expected[..., :6, :6, :6] = True
    assert torch.equal(moving_mask, expected)


@pytest.mark.parametrize("dataset", ["lumir", "abdomen"])
def test_non_us_datasets_disable_registration_masks(dataset):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        data = compose(config_name=f"data/{dataset}").data
    assert data.registration_integration.use_masks is False
