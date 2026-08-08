import json

import pytest
import torch

from train.log import log_batch_viz


def test_batch_viz_logs_variant_modality_and_deformation_context(tmp_path):
    batch = {
        "c1": torch.zeros((2, 1, 4, 4, 4)),
        "c2": torch.ones((2, 1, 4, 4, 4)),
        "id": torch.tensor([11, 22]),
        "spacing": torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]),
        "variant": ["FLAIR", "T2-T1GD"],
        "modality_c1": ["flair", "t2"],
        "modality_c2": ["us_0p3", "us_1p0"],
        "deform_sigma": torch.tensor([0.4, 0.6]),
        "deform_key_idx": torch.tensor([0, 1]),
        "mask_scenario": torch.tensor([0, 1]),
        "mask_applied_to": torch.tensor([3, 2]),
        "mask_valid_fraction_c1": torch.tensor([0.75, 1.0]),
        "mask_valid_fraction_c2": torch.tensor([0.75, 0.6]),
    }
    samplewise_info = {
        "indices_1": torch.tensor([0, 1, 0, 1]),
        "indices_2": torch.tensor([0, 1, 1, 0]),
        "metrics": {"label": torch.tensor([1.0, 1.0, 0.0, 0.0])},
    }

    log_batch_viz(
        samplewise_info=samplewise_info,
        batch=batch,
        key_prefix="train/batch_viz",
        wandb_run=None,
        global_step=7,
        iteration=13,
        max_samples=1,
        local_dir=tmp_path,
    )

    output_dir = tmp_path / "train" / "step_000007_iter_000013"
    positive = json.loads((output_dir / "pair_00_positive.json").read_text())
    negative = json.loads((output_dir / "pair_01_negative.json").read_text())

    assert positive["variant_1"] == "FLAIR"
    assert positive["variant_2"] == "FLAIR"
    assert positive["modality_c1"] == "flair"
    assert positive["modality_c2"] == "us_0p3"
    assert positive["mask_applied_1"] is True
    assert positive["mask_applied_2"] is True
    assert positive["mask_type_1"] == "same_both"
    assert positive["mask_type_2"] == "same_both"
    assert positive["mask_valid_fraction_1"] == pytest.approx(0.75)
    assert positive["mask_valid_fraction_2"] == pytest.approx(0.75)
    assert positive["deform_sigma_1"] == pytest.approx(0.4)
    assert positive["deform_sigma_2"] == pytest.approx(0.4)
    assert positive["deformed_side_1"] == positive["deformed_side_2"] == "c1"
    assert positive["volume_1_deformed"] is True
    assert positive["volume_2_deformed"] is False

    assert negative["variant_1"] == "FLAIR"
    assert negative["variant_2"] == "T2-T1GD"
    assert negative["modality_c1"] == "flair"
    assert negative["modality_c2"] == "us_1p0"
    assert negative["mask_applied_1"] is True
    assert negative["mask_applied_2"] is True
    assert negative["mask_type_1"] == "same_both"
    assert negative["mask_type_2"] == "one"
    assert negative["mask_valid_fraction_1"] == pytest.approx(0.75)
    assert negative["mask_valid_fraction_2"] == pytest.approx(0.6)
    assert negative["deformed_side_1"] == "c1"
    assert negative["deformed_side_2"] == "c2"
    assert negative["volume_1_deformed"] is True
    assert negative["volume_2_deformed"] is True


def test_batch_viz_logs_absent_deformation_for_default_pipeline(tmp_path):
    batch = {
        "c1": torch.zeros((2, 1, 4, 4, 4)),
        "c2": torch.ones((2, 1, 4, 4, 4)),
        "id": torch.tensor([11, 22]),
        "spacing": torch.ones((2, 3)),
        "variant": ["FLAIR", "T2"],
        "modality_c1": ["flair", "t2"],
        "modality_c2": ["us_0p3", "us_1p0"],
    }
    samplewise_info = {
        "indices_1": torch.tensor([0, 1, 0]),
        "indices_2": torch.tensor([0, 1, 1]),
        "metrics": {"label": torch.tensor([1.0, 1.0, 0.0])},
    }

    log_batch_viz(
        samplewise_info=samplewise_info,
        batch=batch,
        key_prefix="train/batch_viz",
        wandb_run=None,
        global_step=7,
        iteration=13,
        max_samples=1,
        local_dir=tmp_path,
    )

    output_dir = tmp_path / "train" / "step_000007_iter_000013"
    positive = json.loads((output_dir / "pair_00_positive.json").read_text())

    assert positive["deform_sigma_1"] is None
    assert positive["deform_sigma_2"] is None
    assert positive["deformed_side_1"] is None
    assert positive["deformed_side_2"] is None
    assert positive["volume_1_deformed"] is False
    assert positive["volume_2_deformed"] is False
    assert positive["mask_applied_1"] is False
    assert positive["mask_applied_2"] is False
    assert positive["mask_type_1"] is None
    assert positive["mask_type_2"] is None
    assert positive["mask_valid_fraction_1"] == pytest.approx(1.0)
    assert positive["mask_valid_fraction_2"] == pytest.approx(1.0)


def test_batch_viz_names_direct_deformed_pair_as_negative(tmp_path):
    batch = {
        "c1": torch.zeros((2, 1, 4, 4, 4)),
        "c2": torch.ones((2, 1, 4, 4, 4)),
        "id": torch.tensor([11, 11]),
        "spacing": torch.ones((2, 3)),
        "variant": ["default", "default"],
        "modality_c1": ["c1", "c1"],
        "modality_c2": ["c2", "c2"],
        "deform_sigma": torch.tensor([0.0, 0.8]),
        "deform_key_idx": torch.tensor([0, 1]),
    }
    samplewise_info = {
        "indices_1": torch.tensor([0, 1, 0]),
        "indices_2": torch.tensor([0, 1, 1]),
        "metrics": {"label": torch.tensor([1.0, 0.0, 0.0])},
    }

    log_batch_viz(
        samplewise_info=samplewise_info,
        batch=batch,
        key_prefix="train/batch_viz",
        wandb_run=None,
        global_step=7,
        iteration=13,
        max_samples=2,
        local_dir=tmp_path,
    )

    output_dir = tmp_path / "train" / "step_000007_iter_000013"
    metadata_path = output_dir / "pair_01_deformed_negative.json"
    metadata = json.loads(metadata_path.read_text())

    assert metadata["pair_type"] == "deformed_negative"
    assert metadata["label"] == 0.0
    assert metadata["volume_1_deformed"] is False
    assert metadata["volume_2_deformed"] is True
    assert (output_dir / "pair_01_deformed_negative.png").exists()
