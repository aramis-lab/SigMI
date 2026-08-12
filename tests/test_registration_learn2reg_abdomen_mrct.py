import json
from pathlib import Path
from types import SimpleNamespace

from hydra import compose, initialize_config_dir
import nibabel as nib
import numpy as np
from omegaconf import OmegaConf
import torch

from eval.registration.datasets import RegistrationDataset
from eval.registration.evaluations.learn2reg_abdomen_mrct_2021 import (
    _folds_percent,
    aggregate,
    evaluate,
)


CONFIG_DIR = Path(__file__).parents[1] / "config"


def _save_nifti(path, values):
    nib.save(nib.Nifti1Image(values, np.eye(4)), path)


def test_learn2reg_config_uses_canonical_training_inventory():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data=learn2reg-abdomen-mrct-2021",
            ],
        )

    registration_cfg = cfg.eval.registration
    assert registration_cfg.data.metadata.generate is False
    assert registration_cfg.data.metadata.dir.endswith(
        "/ds/learn2reg_abdomen_mrct_2021"
    )
    assert registration_cfg.data.metadata.filename == "dataset_metadata.json"
    assert registration_cfg.data.metadata.file.endswith(
        "/ds/learn2reg_abdomen_mrct_2021/dataset_metadata.json"
    )
    assert registration_cfg.dataset.synthesize_moving_image is False
    assert registration_cfg.dataset.split == "val"
    assert (
        registration_cfg.evaluation.format
        == "learn2reg_abdomen_mrct_2021"
    )
    assert registration_cfg.evaluation.skip_missing_annotations is False
    modality_configs = {
        modality.name: modality
        for modality in registration_cfg.data.modalities
    }
    assert modality_configs["ct_labels"].mask_format == "none"
    assert modality_configs["mr_labels"].mask_format == "none"
    assert modality_configs["ct_roi_mask"].mask_format == "nonzero_labelmap"
    assert modality_configs["mr_roi_mask"].mask_format == "nonzero_labelmap"


def test_learn2reg_anatomix_config_uses_named_paper_split():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data="
                "learn2reg-abdomen-mrct-2021-anatomix",
            ],
        )

    assert (
        cfg.eval.registration.data.name
        == "learn2reg-abdomen-mrct-2021-anatomix"
    )
    assert cfg.eval.registration.data.metadata.file.endswith(
        "/ds/learn2reg_abdomen_mrct_2021/"
        "dataset_metadata_anatomix_split.json"
    )
    assert (
        cfg.eval.registration.data.metadata.filename
        == "dataset_metadata_anatomix_split.json"
    )


def test_learn2reg_metadata_filename_override_resolves_in_dataset_dir():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data=learn2reg-abdomen-mrct-2021",
                "eval.registration.data.metadata.filename="
                "dataset_metadata_fold_2.json",
            ],
        )

    assert cfg.eval.registration.data.metadata.file.endswith(
        "/ds/learn2reg_abdomen_mrct_2021/dataset_metadata_fold_2.json"
    )


def test_registration_benchmark_profiles_do_not_select_datasets():
    benchmark_dir = CONFIG_DIR / "ablations/registration_benchmark"
    for profile_path in benchmark_dir.glob("*.yaml"):
        profile = OmegaConf.load(profile_path)
        assert OmegaConf.select(profile, "eval.registration.dataset") is None, (
            f"registration benchmark profile selects dataset fields: "
            f"{profile_path.name}"
        )


def test_learn2reg_anatomix_benchmark_gets_dataset_selection_from_command():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data="
                "learn2reg-abdomen-mrct-2021-anatomix",
                "+ablations/registration_benchmark=convex_adam_anatomix",
                "eval.split=test",
                "eval.registration.dataset.transform_types=[provided]",
            ],
        )

    assert (
        cfg.eval.registration.data.name
        == "learn2reg-abdomen-mrct-2021-anatomix"
    )
    assert cfg.eval.registration.metric.name == "anatomix"
    assert cfg.eval.registration.solver.name == "convex_adam"
    assert cfg.eval.registration.dataset.split == "test"
    assert list(cfg.eval.registration.dataset.transform_types) == ["provided"]


def test_masked_deepmi_abdomen_profile_uses_roi_masks_and_new_checkpoint():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data="
                "learn2reg-abdomen-mrct-2021-anatomix",
                "+ablations/registration_benchmark=deepmi_masked_p03_abdomen",
                "eval.split=test",
                "eval.registration.dataset.transform_types=[provided]",
            ],
        )

    assert (
        cfg.eval.registration.data.name
        == "learn2reg-abdomen-mrct-2021-anatomix"
    )
    assert cfg.eval.registration.metric.name == "deepmi"
    assert cfg.eval.registration.metric.minimum_mask_fraction == 0.25
    assert cfg.eval.registration.metric.zero_outside_mask is True
    assert cfg.eval.registration.metric.sampling_spacing_smoothing.enabled is True
    assert cfg.eval.registration.solver.name == "locor"
    assert cfg.eval.registration.solver.use_masks is True
    assert len(cfg.eval.registration.solver.dense_stages) == 5
    assert cfg.eval.target.run_id == "20260809_011005_siglip_train_aug_masking_p03"
    assert cfg.eval.target.checkpoint_glob == "last-*.ckpt"


def test_masked_bbox_unmasked_values_profile_retains_mask_selection():
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                "data@eval.registration.data="
                "learn2reg-abdomen-mrct-2021-anatomix",
                "+ablations/registration_benchmark="
                "deepmi_masked_bbox_unmasked_values_abdomen",
                "eval.split=test",
                "eval.registration.dataset.transform_types=[provided]",
            ],
        )

    assert cfg.eval.registration.solver.use_masks is True
    assert cfg.eval.registration.metric.minimum_mask_fraction == 0.25
    assert cfg.eval.registration.metric.zero_outside_mask is False


def test_learn2reg_registration_dataset_resolves_fixed_pair_annotations(
    tmp_path,
):
    shape = (6, 5, 4)
    fixed = np.indices(shape).sum(axis=0).astype(np.float32)
    moving = fixed[::-1].copy()
    fixed_labels = np.zeros(shape, dtype=np.int16)
    moving_labels = np.zeros(shape, dtype=np.int16)
    fixed_labels[1:3, 1:3, 1:3] = 1
    moving_labels[2:4, 1:3, 1:3] = 1
    mask = np.ones(shape, dtype=np.uint8)
    paths = {}
    for name, values in (
        ("fixed", fixed),
        ("moving", moving),
        ("fixed_labels", fixed_labels),
        ("moving_labels", moving_labels),
        ("fixed_mask", mask),
        ("moving_mask", mask),
    ):
        paths[name] = tmp_path / f"{name}.nii.gz"
        _save_nifti(paths[name], values)
    metadata = {
        "registration_pairs": {
            "val": [
                {
                    "sample_id": "0002_mr_to_ct",
                    "orig_id": "0002",
                    "category": "default",
                    "transform_type": "provided",
                    "fixed_relfile": paths["fixed"].name,
                    "moving_relfile": paths["moving"].name,
                    "fixed_label_map_relfile": paths["fixed_labels"].name,
                    "moving_label_map_relfile": paths["moving_labels"].name,
                    "fixed_mask_relfile": paths["fixed_mask"].name,
                    "moving_mask_relfile": paths["moving_mask"].name,
                }
            ]
        }
    }
    metadata_path = tmp_path / "dataset_metadata.json"
    metadata_path.write_text(json.dumps(metadata))
    data_cfg = SimpleNamespace(
        root_dir=str(tmp_path),
        metadata=SimpleNamespace(
            file=str(metadata_path),
            generate=False,
            force_overwrite=False,
        ),
    )
    selection_cfg = SimpleNamespace(
        synthesize_moving_image=False,
        annotated_only=False,
        split="val",
        transform_types=["provided"],
        n_samples=None,
        sample_ids=None,
    )

    sample = RegistrationDataset(data_cfg, selection_cfg, seed=42)[0]

    assert sample["sample_id"] == "0002_mr_to_ct"
    assert sample["fixed"].shape == (1, 1, 6, 5, 4)
    assert sample["fixed_mask"].dtype == torch.bool
    assert sample["moving_mask"].all()
    assert sample["fixed_label_map"].dtype == torch.int16
    assert sample["moving_label_map"].shape == sample["fixed"].shape
    assert sample["fixed_mask"].sum() > sample["fixed_label_map"].ne(0).sum()
    assert set(sample["fixed_label_map"].unique().tolist()) == {0, 1}


def test_learn2reg_evaluation_matches_anatomix_macro_fixed_label_dice():
    labels = np.zeros((5, 5, 5), dtype=np.int16)
    labels[1:3, 1:3, 1:3] = 1
    labels[3:5, 3:5, 3:5] = 2
    moving = labels.copy()
    moving[0, 0, 0] = 3
    sample = {
        "fixed_label_map": torch.from_numpy(labels)[None, None],
        "moving_label_map": torch.from_numpy(moving)[None, None],
    }
    displacement = torch.zeros((3, 5, 5, 5), dtype=torch.float32)

    metrics = evaluate(sample, displacement)

    assert metrics["learn2reg_abdomen_mrct_dice"] == 1.0
    assert metrics["learn2reg_abdomen_mrct_initial_dice"] == 1.0
    assert metrics["learn2reg_abdomen_mrct_dice_by_label"] == {
        "1": 1.0,
        "2": 1.0,
    }
    assert metrics["learn2reg_abdomen_mrct_folds_percent"] == 0.0


def test_learn2reg_folds_match_anatomix_negative_jacobian_definition():
    displacement = np.zeros((3, 5, 5, 5), dtype=np.float32)
    displacement[0] = -2.0 * np.arange(5)[:, None, None]

    assert _folds_percent(displacement) == 100.0


def test_learn2reg_aggregate_reports_paper_comparable_statistics():
    rows = [
        {
            "learn2reg_abdomen_mrct_dice": 0.7,
            "learn2reg_abdomen_mrct_initial_dice": 0.4,
            "learn2reg_abdomen_mrct_folds_percent": 0.1,
        },
        {
            "learn2reg_abdomen_mrct_dice": 0.9,
            "learn2reg_abdomen_mrct_initial_dice": 0.5,
            "learn2reg_abdomen_mrct_folds_percent": 0.3,
        },
    ]

    results = aggregate(rows)

    assert results["learn2reg_abdomen_mrct_dice_mean"] == 0.8
    assert results["learn2reg_abdomen_mrct_dice_median"] == 0.8
    assert results["learn2reg_abdomen_mrct_folds_percent_mean"] == 0.2
