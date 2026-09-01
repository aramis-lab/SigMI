import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from eval.registration.evaluations.curious2018 import (
    aggregate,
    evaluate,
)
from utils.scripts.convert_curious2018_metadata import (
    _CASE_IDS,
    convert_curious2018_metadata,
)
from utils.scripts.create_registration_folds import (
    create_registration_folds,
)


def _save_nifti(path, shape, affine):
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    nib.save(nib.Nifti1Image(values, affine), path)


def _write_tag(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "MNI Tag Point File\n"
        "Volumes = 2;\n"
        "% MRI-beforeUS landmarks\n"
        "\n"
        "Points =\n"
        ' 2.0 3.0 4.0 3.0 3.0 4.0 ""\n'
        ' 3.0 4.0 5.0 4.0 4.0 5.0 "";\n'
    )


def _write_resect_fixture(root):
    affine = np.eye(4, dtype=np.float64)
    for case_id in _CASE_IDS:
        case_name = f"Case{case_id}"
        case_root = root / "RESECT" / "NIFTI" / case_name
        _save_nifti(
            case_root / "MRI" / f"{case_name}-FLAIR.nii.gz",
            shape=(8, 9, 10),
            affine=affine,
        )
        _save_nifti(
            case_root / "US" / f"{case_name}-US-before.nii.gz",
            shape=(5, 6, 7),
            affine=affine,
        )
        _write_tag(
            case_root
            / "Landmarks"
            / f"{case_name}-MRI-beforeUS.tag"
        )


def test_curious2018_converter_and_four_two_case_folds(tmp_path):
    _write_resect_fixture(tmp_path)
    metadata_path = tmp_path / "dataset_metadata.json"

    metadata = convert_curious2018_metadata(
        root=tmp_path,
        output_path=metadata_path,
    )

    pairs = metadata["registration_pairs"]["train"]
    assert metadata["total_n_samples"] == 22
    assert len(pairs) == 22
    assert metadata["registration_pairs"]["val"] == []
    assert metadata["registration_pairs"]["test"] == []
    assert pairs[0]["sample_id"] == "Case1-FLAIR--Case1-US-before"
    assert pairs[-1]["sample_id"] == "Case27-FLAIR--Case27-US-before"
    assert pairs[0]["moving_resampled_to_fixed_grid"] is True
    assert len(pairs[0]["reference_landmarks_world"]) == 2
    fixed = nib.load(tmp_path / pairs[0]["fixed_relfile"])
    moving = nib.load(tmp_path / pairs[0]["moving_relfile"])
    assert moving.shape == fixed.shape
    np.testing.assert_allclose(moving.affine, fixed.affine)

    fold_paths = create_registration_folds(
        metadata_path=metadata_path,
        source_split="train",
        n_folds=11,
        excluded_categories=[],
        max_folds=4,
    )

    assert len(fold_paths) == 4
    expected_validation_ids = [
        ["Case1-FLAIR--Case1-US-before", "Case15-FLAIR--Case15-US-before"],
        ["Case2-FLAIR--Case2-US-before", "Case16-FLAIR--Case16-US-before"],
        ["Case3-FLAIR--Case3-US-before", "Case17-FLAIR--Case17-US-before"],
        ["Case4-FLAIR--Case4-US-before", "Case18-FLAIR--Case18-US-before"],
    ]
    for fold_index, fold_path in enumerate(fold_paths):
        fold = json.loads(fold_path.read_text())
        validation_pairs = fold["registration_pairs"]["val"]
        test_pairs = fold["registration_pairs"]["test"]
        assert len(validation_pairs) == 2
        assert len(test_pairs) == 20
        assert [pair["sample_id"] for pair in validation_pairs] == (
            expected_validation_ids[fold_index]
        )
        assert fold["registration_pairs"]["train"] == []
        assert fold["registration_fold"]["n_folds"] == 11
        assert fold["registration_fold"]["n_generated_folds"] == 4


def test_curious2018_evaluator_transforms_mri_world_points_to_us():
    shape = (8, 9, 10)
    affine = torch.diag(
        torch.tensor([1.5, 2.0, 2.5, 1.0], dtype=torch.float64)
    )
    reference_world = torch.tensor(
        [[3.0, 6.0, 10.0], [4.5, 8.0, 12.5]],
        dtype=torch.float64,
    )
    target_world = reference_world + torch.tensor(
        [1.5, 0.0, 0.0],
        dtype=torch.float64,
    )
    displacement = torch.zeros((3, *shape), dtype=torch.float32)
    displacement[0] = 1.0
    sample = {
        "fixed_nifti_affine": affine,
        "reference_landmarks": torch.zeros((2, 3)),
        "target_landmarks": torch.zeros((2, 3)),
        "metadata": {
            "reference_landmarks_world": reference_world.tolist(),
            "target_landmarks_world": target_world.tolist(),
            "moving_resampled_to_fixed_grid": True,
        },
    }

    metrics = evaluate(sample, displacement)

    assert metrics["curious2018_initial_tre_mean_mm"] == pytest.approx(1.5)
    assert metrics["curious2018_tre_mean_mm"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["curious2018_tre_detailed_mm"] == pytest.approx(
        [0.0, 0.0],
        abs=1e-5,
    )
    assert metrics["curious2018_n_landmarks"] == 2


def test_curious2018_aggregate_matches_published_training_summary():
    case_means = [
        1.819567,
        5.675531,
        9.577222,
        2.985953,
        12.019083,
        3.269697,
        1.818951,
        2.634421,
        19.679327,
        4.571605,
        3.032193,
        3.211534,
        3.390850,
        6.393910,
        3.560379,
        3.280468,
        4.546307,
        7.010242,
        1.101096,
        10.060074,
        2.833871,
        5.756008,
    ]
    rows = [
        {
            "curious2018_initial_tre_mean_mm": value,
            "curious2018_tre_mean_mm": value,
            "curious2018_tre_mean_improvement_mm": 0.0,
            "curious2018_n_landmarks": 1,
        }
        for value in case_means
    ]

    metrics = aggregate(rows)

    assert metrics["curious2018_initial_tre_mean_mm"] == pytest.approx(
        5.374013,
        abs=1e-6,
    )
    assert metrics["curious2018_initial_tre_mean_mm_std"] == pytest.approx(
        4.271126,
        abs=1e-6,
    )
    assert round(metrics["curious2018_initial_tre_mean_mm"], 2) == 5.37
    assert round(metrics["curious2018_initial_tre_mean_mm_std"], 2) == 4.27
    assert metrics["curious2018_num_cases"] == 22


@pytest.mark.parametrize(
    ("profile", "metric", "solver"),
    [
        (
            "curious2018_remind_convex_adam_mindssc",
            "mindssc",
            "convex_adam",
        ),
        (
            "curious2018_remind_multires_svf_locor",
            "locor",
            "multires_svf",
        ),
        (
            "curious2018_remind_convex_adam_deepmi_bs32_100k",
            "deepmi",
            "convex_adam",
        ),
        (
            "curious2018_remind_multires_svf_deepmi_bs32_100k",
            "deepmi",
            "multires_svf",
        ),
    ],
)
def test_curious2018_fold0_profiles_compose(profile, metric, solver):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="pipeline",
            overrides=[
                "run.name=test",
                f"+ablations/registration_comparison={profile}",
            ],
        )

    registration_cfg = cfg.eval.registration
    assert registration_cfg.data.name == "curious2018"
    assert registration_cfg.data.metadata.filename == (
        "dataset_metadata_fold_0.json"
    )
    assert registration_cfg.dataset.split == "val"
    assert registration_cfg.dataset.n_samples is None
    assert registration_cfg.evaluation.format == "curious2018"
    assert registration_cfg.metric.name == metric
    assert registration_cfg.solver.name == solver
    assert registration_cfg.visualization.max_samples == 5
    if metric == "deepmi":
        assert cfg.eval.target.run_id == (
            "20260820_233456_fullyconv_siglip_100k"
        )
        assert cfg.eval.target.checkpoint_glob == "last-100000.ckpt"
