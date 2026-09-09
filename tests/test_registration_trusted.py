import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from data.dataset import pooled_nonzero_mask
from data.registration_transforms import load_foreground_mask
from eval.registration.datasets import RegistrationDataset
from eval.registration.evaluations.trusted import aggregate, evaluate, landmark_tre, mask_metrics
from eval.registration.solvers.factory import build_solver
from eval.registration.evaluator import run_registration_eval
from eval.registration.slicer_export import _unregistered_state, _trusted_landmark_payload
from eval.metrics.factory import build_metric
from utils.scripts.preprocess_trusted import (
    OFFICIAL_FOLDS,
    ct_grid,
    prepare_pair,
    preprocess_trusted,
    ultrasound_acquisition_support,
)


def save_image(path, values, affine):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(values, affine), path)


def save_text(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, values)


def release_pair(root, kidney):
    patient = kidney[:-1]
    ct_affine = np.diag([-0.8, -1.1, 1.3, 1.])
    ct_affine[:3, 3] = [40, 50, -20]
    us_affine = np.diag([-1.5, -1.5, 1.5, 1.])
    ct_mask = np.zeros((24, 28, 32), dtype=np.uint8)
    ct_mask[3:10, 8:20, 10:22] = 255
    ct_mask[15:22, 8:20, 10:22] = 255
    us_mask = np.zeros((24, 28, 14), dtype=np.uint8)
    us_mask[7:14, 8:16, 4:9] = 255
    us_values = np.zeros_like(us_mask, dtype=np.float32)
    us_values[1:23, 1:27, :2] = 2
    us_values[10:14, 10:18, 2] = 1
    us_values[4:20, 4:24, 3:] = 1
    save_image(root / f"CT_DATA/CT_images/{patient}_imgCT.nii.gz", ct_mask.astype(np.float32), ct_affine)
    save_image(root / f"CT_DATA/CT_masks/GT_estimated_masksCT/{patient}_maskCT.nii.gz", ct_mask, ct_affine)
    save_image(root / f"US_DATA/US_images/{kidney}_imgUS.nii.gz", us_values, us_affine)
    save_image(root / f"US_DATA/US_masks/GT_estimated_masksUS/{kidney}_maskUS.nii.gz", us_mask, us_affine)
    us = nib.affines.apply_affine(us_affine, np.array([[10,12,6], [9,12,6], [11,12,6], [10,13,6], [10,12,7], [10,11,6], [10,12,5]]))
    target = nib.affines.apply_affine(ct_affine, [6 if kidney[-1] == "L" else 18, 14, 16])
    initial = np.diag([1.2, 1.2, 1.2, 1.])
    initial[:3, 3] = target - initial[:3, :3] @ us[0]
    back = np.eye(4)
    back[:3, 3] = ct_affine[:3, 3]
    ct = nib.affines.apply_affine(np.linalg.inv(back) @ initial, us)
    save_text(root / f"CT_DATA/CT_tbackldk_transforms/{patient}tbackldk.txt", back)
    save_text(root / f"CT_DATA/CT_landmarks/GT_estimated_ldksCT/{kidney}_ldkCT.txt", ct)
    save_text(root / f"CT_DATA/CT_landmarks_inimg/GT_estimated_ldksCT/{kidney}_ldkCT.txt", nib.affines.apply_affine(back, ct))
    save_text(root / f"US_DATA/US_landmarks/GT_estimated_ldksUS/{kidney}_ldkUS.txt", us)
    for noise in (0, 2):
        for repetition in range(1 if noise == 0 else 5):
            transform = np.linalg.inv(back) @ initial
            transform[0, 3] += repetition * 0.1
            save_text(root / f"Initial_Transforms_from_noisy_landmarks/ldks_transforms_std{noise}.0/{kidney}Tinit{repetition}.txt", transform)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    base = tmp_path_factory.mktemp("trusted")
    root, output = base / "release", base / "prepared"
    for fold in OFFICIAL_FOLDS:
        for kidney in fold:
            release_pair(root, kidney)
    (root / "README.txt").write_text("\n".join(f"US_cv{i} = {list(fold)!r}" for i, fold in enumerate(OFFICIAL_FOLDS, 1)))
    rows = preprocess_trusted(root, output)
    return root, output, rows


def config(output, solver="multires_svf"):
    OmegaConf.register_new_resolver("oc.eval", eval, replace=True)
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "config"), version_base="1.3"):
        cfg = compose(config_name="pipeline", overrides=["data@eval.registration.data=trusted", f"eval/registration/solver={solver}", "device=cpu", "run.name=trusted_test"])
    cfg.eval.registration.data.root_dir = str(output)
    cfg.eval.registration.data.metadata.dir = str(output)
    cfg.eval.registration.data.metadata.filename = "dataset_metadata.json"
    if solver == "multires_svf":
        cfg.eval.registration.solver.initial.n_iterations = 1
        cfg.eval.registration.solver.dense_stages = []
    elif solver == "convex_adam":
        cfg.eval.registration.solver.dtype = "float32"
        cfg.eval.registration.solver.grid_spacing = 2
        cfg.eval.registration.solver.displacement_half_width = 1
        cfg.eval.registration.solver.n_iterations = 1
        cfg.eval.registration.solver.inverse_consistency_iterations = 1
    else:
        cfg.eval.registration.solver.iterations = [1]
        cfg.eval.registration.solver.shrink_factors = [1]
        cfg.eval.registration.solver.smoothing_sigmas = [0]
        cfg.eval.registration.solver.verbose = False
        cfg.eval.registration.solver.metric.name = "mean_squares"
        cfg.eval.registration.solver.metric.parameter = 1
        cfg.eval.registration.solver.metric.sampling_fraction = 1.0
    cfg.eval.registration.visualization.step_indices = []
    return cfg.eval.registration


def test_full_and_official_splits(prepared):
    _, output, rows = prepared
    assert len(rows) == 59
    custom = json.loads((output / "dataset_metadata.json").read_text())
    val, test = custom["registration_pairs"]["val"], custom["registration_pairs"]["test"]
    assert (len(val), len(test)) == (12, 47)
    assert not {r["orig_id"] for r in val} & {r["orig_id"] for r in test}
    all_test = []
    for fold, count in enumerate((12, 10, 13, 12, 12), 1):
        data = json.loads((output / f"dataset_fold{fold}.json").read_text())
        pairs = data["registration_pairs"]
        assert len(pairs["test"]) == count and not pairs["val"]
        assert not {r["orig_id"] for r in pairs["train"]} & {r["orig_id"] for r in pairs["test"]}
        all_test.extend(r["sample_id"] for r in pairs["test"])
    assert len(set(all_test)) == 59
    assert (output / "COMPLETE.json").is_file()
    root = prepared[0]
    native = nib.load(root / "CT_DATA/CT_images/263_imgCT.nii.gz")
    saved = nib.load(output / rows[0]["fixed_relfile"])
    assert saved.shape == (11, 16, 22)
    np.testing.assert_allclose(saved.affine[:3, 3], native.affine[:3, 3])
    np.testing.assert_allclose(saved.affine[:3, :3], np.diag([-2., -2., 2.]))
    np.testing.assert_allclose(rows[0]["spacing_mm"], [2., 2., 2.])
    assert custom["source"]["spacing_mm"] == 2.0
    assert rows[0]["us_preview_slices_removed"] == 2
    for relfile in ("moving_relfile", "fixed_label_map_relfile", "moving_label_map_relfile", "fixed_mask_relfile", "moving_mask_relfile"):
        image = nib.load(output / rows[0][relfile])
        assert image.shape == saved.shape
        np.testing.assert_array_equal(image.affine, saved.affine)


def test_ultrasound_acquisition_support_removes_display_graphics():
    values = np.zeros((64, 72, 8), dtype=np.uint8)
    values[8:56, 12:62, :3] = 20
    values[28:36, 30:42, 3] = 20
    values[12:52, 16:58, 4:] = 20
    values[25:35, 30:40, 4:] = 0
    values[2:8, 3:9, :] = 255
    values[3:61, 68, :] = 255
    support, sweep_start = ultrasound_acquisition_support(values)
    assert sweep_start == 3
    assert support.shape == values.shape[:2]
    assert support[20, 20]
    assert support[30, 35]
    assert not support[4, 5]
    assert not support[30, 68]


def test_loading_geometry_tre_and_noise(prepared, tmp_path):
    root, output, _ = prepared
    cfg = config(output)
    sample = RegistrationDataset(cfg.data, cfg.dataset, 42)[0]
    assert sample["fixed"].shape == sample["moving"].shape
    assert sample["fixed_label_map"].sum() < sample["fixed_mask"].sum()
    field = torch.zeros(3, *sample["fixed"].shape[2:])
    result = evaluate(sample, field)
    assert result["trusted_tre_mm"] < 1e-5
    assert result["trusted_dice_improvement"] == 0
    field[0] = 1
    result = evaluate(sample, field)
    # One 2-mm prepared CT voxel is 2/1.2 mm in native US.
    assert result["trusted_tre_mm"] == pytest.approx(2 / 1.2, abs=1e-5)
    for repetition in range(5):
        row = prepare_pair(root, tmp_path, "263R", 1, repetition, 2)
        assert row["repetition"] == repetition and row["noise_std_mm"] == 2
    assert len(list((tmp_path / "cases").iterdir())) == 5


def test_mask_metrics_known_translation_and_empty():
    fixed = np.zeros((9, 11, 13), bool)
    moving = fixed.copy()
    fixed[3, 4, 5] = True
    moving[4, 4, 5] = True
    values = mask_metrics(fixed, moving, (2., 3., 4.))
    assert values == {"dice": 0., "mean_surface_distance_mm": 2., "hd95_mm": 2.}
    assert mask_metrics(fixed, fixed, (2.,3.,4.))["dice"] == 1
    moving[:] = False
    assert mask_metrics(fixed, moving, (2.,3.,4.))["hd95_mm"] is None


def test_same_grid_metric_matches_direct_mask_count(prepared):
    _, output, _ = prepared
    cfg = config(output)
    sample = RegistrationDataset(cfg.data, cfg.dataset, 42)[0]
    field = torch.zeros(3, *sample["fixed"].shape[2:])
    result = evaluate(sample, field)
    fixed, moving = sample["fixed_label_map"] > 0, sample["moving_label_map"] > 0
    assert result["trusted_dice"] == pytest.approx(float(2 * (fixed & moving).sum() / (fixed.sum() + moving.sum())))
    result["orig_id"] = sample["orig_id"]
    summary = aggregate([result])
    assert summary["trusted_num_unique_patients"] == 1
    assert summary["trusted_tre_mm_std"] == 0


@pytest.mark.parametrize("solver_name", ["multires_svf", "convex_adam", "ants_syn"])
def test_solver_smoke(prepared, solver_name):
    _, output, _ = prepared
    cfg = config(output, solver_name)
    sample = RegistrationDataset(cfg.data, cfg.dataset, 42)[0]
    metric = build_metric(cfg.metric, model=None)
    solver = build_solver(cfg, device="cpu", model=None)
    solution = solver.register(metric, sample, sample_dir=None)
    result = evaluate(sample, solution["displacement"])
    assert np.isfinite(result["trusted_tre_mm"])
    assert 0 <= result["trusted_dice"] <= 1


def test_evaluator_artifacts_and_slicer_space(prepared, tmp_path):
    _, output, _ = prepared
    cfg = config(output)
    cfg.dataset.n_samples = 1
    cfg.visualization.max_samples = 1
    result = run_registration_eval(
        registration_cfg=cfg, data_cfg=cfg.data, seed=42, device="cpu",
        model=None, output_dir=tmp_path / "evaluation",
    )
    assert result["trusted_num_sample_evaluations"] == 1
    case = json.loads(next((tmp_path / "evaluation/metrics").glob("*.json")).read_text())
    assert case["official_fold"] == 1 and case["orig_id"] == "263"
    assert case["tre_space"] == "native_us_world_mm"
    assert case["initialization_sha256"]
    assert list((tmp_path / "evaluation/visualizations").rglob("*.mrb"))
    sample = RegistrationDataset(cfg.data, cfg.dataset, 42)[0]
    state = _unregistered_state(tmp_path, sample, "trusted", cfg.visualization.slicer)
    assert state["landmarks"]["marker_is_approximate"]
    assert state["landmarks"]["tre_space"] == "native_us_world_mm"
    assert "segmentation_metrics" in state


def test_visualization_inverse_does_not_change_us_tre(prepared):
    _, output, _ = prepared
    cfg = config(output)
    sample = RegistrationDataset(cfg.data, cfg.dataset, 42)[0]
    field = torch.zeros(3, *sample["fixed"].shape[2:])
    field[0] = 1
    result = evaluate(sample, field)
    payload = _trusted_landmark_payload(sample, field, cfg.visualization.slicer.landmark_inverse)
    assert payload["inverse_converged"] and payload["inverse_residual_mm"] < 1e-6
    # Negative CT x axis: inverting +1 voxel moves the displayed marker +2 mm RAS.
    fixed = np.array(payload["fixed_ras_mm"])[0]
    marker = np.array(payload["moving_ras_mm"])[0]
    np.testing.assert_allclose(marker - fixed, [2, 0, 0], atol=1e-5)
    assert payload["tre_mm"][0] == pytest.approx(result["trusted_tre_mm"])
    assert payload["tre_mm"][0] == pytest.approx(2 / 1.2, abs=1e-5)
    field[0] = 1000
    payload = _trusted_landmark_payload(sample, field, cfg.visualization.slicer.landmark_inverse)
    assert not payload["inverse_converged"]
    assert payload["inverse_residual_mm"] > 0.1


def test_ct_grid_extent():
    affine = np.diag([-0.8, -1.1, 1.3, 1.])
    affine[:3,3] = [13, 17, -21]
    shape, prepared_affine = ct_grid(nib.Nifti1Image(np.zeros((13,17,21)), affine))
    np.testing.assert_array_equal(prepared_affine[:3, 3], affine[:3, 3])
    np.testing.assert_allclose(prepared_affine[:3, :3], np.diag([-2., -2., 2.]))
    assert shape == (6, 10, 14)
    native_extent = (np.array([13, 17, 21]) - 1) * [0.8, 1.1, 1.3]
    assert np.all((np.asarray(shape) - 1) * 2 >= native_extent)


def test_derived_us_roi_intersects_acquisition_support(prepared):
    _, output, _ = prepared
    cfg = config(output)
    sample = RegistrationDataset(cfg.data, cfg.dataset, 42)[0]
    metadata = sample["metadata"]
    fixed_support = load_foreground_mask(metadata["fixed_mask_path"])
    moving_support = load_foreground_mask(metadata["moving_mask_path"])
    roi = pooled_nonzero_mask(sample["moving"][0], pool_size=6, threshold=0.5).unsqueeze(0)
    assert torch.equal(sample["fixed_mask"], fixed_support)
    assert torch.equal(sample["moving_mask"], moving_support & roi)
    assert sample["moving_mask"].any()
    assert sample["moving_mask"].sum() < moving_support.sum()

    cfg.data.modalities[1].mask_format = "none"
    unmasked = RegistrationDataset(cfg.data, cfg.dataset, 42)[0]
    assert torch.equal(unmasked["moving_mask"], moving_support)
    for key in ("fixed", "moving", "fixed_label_map", "moving_label_map"):
        assert torch.equal(sample[key], unmasked[key])
