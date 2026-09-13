from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from monai.data import MetaTensor
from omegaconf import OmegaConf

from eval.registration.controlled_deformation_dataset import (
    NativePositivePatchDataset,
)
from eval.registration.controlled_deformation_evaluator import _curve_summary
from eval.registration.controlled_deformation_evaluator import (
    _aggregate_summaries,
    evaluate_controlled_deformations,
)
from eval.registration.controlled_deformation_visualization import (
    _set_strength_ticks,
)
from eval.registration.controlled_deformations import (
    dense_bspline_displacement,
    locor_bending_energy,
    materialize_lazy_patch,
    sample_control_point_directions,
    sample_single_control_point_directions,
)
from monai_npy.backend import ScipyLazyBackend


OmegaConf.register_new_resolver("oc.eval", eval, replace=True)


def _constant_volume(size=24):
    return MetaTensor(
        torch.ones((1, size, size, size), dtype=torch.float32),
        affine=torch.eye(4, dtype=torch.float64),
    )


def test_lazy_patch_translation_reads_beyond_nominal_patch():
    volume = _constant_volume()
    with ScipyLazyBackend(resolve_io="mmap"):
        translated = materialize_lazy_patch(
            volume=volume,
            crop_start=[8, 8, 8],
            patch_size=[8, 8, 8],
            deformation_type="translation",
            deformation_parameters=[3.0, 0.0, 0.0],
            interpolation_mode="bilinear",
            padding_mode="zeros",
        )

    torch.testing.assert_close(translated, torch.ones_like(translated))


def test_lazy_patch_nonlinear_reads_beyond_nominal_patch():
    volume = _constant_volume()
    control_points = np.zeros((3, 4, 4, 4), dtype=np.float32)
    control_points[0] = 3.0
    with ScipyLazyBackend(resolve_io="mmap"):
        deformed = materialize_lazy_patch(
            volume=volume,
            crop_start=[8, 8, 8],
            patch_size=[8, 8, 8],
            deformation_type="nonlinear",
            deformation_parameters=control_points,
            interpolation_mode="bilinear",
            padding_mode="zeros",
        )

    torch.testing.assert_close(deformed, torch.ones_like(deformed))


def test_locor_bending_energy_scales_quadratically():
    rng = np.random.default_rng(42)
    directions = sample_control_point_directions((4, 4, 4), rng)
    displacement = dense_bspline_displacement(
        control_points=directions,
        spatial_shape=(12, 12, 12),
        device="cpu",
    )

    energy = locor_bending_energy(displacement, spacing_xyz=[1.0, 1.0, 1.0])
    doubled_energy = locor_bending_energy(
        2.0 * displacement,
        spacing_xyz=[1.0, 1.0, 1.0],
    )
    with torch.inference_mode():
        inference_energy = locor_bending_energy(
            displacement,
            spacing_xyz=[1.0, 1.0, 1.0],
        )

    assert float(energy) > 0.0
    torch.testing.assert_close(doubled_energy, 4.0 * energy, rtol=1e-4, atol=1e-8)
    torch.testing.assert_close(inference_energy, energy)


def test_single_control_point_grid_has_one_unit_midpoint_vector():
    rng = np.random.default_rng(42)

    directions = sample_single_control_point_directions(rng)
    magnitudes = np.linalg.norm(directions, axis=0)

    assert directions.shape == (3, 5, 5, 5)
    assert np.count_nonzero(magnitudes) == 1
    assert np.isclose(magnitudes[2, 2, 2], 1.0)


def test_directed_linearity_rewards_linear_worsening_curve():
    rows = [
        {
            "step_index": index,
            "deformation_strength": float(index),
            "score": 2.0 + 3.0 * index,
        }
        for index in range(5)
    ]

    summary = _curve_summary(rows, monotonic_tolerance=0.0)

    assert np.isclose(summary["slope_score_per_strength"], 3.0)
    assert np.isclose(summary["linear_r2"], 1.0)
    assert np.isclose(summary["pearson_r"], 1.0)
    assert np.isclose(summary["spearman_r"], 1.0)
    assert np.isclose(summary["directed_linearity"], 1.0)
    assert np.isclose(summary["monotonic_step_fraction"], 1.0)
    assert summary["monotonically_increasing"] is True


def test_curve_summary_is_stable_for_tiny_bending_energies():
    strengths = np.arange(5, dtype=np.float64) * 1e-30
    rows = [
        {
            "step_index": index,
            "deformation_strength": strength,
            "score": 2.0 + 3e30 * strength,
        }
        for index, strength in enumerate(strengths)
    ]

    summary = _curve_summary(rows, monotonic_tolerance=0.0)

    assert np.isclose(summary["slope_score_per_strength"], 3e30)
    assert np.isclose(summary["linear_r2"], 1.0)
    assert np.isclose(summary["directed_linearity"], 1.0)


def test_aggregate_reports_fraction_of_fully_monotonic_patches():
    monotonic_rows = [
        {
            "step_index": index,
            "deformation_strength": float(index),
            "score": score,
        }
        for index, score in enumerate([0.0, 1.0, 2.0])
    ]
    reversing_rows = [
        {
            "step_index": index,
            "deformation_strength": float(index),
            "score": score,
        }
        for index, score in enumerate([0.0, 1.0, 0.5])
    ]
    sample_summaries = [
        {
            "deformation_type": "translation",
            **_curve_summary(monotonic_rows, monotonic_tolerance=0.0),
        },
        {
            "deformation_type": "translation",
            **_curve_summary(reversing_rows, monotonic_tolerance=0.0),
        },
    ]

    aggregate = _aggregate_summaries(sample_summaries)

    assert sample_summaries[0]["monotonically_increasing"] is True
    assert sample_summaries[1]["monotonically_increasing"] is False
    assert aggregate["translation"]["fraction_monotonically_increasing"] == 0.5


def test_controlled_deformation_hydra_defaults_are_native_and_lazy():
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name="pipeline", overrides=["run.name=test"])
    OmegaConf.resolve(cfg)

    controlled_cfg = cfg.eval.controlled_deformation
    assert controlled_cfg.dataset.split == "val"
    assert "spacing" not in controlled_cfg.dataset
    assert controlled_cfg.dataset.patch_size == [32, 32, 32]
    assert "source_margin_voxels" not in controlled_cfg.dataset
    assert controlled_cfg.dataset.foreground_sampling == "center_voxel"
    assert controlled_cfg.lazy_backend.resolve_io == "full"
    assert set(controlled_cfg.metric) == {
        "name",
        "stride",
        "cost_volume",
        "inference_dtype",
        "memory_efficient_stride",
        "checkpoint_dir",
        "checkpoint_glob",
        "snapshot_dir",
        "config_path",
    }
    assert controlled_cfg.deformations.translation.offsets_voxels == [
        0,
        0.25,
        0.5,
        1,
        2,
        4,
        8,
        12,
        16,
    ]
    assert controlled_cfg.deformations.rotation.angles_degrees == [
        0,
        0.25,
        0.5,
        1,
        2,
        5,
        10,
        15,
        22.5,
    ]
    assert controlled_cfg.deformations.nonlinear.control_point_magnitudes_voxels == [
        0,
        0.01,
        0.05,
        0.1,
        0.25,
        0.5,
        0.75,
        1,
        1.5,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
    ]
    nonlinear_single_cfg = controlled_cfg.deformations.nonlinear_single
    assert nonlinear_single_cfg.enabled is True
    assert (
        nonlinear_single_cfg.midpoint_offset_magnitudes_voxels
        == controlled_cfg.deformations.nonlinear.control_point_magnitudes_voxels
    )
    assert controlled_cfg.deformations.translation.padding_mode == "border"


def test_native_patch_center_is_sampled_from_foreground():
    volume = _constant_volume(size=24)
    foreground_mask = torch.zeros_like(volume, dtype=torch.bool)
    foreground_mask[0, 12, 11, 10] = True
    base_dataset = [
        {
            "id": 0,
            "orig_id": "orig_0",
            "category": "test",
            "variant": "default",
            "modality_c1": "c1",
            "modality_c2": "c2",
            "c1": volume,
            "c2": volume.clone(),
            "foreground_mask": foreground_mask,
        }
    ]
    selection_cfg = OmegaConf.create(
        {
            "patch_size": [8, 8, 8],
            "patch_location": "random",
            "foreground_sampling": "center_voxel",
            "n_samples": None,
        }
    )

    sample = NativePositivePatchDataset(
        base_dataset=base_dataset,
        selection_cfg=selection_cfg,
        seed=42,
    )[0]

    assert sample["patch_start_xyz"] == [8, 7, 6]
    assert sample["patch_foreground_fraction"] == 1.0 / (8**3)


def test_native_patch_can_touch_volume_border():
    volume = _constant_volume(size=24)
    foreground_mask = torch.zeros_like(volume, dtype=torch.bool)
    foreground_mask[0, 4, 4, 4] = True
    base_dataset = [
        {
            "id": 0,
            "orig_id": "orig_0",
            "category": "test",
            "variant": "default",
            "modality_c1": "c1",
            "modality_c2": "c2",
            "c1": volume,
            "c2": volume.clone(),
            "foreground_mask": foreground_mask,
        }
    ]
    selection_cfg = OmegaConf.create(
        {
            "patch_size": [8, 8, 8],
            "patch_location": "random",
            "foreground_sampling": "center_voxel",
            "n_samples": None,
        }
    )

    sample = NativePositivePatchDataset(
        base_dataset=base_dataset,
        selection_cfg=selection_cfg,
        seed=42,
    )[0]

    assert sample["patch_start_xyz"] == [0, 0, 0]


def test_controlled_deformation_eval_writes_curves_and_strength_images(tmp_path):
    coordinates = torch.meshgrid(
        *[torch.linspace(0.0, 1.0, 24) for _ in range(3)],
        indexing="ij",
    )
    image = (coordinates[0] + coordinates[1] + coordinates[2]) / 3.0
    volume = MetaTensor(
        image.unsqueeze(0),
        affine=torch.eye(4, dtype=torch.float64),
    )
    dataset = [
        {
            "sample_id": "sample_0",
            "orig_id": "orig_0",
            "category": "test",
            "variant": "default",
            "modality_c1": "c1",
            "modality_c2": "c2",
            "fixed_volume": volume,
            "moving_volume": volume.clone(),
            "spacing_xyz": [1.0, 1.0, 1.0],
            "patch_start_xyz": [8, 8, 8],
            "patch_size_xyz": [8, 8, 8],
            "patch_foreground_fraction": 1.0,
        }
    ]
    cfg = OmegaConf.create(
        {
            "metric": {
                "name": "ssd",
                "channel_mode": "first",
                "local_cost": {"kernel_size": 3, "aggregation_passes": 2},
            },
            "lazy_backend": {"resolve_io": "mmap"},
            "deformations": {
                "translation": {
                    "enabled": True,
                    "offsets_voxels": [0, 1, 2],
                    "axis": "x",
                    "direction": "positive",
                    "interpolation_mode": "bilinear",
                    "padding_mode": "border",
                },
                "rotation": {
                    "enabled": True,
                    "angles_degrees": [0, 2, 4],
                    "axis": "z",
                    "direction": "positive",
                    "interpolation_mode": "bilinear",
                    "padding_mode": "border",
                },
                "nonlinear": {
                    "enabled": True,
                    "control_grid_shape": [4, 4, 4],
                    "control_point_magnitudes_voxels": [0, 0.5, 1],
                    "interpolation_mode": "bilinear",
                    "padding_mode": "border",
                },
                "nonlinear_single": {
                    "enabled": True,
                    "midpoint_offset_magnitudes_voxels": [0, 0.5, 1],
                    "interpolation_mode": "bilinear",
                    "padding_mode": "border",
                },
            },
            "quantification": {"monotonic_tolerance": 0.0},
            "visualization": {"max_samples": 1},
        }
    )

    results = evaluate_controlled_deformations(
        dataset=dataset,
        controlled_cfg=cfg,
        seed=42,
        device="cpu",
        model=None,
        output_dir=tmp_path,
    )

    assert results["num_samples"] == 1
    assert set(results["deformations"]) == {
        "translation",
        "rotation",
        "nonlinear",
        "nonlinear_single",
    }
    assert (
        results["deformations"]["nonlinear"]["mean_endpoint_score_delta"] > 0.0
    )
    assert (
        results["deformations"]["nonlinear_single"]["mean_endpoint_score_delta"]
        > 0.0
    )
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "points.csv").exists()
    points_text = (tmp_path / "points.csv").read_text()
    assert "dense_displacement_rms_voxels" in points_text
    assert "dense_displacement_max_voxels" in points_text
    assert (tmp_path / "aggregate_response_curves.png").exists()
    sample_dir = tmp_path / "visualizations" / "sample_0"
    assert (sample_dir / "response_curves.png").exists()
    assert (sample_dir / "translation_strengths.png").exists()
    assert (sample_dir / "rotation_strengths.png").exists()
    assert (sample_dir / "nonlinear_strengths.png").exists()
    assert (sample_dir / "nonlinear_single_strengths.png").exists()


def test_controlled_deformation_curve_strengths_are_evenly_spaced():
    _, ax = plt.subplots()

    _set_strength_ticks(
        ax,
        positions=[0, 1, 2, 3, 4],
        strengths=[0.0, 0.25, 0.5, 1.0, 2.0],
    )

    assert ax.get_xscale() == "linear"
    np.testing.assert_array_equal(ax.get_xticks(), [0, 1, 2, 3, 4])
    assert [tick.get_text() for tick in ax.get_xticklabels()] == [
        "0",
        "0.25",
        "0.5",
        "1",
        "2",
    ]
    plt.close(ax.figure)
