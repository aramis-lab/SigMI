import json
from types import SimpleNamespace

import nibabel as nib
import torch

from eval.registration.slicer_export import _write_manifest


def _slicer_cfg():
    return SimpleNamespace(
        required_version="5.12.3",
        foreground_opacity=0.45,
        moving_slice_color_node="WarmShade1",
        fixed_crop_margin_mm=1.0,
        segmentation_opacity_3d=0.3,
        landmark_glyph_type="Cross2D",
        landmark_glyph_scale_mm=1.0,
        landmark_label_scale=0.0,
        landmark_occluded_opacity=1.0,
        connector_radius_mm=0.8,
        tre_color_range_mm=10.0,
        connector_overlay=SimpleNamespace(
            enabled=True,
            color=[1.0, 1.0, 0.0],
            line_diameter_mm=0.7,
            opacity=1.0,
            occluded_opacity=1.0,
        ),
        camera_dolly=1.6,
        volume_rendering=SimpleNamespace(
            enabled=True,
            fixed_preset="MR-T2-Brain",
            moving_preset="US-Fetal",
            fixed_visible=True,
            moving_visible=True,
            opacity_scale=2.0,
        ),
    )


def _curious_sample():
    image = torch.arange(9**3, dtype=torch.float32).reshape(1, 1, 9, 9, 9)
    moving = torch.zeros_like(image)
    moving[0, 0, 2:7, 2:7, 2:7] = image[0, 0, 2:7, 2:7, 2:7]
    labels = torch.zeros((1, 1, 9, 9, 9), dtype=torch.int16)
    labels[0, 0, 2:7, 2:7, 2:7] = 1
    return {
        "sample_id": "Case1",
        "fixed": image,
        "moving": moving,
        "fixed_label_map": labels,
        "moving_label_map": labels.clone(),
        "fixed_nifti_affine": torch.eye(4, dtype=torch.float64),
        "moving_nifti_affine": torch.eye(4, dtype=torch.float64),
        "reference_landmarks": torch.zeros((2, 3), dtype=torch.float32),
        "target_landmarks": torch.zeros((2, 3), dtype=torch.float32),
        "metadata": {
            "moving_resampled_to_fixed_grid": True,
            "reference_landmarks_world": [[2.0, 2.0, 2.0], [3.0, 2.0, 2.0]],
            "target_landmarks_world": [[1.0, 2.0, 2.0], [2.0, 2.0, 2.0]],
        },
    }


def test_slicer_manifest_contains_unregistered_debug_and_final_states(tmp_path):
    sample = _curious_sample()
    zero = torch.zeros((3, 9, 9, 9), dtype=torch.float32)
    final = zero.clone()
    final[0] = 1.0
    solution = {
        "warped_moving": sample["moving"].clone(),
        "displacement": final,
    }
    history = [
        {"step": 0, "stage": "coarse", "stage_step": 0, "loss": 1.0},
        {"step": 1, "stage": "fine", "stage_step": 0, "loss": 0.5},
    ]
    debug_warped = [
        {
            "step": 0,
            "warped_moving": sample["moving"].clone(),
            "displacement": zero,
        }
    ]
    debug_metrics = [
        {"step": 0, "local_metrics_computed": True, "curious2018_tre_mean_mm": 1.0}
    ]

    manifest_path = _write_manifest(
        staging_dir=tmp_path / "staging",
        sample=sample,
        solution=solution,
        history=history,
        debug_warped=debug_warped,
        debug_metrics=debug_metrics,
        final_metrics={"curious2018_tre_mean_mm": 0.0},
        evaluation_format="curious2018",
        slicer_cfg=_slicer_cfg(),
    )

    manifest = json.loads(manifest_path.read_text())
    assert manifest["required_slicer_version"] == "5.12.3"
    assert manifest["interface"]["moving_slice_color_node"] == "WarmShade1"
    assert manifest["interface"]["fixed_crop_margin_mm"] == 1.0
    assert manifest["interface"]["landmark_glyph_type"] == "Cross2D"
    assert manifest["interface"]["landmark_glyph_scale_mm"] == 1.0
    assert manifest["interface"]["landmark_label_scale"] == 0.0
    assert manifest["interface"]["landmark_occluded_opacity"] == 1.0
    assert manifest["interface"]["connector_overlay"] == {
        "enabled": True,
        "color": [1.0, 1.0, 0.0],
        "line_diameter_mm": 0.7,
        "opacity": 1.0,
        "occluded_opacity": 1.0,
    }
    assert manifest["interface"]["camera_dolly"] == 1.6
    assert manifest["interface"]["volume_rendering"] == {
        "enabled": True,
        "fixed_preset": "MR-T2-Brain",
        "moving_preset": "US-Fetal",
        "fixed_visible": True,
        "moving_visible": True,
        "opacity_scale": 2.0,
    }
    assert [state["id"] for state in manifest["states"]] == [
        "unregistered",
        "step_0000",
        "final",
    ]
    assert manifest["states"][0]["landmarks"]["tre_mean_mm"] == 1.0
    assert manifest["states"][0]["segmentation_metrics"]["dice_mean"] == 1.0
    assert manifest["states"][0]["moving_support_bounds_ras_mm"] == {
        "minimum_ras_mm": [1.5, 1.5, 1.5],
        "maximum_ras_mm": [6.5, 6.5, 6.5],
    }
    assert manifest["fixed_crop_bounds_ras_mm"] == {
        "minimum_ras_mm": [0.5, 0.5, 0.5],
        "maximum_ras_mm": [7.5, 7.5, 7.5],
    }
    assert (tmp_path / "staging" / "fixed.nii.gz").is_file()
    assert nib.load(tmp_path / "staging" / "fixed.nii.gz").shape == (7, 7, 7)
    assert (tmp_path / "staging" / "moving_final.nii.gz").is_file()


def test_slicer_manifest_does_not_duplicate_a_debugged_final_state(tmp_path):
    sample = _curious_sample()
    zero = torch.zeros((3, 9, 9, 9), dtype=torch.float32)
    history = [
        {"step": 0, "stage": "coarse", "stage_step": 0, "loss": 1.0}
    ]
    snapshot = {
        "step": 0,
        "warped_moving": sample["moving"].clone(),
        "displacement": zero,
    }

    manifest_path = _write_manifest(
        staging_dir=tmp_path / "staging",
        sample=sample,
        solution={
            "warped_moving": sample["moving"].clone(),
            "displacement": zero,
        },
        history=history,
        debug_warped=[snapshot],
        debug_metrics=[{"step": 0, "local_metrics_computed": True}],
        final_metrics={"curious2018_tre_mean_mm": 1.0},
        evaluation_format="curious2018",
        slicer_cfg=_slicer_cfg(),
    )

    manifest = json.loads(manifest_path.read_text())
    assert len(manifest["states"]) == 2
    assert manifest["states"][-1]["name"] == "01 Final | Step 0000"
