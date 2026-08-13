import numpy as np
import torch

from data.registration_transforms import warp_label_map_with_voxel_displacement
from eval.registration import visualization
from eval.registration.visualization import (
    _reorient_to_ras,
    _viewer_mid_slices,
    save_loss_curve,
    save_registration_slice,
)


def test_reorient_to_ras_corrects_native_superior_inferior_flip():
    canonical_xyz = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    native_xyz = np.flip(canonical_xyz, axis=2).copy()
    native_tensor = torch.from_numpy(native_xyz)
    native_affine = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    reoriented = _reorient_to_ras(native_tensor, native_affine)

    np.testing.assert_array_equal(reoriented, canonical_xyz)


def test_viewer_slices_use_anatomical_axes():
    image_xyz = np.arange(3 * 5 * 7).reshape(3, 5, 7)

    slices = dict(_viewer_mid_slices(image_xyz))

    np.testing.assert_array_equal(slices["axial"], image_xyz[:, :, 3].T)
    np.testing.assert_array_equal(slices["coronal"], image_xyz[:, 2, :].T)
    np.testing.assert_array_equal(slices["sagittal"], image_xyz[1, :, :].T)


def test_loss_curve_overlays_debug_registration_metric(tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(
        visualization,
        "save_figure",
        lambda figure, path: figures.append((figure, path)),
    )

    save_loss_curve(
        tmp_path / "loss_perf_curve.png",
        history=[
            {"step": 0, "loss": 2.0},
            {"step": 1, "loss": 1.0},
        ],
        debug_metrics=[
            {
                "step": 0,
                "local_metrics_computed": True,
                "tre_mean_mm": 4.0,
            },
            {
                "step": 1,
                "local_metrics_computed": True,
                "tre_mean_mm": 2.5,
            },
        ],
        curve_metric="tre_mean_mm",
    )

    figure, path = figures[0]
    assert path == tmp_path / "loss_perf_curve.png"
    assert len(figure.axes) == 2
    assert figure.axes[0].lines[0].get_ydata().tolist() == [2.0, 1.0]
    assert figure.axes[1].lines[0].get_ydata().tolist() == [4.0, 2.5]
    assert figure.axes[1].get_ylabel() == "tre_mean_mm"


def test_voxel_displacement_warps_label_map_with_nearest_neighbor():
    label_map = torch.zeros((1, 1, 5, 5, 5), dtype=torch.int16)
    label_map[0, 0, 3, 2, 2] = 7
    displacement = torch.zeros((3, 5, 5, 5), dtype=torch.float32)
    displacement[0] = 1.0

    warped = warp_label_map_with_voxel_displacement(label_map, displacement)

    assert warped.dtype == torch.int16
    assert warped[0, 0, 2, 2, 2] == 7
    assert warped.count_nonzero() == 1


def _visualization_sample(include_ground_truth=False, include_labels=False):
    image = torch.arange(5**3, dtype=torch.float32).reshape(1, 1, 5, 5, 5)
    sample = {
        "fixed": image,
        "moving": image.flip(-1),
        "fixed_nifti_affine": torch.eye(4, dtype=torch.float64),
        "moving_nifti_affine": torch.eye(4, dtype=torch.float64),
    }
    if include_ground_truth:
        sample["ground_truth_moving"] = image.clone()
    if include_labels:
        fixed_labels = torch.zeros((1, 1, 5, 5, 5), dtype=torch.int16)
        fixed_labels[0, 0, 1:4, 1:4, 1:4] = 1
        moving_labels = torch.zeros_like(fixed_labels)
        moving_labels[0, 0, 1:4, 1:4, 2:5] = 1
        sample["fixed_label_map"] = fixed_labels
        sample["moving_label_map"] = moving_labels
    return sample


def test_registration_slice_omits_gt_column_when_gt_is_unavailable(
    tmp_path,
    monkeypatch,
):
    figures = []
    monkeypatch.setattr(
        visualization,
        "save_figure",
        lambda figure, path: figures.append((figure, path)),
    )
    sample = _visualization_sample()

    save_registration_slice(
        tmp_path / "registration.png",
        sample=sample,
        warped_moving=sample["moving"],
    )

    figure, _ = figures[0]
    assert len(figure.axes) == 9
    assert [axis.get_title() for axis in figure.axes[:3]] == [
        "fixed",
        "moving",
        "warped",
    ]


def test_registration_slice_shows_gt_column_when_gt_is_available(
    tmp_path,
    monkeypatch,
):
    figures = []
    monkeypatch.setattr(
        visualization,
        "save_figure",
        lambda figure, path: figures.append((figure, path)),
    )
    sample = _visualization_sample(include_ground_truth=True)

    save_registration_slice(
        tmp_path / "registration.png",
        sample=sample,
        warped_moving=sample["moving"],
    )

    figure, _ = figures[0]
    assert len(figure.axes) == 12
    assert [axis.get_title() for axis in figure.axes[:4]] == [
        "fixed",
        "moving",
        "warped",
        "GT moving",
    ]


def test_registration_slice_overlays_native_and_registered_segmentations(
    tmp_path,
    monkeypatch,
):
    figures = []
    monkeypatch.setattr(
        visualization,
        "save_figure",
        lambda figure, path: figures.append((figure, path)),
    )
    sample = _visualization_sample(include_labels=True)

    save_registration_slice(
        tmp_path / "registration.png",
        sample=sample,
        warped_moving=sample["moving"],
        displacement=torch.zeros((3, 5, 5, 5), dtype=torch.float32),
    )

    figure, _ = figures[0]
    assert len(figure.legends) == 1
    for row_start in (0, 3, 6):
        assert len(figure.axes[row_start].collections) >= 1
        assert len(figure.axes[row_start + 1].collections) >= 1
        assert len(figure.axes[row_start + 2].collections) >= 2
