import torch

from data.registration_transforms import transform_points_with_voxel_displacement
from eval.registration.evaluator import (
    _validate_displacement,
    _validate_history,
)


def test_validate_history_accepts_stage_annotated_rows():
    _validate_history(
        [
            {
                "step": 0,
                "stage": "initial",
                "stage_step": 0,
                "loss": 1.0,
            }
        ]
    )


def test_validate_history_rejects_missing_loss():
    try:
        _validate_history(
            [{"step": 0, "stage": "initial", "stage_step": 0}]
        )
    except AssertionError:
        return
    raise AssertionError("history rows without loss should fail")


def test_validate_displacement_accepts_fixed_grid_voxel_xyz_field():
    _validate_displacement(
        torch.zeros((3, 4, 5, 6)),
        fixed_spatial_size=(4, 5, 6),
    )


def test_validate_displacement_rejects_channel_last_field():
    try:
        _validate_displacement(
            torch.zeros((4, 5, 6, 3)),
            fixed_spatial_size=(4, 5, 6),
        )
    except AssertionError:
        return
    raise AssertionError("channel-last displacement should fail")


def test_dense_displacement_transforms_normalized_landmarks_centrally():
    displacement = torch.zeros(3, 5, 7, 9)
    displacement[:, 2, 3, 4] = torch.tensor([1.0, -2.0, 4.0])
    reference_landmarks = torch.tensor([[0.0, 0.0, 0.0]])

    estimated = transform_points_with_voxel_displacement(
        reference_landmarks,
        displacement,
    )

    expected = torch.tensor([[0.5, -2.0 / 3.0, 1.0]])
    torch.testing.assert_close(estimated, expected)
