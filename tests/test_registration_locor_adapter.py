import torch

from eval.registration.locor_adapter import (
    landmarks_from_locor_displacement,
    locor_values_to_project_tensor,
    project_tensor_to_locor_values,
)


def test_locor_tensor_conversion_round_trips_project_axis_order():
    tensor = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(1, 1, 2, 3, 4)

    locor_values = project_tensor_to_locor_values(tensor)
    restored = locor_values_to_project_tensor(locor_values)

    assert locor_values.shape == (1, 1, 4, 3, 2)
    torch.testing.assert_close(restored, tensor)


def test_locor_displacement_to_landmarks_returns_project_normalized_xyz():
    displacement = torch.zeros(1, 3, 5, 7, 9)
    displacement[0, :, 2, 3, 4] = torch.tensor([1.0, -2.0, 4.0])
    reference_landmarks = torch.tensor([[0.0, 0.0, 0.0]])

    estimated = landmarks_from_locor_displacement(
        reference_landmarks=reference_landmarks,
        displacement=displacement,
    )

    expected = torch.tensor([[0.5, -2.0 / 3.0, 1.0]])
    torch.testing.assert_close(estimated, expected)
