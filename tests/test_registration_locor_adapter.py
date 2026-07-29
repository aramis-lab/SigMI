import torch

from eval.registration.locor_adapter import (
    locor_values_to_project_tensor,
    project_tensor_to_locor_values,
)


def test_locor_tensor_conversion_round_trips_project_axis_order():
    tensor = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(1, 1, 2, 3, 4)

    locor_values = project_tensor_to_locor_values(tensor)
    restored = locor_values_to_project_tensor(locor_values)

    assert locor_values.shape == (1, 1, 4, 3, 2)
    torch.testing.assert_close(restored, tensor)
