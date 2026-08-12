import torch


def enumerate_cost_volume(
    local_costs,
    direction_index,
    fixed,
    moving,
    displacement_mesh,
    sampling_spacing,
):
    """enumerate candidates around a spatially batched local-cost function."""
    costs = []
    with torch.no_grad():
        for mesh_displacement in displacement_mesh.reshape(3, -1).transpose(0, 1):
            integer_mesh_displacement = tuple(
                int(value.item()) for value in mesh_displacement
            )
            assert all(
                float(value.item()) == integer_value
                for value, integer_value in zip(
                    mesh_displacement,
                    integer_mesh_displacement,
                )
            )
            moving_displacement = tuple(
                -value * sampling_spacing for value in integer_mesh_displacement
            )
            costs.append(
                local_costs(
                    direction_index=direction_index,
                    fixed=fixed,
                    moving=moving,
                    displacement=moving_displacement,
                    sampling_spacing=sampling_spacing,
                )
            )
    return torch.stack(costs)
