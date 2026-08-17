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
            rounded_mesh_displacement = mesh_displacement.round()
            assert torch.allclose(
                mesh_displacement,
                rounded_mesh_displacement,
                rtol=0.0,
                atol=1.0e-5,
            ), "cost-volume displacement candidates must be numerically integral"
            integer_mesh_displacement = tuple(
                int(value.item()) for value in rounded_mesh_displacement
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
