import torch


def integer_displacement_candidates(displacement_mesh):
    """validate and transfer an integer candidate lattice with one device sync."""
    rounded_displacements = displacement_mesh.round()
    assert torch.allclose(
        displacement_mesh,
        rounded_displacements,
        rtol=0.0,
        atol=1.0e-5,
    ), "cost-volume displacement candidates must be numerically integral"
    return (
        rounded_displacements.reshape(3, -1)
        .transpose(0, 1)
        .to(device="cpu", dtype=torch.int64)
    )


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
    integer_candidates = integer_displacement_candidates(displacement_mesh)
    with torch.no_grad():
        for integer_candidate in integer_candidates.tolist():
            moving_displacement = tuple(
                -value * sampling_spacing for value in integer_candidate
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
