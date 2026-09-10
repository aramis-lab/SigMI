from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest
import torch
import torch.nn.functional as F

from eval.registration.solvers.convex_adam import coupled_convex


def test_coupled_convex_preserves_original_cost_volume():
    generator = torch.Generator().manual_seed(21)
    costs = torch.rand((27, 3, 4, 5), generator=generator)
    original_costs = costs.clone()
    candidates = F.affine_grid(
        torch.eye(3, 4).unsqueeze(0), (1, 1, 3, 3, 3),
        align_corners=True,
    ).permute(0, 4, 1, 2, 3).reshape(3, -1, 1)
    coupled_convex(costs, costs.argmin(0), candidates, 1, (3, 4, 5))
    torch.testing.assert_close(costs, original_costs, rtol=0, atol=0)


@pytest.mark.parametrize("dataset", ["lumir", "abdomen", "resect"])
def test_ca_profiles_use_standard_coupling(dataset):
    config_dir = Path(__file__).parents[1] / "config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(overrides=[f"+eval/registration/solver=ca_{dataset}"])
    assert cfg.eval.registration.solver.name == "convex_adam"
    assert "coupled_convex_variant" not in cfg.eval.registration.solver
