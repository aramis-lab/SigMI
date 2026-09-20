from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import numpy as np
import pytest
import torch

from eval.registration.solvers.factory import validate_solver_metric
from eval.registration.solvers.synthmorph import ras_displacement_to_voxels


@pytest.mark.parametrize('translation', [(0., 0., 0.), (1.5, -2., 0.75)])
def test_synthmorph_world_offsets_with_different_oblique_headers(translation):
    shape = (7, 9, 11)
    fixed = torch.tensor([[0., -2., 0., 11.], [1.5, 0., 0., -4.], [0., 0., 3., 8.], [0., 0., 0., 1.]], dtype=torch.float64)
    moving = torch.tensor([[1., 0., 0., -2.], [0., 0., -2., 7.], [0., 2.5, 0., 3.], [0., 0., 0., 1.]], dtype=torch.float64)
    ras = np.broadcast_to(np.array(translation, dtype=np.float32), (*shape, 3)).copy()
    result = ras_displacement_to_voxels(ras, fixed, moving)
    grid = torch.stack(torch.meshgrid(*(torch.arange(n, dtype=torch.float64) for n in shape), indexing='ij'))
    world = torch.einsum('ij,jxyz->ixyz', fixed[:3, :3], grid) + fixed[:3, 3, None, None, None]
    mapped = world + torch.tensor(translation)[:, None, None, None]
    expected = torch.einsum('ij,jxyz->ixyz', torch.linalg.inv(moving)[:3, :3], mapped) + torch.linalg.inv(moving)[:3, 3, None, None, None] - grid
    torch.testing.assert_close(result, expected.float(), atol=1e-5, rtol=1e-6)


def test_synthmorph_config_and_metric_contract():
    OmegaConf.register_new_resolver('oc.eval', eval, replace=True)
    with initialize_config_dir(version_base='1.3', config_dir=str(Path('config').resolve())):
        cfg = compose(config_name='pipeline', overrides=['eval/registration=synthmorph', 'data@eval.registration.data=lumir'])
    validate_solver_metric(cfg.eval.registration)
    assert cfg.eval.registration.solver.regularization is None
    space = cfg.eval.registration.hpo.search_space
    assert list(space) == ['regularization']
    assert space.regularization.path == 'eval.registration.solver.regularization'
    assert 0 < space.regularization.low < space.regularization.high < 1
    assert cfg.eval.registration.solver.model == 'deform'
    cfg.eval.registration.metric = {'name': 'local_ncc'}
    with pytest.raises(AssertionError, match='metric=null'):
        validate_solver_metric(cfg.eval.registration)
