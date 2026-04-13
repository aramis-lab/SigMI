"""Shared fixtures for monai_npy tests."""
import numpy as np
import pytest
import torch
from monai.data import MetaTensor


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def make_metatensor(shape=(1, 40, 40, 30), spacing=(1.0, 1.0, 1.0), rng=None):
    """Return a random float32 MetaTensor with the given spatial shape and voxel spacing."""
    if rng is None:
        rng = np.random.default_rng(0)
    data = torch.from_numpy(rng.random(shape, dtype=np.float32))
    affine = torch.diag(torch.tensor([*spacing, 1.0], dtype=torch.float64))
    return MetaTensor(data, affine=affine)
