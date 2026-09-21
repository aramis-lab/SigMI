"""our adapter: attach a sample-wise PMI oracle to BMI's unchanged BMM tasks."""

import jax
import jax.numpy as jnp
import numpy as np
from hydra.utils import instantiate
from bmi.samplers import TransformedSampler
from bmi.samplers._tfp._wrapper import BMMSampler


class OracleTask:
    """carry latent PMI through BMI's invertible Waves/Galaxy transformations."""

    def __init__(self, task_cfg, mi_samples):
        self.task = instantiate(task_cfg, mi_estimate_sample=mi_samples)
        sampler = self.task.sampler
        self.transforms = []
        while isinstance(sampler, TransformedSampler):
            self.transforms.append(sampler)
            sampler = sampler._base_sampler
        assert isinstance(sampler, BMMSampler)
        self.base = sampler

    def sample(self, n, key):
        x, y = self.base.sample(n, key)
        # Separate invertible transforms leave log p(x,y)/(p(x)p(y)) unchanged.
        pmi = self.base._dist.pmi(x, y)
        assert np.isfinite(pmi).all()
        for transform in reversed(self.transforms):
            x, y = transform.transform(x, y)
        return jnp.asarray(x), jnp.asarray(y), jnp.asarray(pmi)

    def grid(self, extent, steps):
        # Only X and AI have a full two-dimensional surface; no misleading slices.
        assert self.task.dim_x == self.task.dim_y == 1 and not self.transforms
        axis = jnp.linspace(*extent, steps)
        x, y = jnp.meshgrid(axis, axis, indexing='ij')
        x, y = x.reshape(-1, 1), y.reshape(-1, 1)
        return x, y, self.base._dist.pmi(x, y).reshape(steps, steps)


def sample_key(seed, stream):
    """keep training and fresh evaluation draws in disjoint random streams."""
    return jax.random.fold_in(jax.random.PRNGKey(seed), stream)
