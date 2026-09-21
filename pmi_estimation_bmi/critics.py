"""our only new models/objective: parameter-matched cosine towers and sigmoid BCE.

BMI's concatenated MLP and InfoNCE/NWJ objectives are imported without changes.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from bmi.estimators.neural._critics import MLP
from bmi.estimators.neural._backend_quadratic_memory import get_full_scores, infonce, nwj


class Encoder(eqx.Module):
    hidden: eqx.nn.Linear
    projection: eqx.nn.Linear

    def __init__(self, key, dim, width, representation_dim):
        hidden_key, projection_key = jax.random.split(key)
        self.hidden = eqx.nn.Linear(dim, width, key=hidden_key)
        self.projection = eqx.nn.Linear(width, representation_dim, key=projection_key)

    def __call__(self, x):
        return self.projection(jax.nn.relu(self.hidden(x)))


class RepresentationCritic(eqx.Module):
    encoder_x: Encoder
    encoder_y: Encoder

    def __init__(self, key, dim_x, dim_y, width, representation_dim):
        key_x, key_y = jax.random.split(key)
        self.encoder_x = Encoder(key_x, dim_x, width, representation_dim)
        self.encoder_y = Encoder(key_y, dim_y, width, representation_dim)

    def __call__(self, x, y):
        zx, zy = self.encoder_x(x), self.encoder_y(y)
        zx, zy = zx / jnp.linalg.norm(zx), zy / jnp.linalg.norm(zy)
        # These dot products go directly into BMI's unchanged InfoNCE objective.
        return jnp.dot(zx, zy)


class SigMICritic(RepresentationCritic):
    log_temperature: jax.Array
    bias: jax.Array

    def __init__(self, key, dim_x, dim_y, width, representation_dim, temperature, batch_size):
        super().__init__(key, dim_x, dim_y, width, representation_dim)
        self.log_temperature = jnp.log(jnp.asarray(temperature))
        self.bias = -jnp.log(jnp.asarray(batch_size - 1.0))

    def __call__(self, x, y):
        return jnp.exp(self.log_temperature) * super().__call__(x, y) + self.bias


def parameter_count(model):
    return sum(a.size for a in jax.tree_util.tree_leaves(model))


def make_critic(method, key, dim_x, dim_y, cfg, batch_size):
    """match both towers together, including their scale and bias, to BMI's MLP."""
    baseline = MLP(key, dim_x, dim_y, list(cfg.concat_hidden))
    budget = parameter_count(baseline)
    # Reserve two extra scalars for SigMI; keep the tower widths identical.
    # SigMI: w*(dx+dy+2+2*d) + 2*d + 2. RepInfoNCE has two fewer parameters.
    dim = cfg.representation_dim
    width = (budget - 2 * dim - 2) // (dim_x + dim_y + 2 + 2 * dim)
    assert width > 0
    if method in ('sigmi', 'infonce_representation'):
        if method == 'sigmi':
            model = SigMICritic(key, dim_x, dim_y, width, dim, cfg.temperature, batch_size)
        else:
            model = RepresentationCritic(key, dim_x, dim_y, width, dim)
        assert cfg.minimum_parameter_ratio * budget <= parameter_count(model) <= budget
    else:
        assert method in ('infonce', 'nwj')
        model = baseline
    return model, dict(parameters=parameter_count(model), baseline_parameters=budget,
                      parameter_ratio=parameter_count(model) / budget,
                      representation_width=width if method in ('sigmi', 'infonce_representation') else None)


def sigmoid_objective(critic, xs, ys):
    """negative pair-mean BCE: one joint pair and B-1 product pairs per anchor."""
    scores = get_full_scores(critic, xs, ys)
    labels = jnp.eye(len(xs))
    return -jnp.mean(jax.nn.softplus(scores) - labels * scores)


def sigmi_pmi(scores, batch_size):
    """remove the known class-prior log odds, retaining the learned bias."""
    return scores + jnp.log(batch_size - 1.0)


OBJECTIVES = dict(sigmi=sigmoid_objective, infonce_representation=infonce, infonce=infonce, nwj=nwj)
