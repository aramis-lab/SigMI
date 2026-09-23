"""our only new models/objective: shared learned-temperature cosine towers and sigmoid BCE.

BMI's concatenated MLP and InfoNCE/NWJ objectives are imported without changes.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from bmi.estimators.neural._critics import MLP
from bmi.estimators.neural._backend_quadratic_memory import get_full_scores, infonce, nwj


class Encoder(eqx.Module):
    layers: tuple

    def __init__(self, key, dim, hidden, representation_dim):
        dimensions = [dim, *hidden, representation_dim]
        keys = jax.random.split(key, len(dimensions) - 1)
        self.layers = tuple(eqx.nn.Linear(a, b, key=k)
                            for a, b, k in zip(dimensions[:-1], dimensions[1:], keys))

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jax.nn.relu(layer(x))
        return self.layers[-1](x)


class RepresentationCritic(eqx.Module):
    encoder_x: Encoder
    encoder_y: Encoder
    log_temperature: jax.Array

    def __init__(self, key, dim_x, dim_y, hidden, representation_dim, temperature):
        key_x, key_y = jax.random.split(key)
        self.encoder_x = Encoder(key_x, dim_x, hidden, representation_dim)
        self.encoder_y = Encoder(key_y, dim_y, hidden, representation_dim)
        self.log_temperature = jnp.log(jnp.asarray(temperature))

    def __call__(self, x, y):
        zx, zy = self.encoder_x(x), self.encoder_y(y)
        zx, zy = zx / jnp.linalg.norm(zx), zy / jnp.linalg.norm(zy)
        # Our learned-temperature logits feed BMI's unchanged InfoNCE objective.
        return jnp.exp(self.log_temperature) * jnp.dot(zx, zy)


class SigMICritic(RepresentationCritic):
    bias: jax.Array

    def __init__(self, key, dim_x, dim_y, hidden, representation_dim, temperature, batch_size):
        super().__init__(key, dim_x, dim_y, hidden, representation_dim, temperature)
        self.bias = -jnp.log(jnp.asarray(batch_size - 1.0))

    def __call__(self, x, y):
        return super().__call__(x, y) + self.bias


def parameter_count(model):
    return sum(a.size for a in jax.tree_util.tree_leaves(model))


def make_critic(method, key, dim_x, dim_y, cfg, batch_size):
    """use the selected towers for both methods; keep BMI's MLP unchanged."""
    baseline = MLP(key, dim_x, dim_y, list(cfg.concat_hidden))
    budget = parameter_count(baseline)
    hidden = list(cfg.representation_hidden)
    if method == 'sigmi':
        model = SigMICritic(key, dim_x, dim_y, hidden, cfg.representation_dim, cfg.temperature, batch_size)
    elif method == 'infonce_representation':
        model = RepresentationCritic(key, dim_x, dim_y, hidden, cfg.representation_dim, cfg.temperature)
    else:
        assert method in ('infonce', 'nwj')
        model = baseline
    return model, dict(parameters=parameter_count(model), baseline_parameters=budget,
                      parameter_ratio=parameter_count(model) / budget,
                      representation_hidden='-'.join(map(str, hidden)) if method in ('sigmi', 'infonce_representation') else None)


def sigmoid_objective(critic, xs, ys):
    """negative pair-mean BCE: one joint pair and B-1 product pairs per anchor."""
    scores = get_full_scores(critic, xs, ys)
    labels = jnp.eye(len(xs))
    return -jnp.mean(jax.nn.softplus(scores) - labels * scores)


def sigmi_pmi(scores, batch_size):
    """remove the known class-prior log odds, retaining the learned bias."""
    return scores + jnp.log(batch_size - 1.0)


OBJECTIVES = dict(sigmi=sigmoid_objective, infonce_representation=infonce, infonce=infonce, nwj=nwj)
