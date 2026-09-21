"""our pairwise diagnostics around BMI's unchanged evaluation functionals.

Unlike the earlier pilot, InfoNCE includes each positive in its denominator,
exactly as BMI does. NWJ excludes diagonal pairs in its product expectation.
"""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from bmi.estimators.neural import _backend_linear_memory as bmi_eval

from pmi_estimation_bmi.critics import sigmi_pmi


@eqx.filter_jit
def pair_scores(critic, xs, ys):
    return jax.vmap(critic)(xs, ys)


@eqx.filter_jit
def normalized_infonce(critic, xs, ys):
    """pointwise decomposition of BMI's InfoNCE evaluation, with its positive included."""
    def row(_, x):
        scores = jax.vmap(critic, in_axes=(None, 0))(x, ys)
        return None, jax.scipy.special.logsumexp(scores) - jnp.log(len(ys))
    _, log_z = jax.lax.scan(row, None, xs)
    return pair_scores(critic, xs, ys) - log_z


@eqx.filter_jit
def mi_functional(critic, method, xs, ys, batch_size):
    # Call the real upstream functions, not replicas of the mathematical formula.
    if method == 'sigmi':
        return sigmi_pmi(pair_scores(critic, xs, ys), batch_size).mean()
    if method == 'nwj':
        return bmi_eval.nwj(critic, xs, ys)
    assert method in ('infonce', 'infonce_representation')
    return bmi_eval.infonce(critic, xs, ys)


def evaluate(critic, method, xs, ys, batch_size):
    raw = pair_scores(critic, xs, ys)
    if method == 'sigmi':
        pmi = sigmi_pmi(raw, batch_size)
    elif method == 'nwj':
        pmi = raw - 1.0
    else:
        assert method in ('infonce', 'infonce_representation')
        pmi = normalized_infonce(critic, xs, ys)
    mi = float(mi_functional(critic, method, xs, ys, batch_size))
    pmi, raw = np.asarray(pmi), np.asarray(raw)
    assert np.isfinite(pmi).all() and np.isfinite(raw).all() and np.isfinite(mi)
    return pmi, raw, mi


def errors(estimate, truth):
    delta = np.asarray(estimate) - np.asarray(truth)
    return dict(pmi_mae=float(np.abs(delta).mean()),
                pmi_rmse=float(np.sqrt(np.square(delta).mean())),
                pmi_bias=float(delta.mean()), pmi_mean=float(np.mean(estimate)))


@eqx.filter_jit
def sigmoid_validation(critic, xs, ys, batch_size):
    """held-out negative BCE with the training prior, regardless of validation size."""
    positives = jax.nn.softplus(-pair_scores(critic, xs, ys)).mean()

    def row(i, x):
        scores = jax.vmap(critic, in_axes=(None, 0))(x, ys)
        losses = jax.nn.softplus(scores)
        return i + 1, losses.sum() - losses[i]

    n, negative_sums = jax.lax.scan(row, 0, xs)
    negatives = negative_sums.sum() / (n * (n - 1))
    prior = 1.0 / batch_size
    return -(prior * positives + (1.0 - prior) * negatives)


def validation_objective(method, batch_size):
    """use BMI's held-out objectives; SigMI gets its own prior-matched BCE."""
    if method == 'sigmi':
        return partial(sigmoid_validation, batch_size=batch_size)
    if method == 'nwj':
        return bmi_eval.nwj
    assert method in ('infonce', 'infonce_representation')
    return bmi_eval.infonce
