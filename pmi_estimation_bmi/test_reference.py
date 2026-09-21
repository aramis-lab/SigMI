"""check independent-reference normalization and fixed-pair invariance."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from pmi_estimation_bmi.reference import reference_pmi


def critic(x, y):
    return x[0] * y[0] + x[0] ** 2


class ReferenceTests(unittest.TestCase):
    def test_external_denominator_and_query_independence(self):
        x = jnp.array([[1.], [2.]])
        y = jnp.array([[3.], [4.]])
        refs = jnp.array([[-2.], [0.], [1.]])
        scores = np.array([[critic(a, b) for b in refs] for a in x])
        expected = np.array([critic(a, b) for a, b in zip(x, y)]) - np.log(np.exp(scores).mean(axis=1))
        for method in ('infonce', 'infonce_representation'):
            actual = reference_pmi(critic, method, x, y, refs, 16)
            np.testing.assert_allclose(actual, expected, atol=1e-6)
            alone = reference_pmi(critic, method, x[:1], y[:1], refs, 16)
            np.testing.assert_allclose(actual[:1], alone, atol=1e-6)
            changed = reference_pmi(critic, method, x, y, refs + 1, 16)
            self.assertFalse(np.allclose(actual, changed))

    def test_sigmi_and_nwj_ignore_reference_values_and_size(self):
        x, y = jnp.array([[1.], [2.]]), jnp.array([[3.], [4.]])
        for method in ('sigmi', 'nwj'):
            a = reference_pmi(critic, method, x, y, jnp.zeros((3, 1)), 16)
            b = reference_pmi(critic, method, x, y, jnp.ones((7, 1)), 16)
            np.testing.assert_array_equal(a, b)
            raw = jax.vmap(critic)(x, y)
            expected = raw + jnp.log(15.) if method == 'sigmi' else raw - 1
            np.testing.assert_allclose(a, expected, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
