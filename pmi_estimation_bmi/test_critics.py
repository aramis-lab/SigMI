"""scientific contract tests: BMI parity, prior correction, task provenance and shared architectures."""

import ast
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from bmi.benchmark.tasks import mixtures
from bmi.estimators.neural import _backend_linear_memory as bmi_eval
from bmi.estimators.neural._backend_quadratic_memory import get_full_scores, infonce
from bmi.estimators.neural._basic_training import basic_training

from pmi_estimation_bmi.critics import OBJECTIVES, make_critic, parameter_count, sigmoid_objective, sigmi_pmi
from pmi_estimation_bmi.evaluation import evaluate, mi_functional, normalized_infonce, sigmoid_validation, validation_objective
from pmi_estimation_bmi.tasks import OracleTask, sample_key
from pmi_estimation_bmi import run as runner
from pmi_estimation_bmi.architecture_search import LearnedScaleCritic


ROOT = Path(__file__).parent


class ScientificContractTests(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.load(ROOT / 'config/suite.yaml')

    def test_prior_correction_and_optimum(self):
        for batch in self.cfg.batch_sizes:
            logit = -jnp.log(batch - 1.0)
            np.testing.assert_allclose(sigmi_pmi(logit, batch), 0, atol=1e-6)
            x = jnp.zeros((batch, 1))
            gradient = jax.grad(lambda z: sigmoid_objective(lambda a, b: z, x, x))(logit)
            np.testing.assert_allclose(gradient, 0, atol=1e-6)

    def test_eval_is_stock_bmi(self):
        x, y = jnp.array([[-1.], [.2], [1.3]]), jnp.array([[.4], [-.8], [.7]])
        critic = lambda a, b: a[0] * b[0]
        for method, function in [('infonce', bmi_eval.infonce), ('infonce_representation', bmi_eval.infonce), ('nwj', bmi_eval.nwj)]:
            pmi, _, mi = evaluate(critic, method, x, y, 3)
            np.testing.assert_allclose(mi, function(critic, x, y), atol=1e-6)
            if method != 'nwj':
                np.testing.assert_allclose(pmi.mean(), mi, atol=1e-6)
                self.assertLessEqual(float(pmi.max()), float(jnp.log(3)) + 1e-6)
        # A constant x-dependent offset cancels in both the stock loss and normalization.
        shifted = lambda a, b: critic(a, b) + 3 * a[0] ** 2
        np.testing.assert_allclose(infonce(critic, x, y), infonce(shifted, x, y), atol=1e-6)
        np.testing.assert_allclose(normalized_infonce(critic, x, y), normalized_infonce(shifted, x, y), atol=1e-6)

    def test_reference_free_independence(self):
        x = jnp.zeros((3, 1))
        for method, logit in [('sigmi', -jnp.log(2.)), ('nwj', jnp.asarray(1.))]:
            critic = lambda a, b: logit
            pmi, _, mi = evaluate(critic, method, x, x, 3)
            np.testing.assert_allclose(pmi, 0, atol=1e-6)
            self.assertAlmostEqual(mi, 0., places=6)
            # Pair scores do not change when the evaluated set shrinks.
            small, _, _ = evaluate(critic, method, x[:2], x[:2], 3)
            np.testing.assert_allclose(pmi[:2], small)

    def test_all_13_tasks_match_v2(self):
        source = ast.parse((ROOT / 'upstream/v2_config.py').read_text())
        tasks = next(n.value.elts for n in source.body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'UNSCALED_TASKS' for t in n.targets))
        calls = [n for n in tasks if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == 'mixtures']
        self.assertEqual(len(calls), 13)
        self.assertEqual(len(self.cfg.task_names), 13)
        for name, call in zip(self.cfg.task_names, calls):
            expected = getattr(mixtures, call.func.attr)(**{k.arg: ast.literal_eval(k.value) for k in call.keywords}, mi_estimate_sample=64)
            adapter = OracleTask(self.cfg.tasks[name], 64)
            key = sample_key(11, 0)
            x, y, truth = adapter.sample(16, key)
            stock_x, stock_y = expected.sample(16, key)
            np.testing.assert_array_equal(x, stock_x)
            np.testing.assert_array_equal(y, stock_y)
            self.assertTrue(np.isfinite(truth).all())
            self.assertEqual(adapter.task.id, expected.id)

    def test_shared_architectures_and_gradients(self):
        for dx, dy in [(1, 1), (2, 1), (3, 1), (5, 1), (25, 1), (5, 5), (25, 25)]:
            key = jax.random.PRNGKey(0)
            a, budget = make_critic('sigmi', key, dx, dy, self.cfg.critic, 16)
            b, _ = make_critic('infonce_representation', key, dx, dy, self.cfg.critic, 16)
            self.assertEqual([layer.out_features for layer in b.encoder_x.layers], [8, 32, 8])
            for field in ('encoder_x', 'encoder_y'):
                for left, right in zip(jax.tree_util.tree_leaves(getattr(a, field)), jax.tree_util.tree_leaves(getattr(b, field))):
                    np.testing.assert_array_equal(left, right)
            np.testing.assert_allclose(a.bias, -np.log(15), atol=1e-6)
            self.assertFalse(hasattr(b, 'bias'))
            np.testing.assert_allclose(jnp.exp(b.log_temperature), 10., atol=1e-6)
            np.testing.assert_array_equal(a.log_temperature, b.log_temperature)
            self.assertEqual(parameter_count(a), parameter_count(b) + 1)
        x = jax.random.normal(key, (4, dx))
        y = jax.random.normal(key, (4, dy))
        for objective in (sigmoid_objective, infonce):
            gradients = jax.grad(objective)(a, x, y)
            self.assertTrue(all(np.isfinite(v).all() for v in jax.tree_util.tree_leaves(gradients)))

    def test_representation_dot_products_feed_exact_upstream_infonce(self):
        key = jax.random.PRNGKey(7)
        model, _ = make_critic('infonce_representation', key, 2, 1, self.cfg.critic, 4)
        x = jnp.array([[-1., .2], [.2, -.8], [1.3, .4], [.8, -.1]])
        y = jnp.array([[.4], [-.8], [.7], [-.1]])

        def matrix_objective(critic, xs, ys):
            zx, zy = jax.vmap(critic.encoder_x)(xs), jax.vmap(critic.encoder_y)(ys)
            zx = zx / jnp.linalg.norm(zx, axis=1, keepdims=True)
            zy = zy / jnp.linalg.norm(zy, axis=1, keepdims=True)
            logits = jnp.exp(critic.log_temperature) * (zx @ zy.T)
            return jnp.log(len(xs)) + jnp.mean(jnp.diag(logits) - jax.scipy.special.logsumexp(logits, axis=1))

        zx, zy = jax.vmap(model.encoder_x)(x), jax.vmap(model.encoder_y)(y)
        logits = (zx / jnp.linalg.norm(zx, axis=1, keepdims=True)) @ (zy / jnp.linalg.norm(zy, axis=1, keepdims=True)).T
        logits = jnp.exp(model.log_temperature) * logits
        np.testing.assert_allclose(get_full_scores(model, x, y), logits, atol=2e-6)
        self.assertIs(OBJECTIVES['infonce_representation'], infonce)
        np.testing.assert_allclose(infonce(model, x, y), matrix_objective(model, x, y), atol=1e-6)
        for actual, expected in zip(jax.tree_util.tree_leaves(jax.grad(infonce)(model, x, y)),
                                    jax.tree_util.tree_leaves(jax.grad(matrix_objective)(model, x, y))):
            np.testing.assert_allclose(actual, expected, atol=2e-6)

    def test_selected_search_critic_parity(self):
        cfg = OmegaConf.create(dict(hidden=[8, 32], output=8, normalize=True,
            hidden_activation='relu', output_activation='identity', score_scale=10.0))
        key = jax.random.PRNGKey(13)
        selected = LearnedScaleCritic(key, 2, 1, cfg)
        actual, _ = make_critic('infonce_representation', key, 2, 1, self.cfg.critic, 16)
        x, y = jax.random.normal(key, (8, 2)), jax.random.normal(key, (8, 1))
        np.testing.assert_array_equal(get_full_scores(actual, x, y), get_full_scores(selected, x, y))
        for a, b in zip(jax.tree_util.tree_leaves(actual), jax.tree_util.tree_leaves(selected)):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(float(jnp.abs(jax.grad(infonce)(actual, x, y).log_temperature)), 0.)

    def test_sigmoid_validation_preserves_training_prior(self):
        x = jnp.array([[-1.], [.2], [1.3], [.8]])
        y = jnp.array([[.4], [-.8], [.7], [-.1]])
        critic = lambda a, b: a[0] * b[0]
        np.testing.assert_allclose(sigmoid_validation(critic, x, y, 4),
                                   sigmoid_objective(critic, x, y), atol=1e-6)
        # At independence, the BCE optimum depends on training B, not validation N.
        for batch in (16, 64):
            for n in (4, 9):
                points = jnp.zeros((n, 1))
                logit = -jnp.log(batch - 1.0)
                gradient = jax.grad(lambda z: sigmoid_validation(lambda a, b: z, points, points, batch))(logit)
                np.testing.assert_allclose(gradient, 0, atol=1e-6)
        self.assertIs(validation_objective('infonce', 16), bmi_eval.infonce)
        self.assertIs(validation_objective('infonce_representation', 16), bmi_eval.infonce)
        self.assertIs(validation_objective('nwj', 16), bmi_eval.nwj)

    def test_best_checkpoint_and_method_stopping(self):
        self.assertEqual(self.cfg.train.methods.sigmi.learning_rate, .01)
        self.assertEqual(self.cfg.train.methods.infonce_representation.patience, 8)
        self.assertEqual(self.cfg.train.methods.infonce.learning_rate, .1)
        self.assertEqual(self.cfg.train.methods.nwj.patience, 2)
        self.cfg.train.steps = 10
        self.cfg.train.log_every = 2
        x = np.linspace(-1, 1, 32, dtype=np.float32)[:, None]
        data = dict(x=x, y=x[::-1].copy(), train_indices=np.arange(16), test_indices=np.arange(16, 32))
        key = jax.random.PRNGKey(0)
        constant_score = lambda model, xs, ys: jnp.asarray(0.0)
        with TemporaryDirectory() as temporary:
            for method in self.cfg.methods:
                self.cfg.train.methods[method].patience = 2
                self.cfg.train.methods[method].min_steps = 0
                model, _ = make_critic(method, key, 1, 1, self.cfg.critic, 8)
                directory = Path(temporary) / method
                directory.mkdir()
                with patch.object(runner, 'validation_objective', return_value=constant_score):
                    best, metadata = runner.train_model(model, method, data, self.cfg, 8, key, directory)
                self.assertEqual(metadata['steps'], 6)
                self.assertEqual(metadata['best_step'], 2)
                self.assertTrue(metadata['early_stopping_triggered'])
                saved = eqx.tree_deserialise_leaves(directory / 'critic.eqx', model)
                last = eqx.tree_deserialise_leaves(directory / 'last.eqx', model)
                for left, right in zip(jax.tree_util.tree_leaves(best), jax.tree_util.tree_leaves(saved)):
                    np.testing.assert_array_equal(left, right)
                self.assertTrue(any(not np.array_equal(left, right) for left, right in zip(jax.tree_util.tree_leaves(best), jax.tree_util.tree_leaves(last))))
            self.cfg.train.methods.sigmi.min_steps = 8
            directory = Path(temporary) / 'minimum'
            directory.mkdir()
            model, _ = make_critic('sigmi', key, 1, 1, self.cfg.critic, 8)
            with patch.object(runner, 'validation_objective', return_value=constant_score):
                _, metadata = runner.train_model(model, 'sigmi', data, self.cfg, 8, key, directory)
            self.assertEqual(metadata['steps'], 8)
            self.cfg.train.early_stopping = False
            directory = Path(temporary) / 'disabled'
            directory.mkdir()
            with patch.object(runner, 'validation_objective', return_value=constant_score):
                _, metadata = runner.train_model(model, 'sigmi', data, self.cfg, 8, key, directory)
            self.assertEqual(metadata['steps'], 10)
            self.assertFalse(metadata['early_stopping_triggered'])

    def test_final_queries_are_independent_and_reused(self):
        self.cfg.n_samples = 32
        self.cfg.evaluation.n_samples = 16
        task = OracleTask(self.cfg.tasks.x, 64)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data, _, _ = runner.prepare_data(task, self.cfg, 0, directory)
            final = runner.prepare_evaluation(task, self.cfg, 0, data, directory)
            x, y, truth = task.sample(16, sample_key(0, self.cfg.evaluation.stream))
            np.testing.assert_allclose(final['x'], (x-data['mean_x'])/data['scale_x'])
            np.testing.assert_array_equal(final['truth'], truth)
            with patch.object(task, 'sample', side_effect=AssertionError('cached draw must be reused')):
                cached = runner.prepare_evaluation(task, self.cfg, 0, data, directory)
            np.testing.assert_array_equal(cached['x'], final['x'])
            self.assertFalse(np.array_equal(final['x'], data['x'][data['test_indices']]))

    def test_upstream_files_and_plot_functions_unchanged(self):
        hashes = json.loads((ROOT / 'upstream/SHA256.json').read_text())
        for name, expected in hashes.items():
            self.assertEqual(hashlib.sha256((ROOT / 'upstream' / name).read_bytes()).hexdigest(), expected)
        original = ast.parse((ROOT / 'upstream/visualizing_critics.py').read_text())
        actual = ast.parse((ROOT / 'bmi_plot_functions.py').read_text())
        actual_functions = {n.name: ast.dump(n) for n in actual.body if isinstance(n, ast.FunctionDef)}
        for node in original.body:
            if isinstance(node, ast.FunctionDef) and node.name in ('plot_grid', 'remove_nce_dofs'):
                self.assertEqual(ast.dump(node), actual_functions[node.name])
        smk = (ROOT / 'upstream/how_good_integration_is.smk').read_text()
        function = ast.parse(smk[smk.index('def plot_estimates('):smk.index('\n\nrule plot_performance_all:')]).body[0]
        self.assertEqual(ast.dump(function), actual_functions['plot_estimates'])


if __name__ == '__main__':
    unittest.main()
