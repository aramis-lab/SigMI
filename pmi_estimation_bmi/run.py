"""our single entry point: all tasks, fits, evaluations, resume checks and artifacts.

The imported BMI samplers, MLP and MI objectives are unchanged. Our loop
retains best checkpoints and uses explicit method settings; see PROTOCOL.md.
"""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import DictConfig, OmegaConf
from sklearn.preprocessing import StandardScaler
from bmi.estimators.neural._basic_training import get_batch
from bmi.estimators.neural._estimators import train_test_split
from bmi.utils import ProductSpace

from pmi_estimation_bmi.critics import OBJECTIVES, make_critic
from pmi_estimation_bmi.evaluation import errors, evaluate, mi_functional, validation_objective
from pmi_estimation_bmi.plots import make_artifacts
from pmi_estimation_bmi.tasks import OracleTask, sample_key
from pmi_estimation_bmi.reference import run_reference_study
from pmi_estimation_bmi.schedule import fit_schedule
from pmi_estimation_bmi.integration_store import integration_key, read_integrations, write_integrations


LABELS = {'sigmi': 'SigMI', 'infonce_representation': 'RepInfoNCE', 'infonce': 'InfoNCE', 'nwj': 'NWJ'}


def write_json(path, value):
    """publish markers only after their content is fully written."""
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def initialize_output(cfg):
    out = Path(cfg.output_dir).resolve()
    source = Path(__file__).parent
    upstream_hashes = json.loads((source / 'upstream/SHA256.json').read_text())
    for name, expected in upstream_hashes.items():
        assert hashlib.sha256((source / 'upstream' / name).read_bytes()).hexdigest() == expected
    files = [p for p in source.rglob('*') if p.is_file()
             and 'results' not in p.relative_to(source).parts
             and '__pycache__' not in p.parts and p.name != '.gitignore']
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    config = OmegaConf.to_container(cfg, resolve=True)
    del config['resume']
    manifest = dict(config=config, sources=hashes,
                    versions={p: version(p) for p in ('benchmark-mi', 'jax', 'jaxlib', 'equinox', 'optax', 'numpy', 'scikit-learn')})
    assert manifest['versions']['benchmark-mi'] == '0.1.3'
    if (out / 'manifest.json').exists():
        assert cfg.resume, f'Output already exists: {out}'
        assert json.loads((out / 'manifest.json').read_text()) == manifest, 'Config/code/environment changed: use a new output_dir.'
    else:
        out.mkdir(parents=True, exist_ok=True)
        for p in files:
            target = out / 'source' / p.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(p.read_bytes())
        OmegaConf.save(cfg, out / 'config.yaml', resolve=True)
        write_json(out / 'manifest.json', manifest)
    return out


def prepare_data(task, cfg, seed, directory):
    """BMI's full-sample standardization and 50/50 split, shared by every method."""
    init_key, split_key, fit_key = jax.random.split(jax.random.PRNGKey(seed), 3)
    if (directory / 'samples.npz').exists():
        with np.load(directory / 'samples.npz') as saved:
            return dict(saved), init_key, fit_key
    raw_x, raw_y, truth = task.sample(cfg.n_samples, sample_key(seed, cfg.sampling.training_stream))
    space = ProductSpace(raw_x, raw_y, standardize=True)
    # Retain the same affine map for all new evaluation draws (never refit it).
    scale_x, scale_y = StandardScaler().fit(raw_x), StandardScaler().fit(raw_y)
    indices = jnp.arange(cfg.n_samples)[:, None]
    train_i, test_i, _, _ = train_test_split(indices, indices, cfg.train_fraction, split_key)
    train_i, test_i = np.asarray(train_i[:, 0]), np.asarray(test_i[:, 0])
    x, y = jnp.asarray(space.x), jnp.asarray(space.y)
    data = dict(raw_x=np.asarray(raw_x), raw_y=np.asarray(raw_y), truth=np.asarray(truth),
                x=np.asarray(x), y=np.asarray(y), train_indices=train_i, test_indices=test_i,
                mean_x=scale_x.mean_, scale_x=scale_x.scale_, mean_y=scale_y.mean_, scale_y=scale_y.scale_)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / 'samples.npz', **data)
    return data, init_key, fit_key


def prepare_evaluation(task, cfg, seed, data, directory):
    """draw independent final queries; reuse the training-derived standardization."""
    path = directory / 'evaluation.npz'
    if not path.exists():
        x, y, truth = task.sample(cfg.evaluation.n_samples, sample_key(seed, cfg.evaluation.stream))
        np.savez_compressed(path, x=(x-data['mean_x'])/data['scale_x'],
            y=(y-data['mean_y'])/data['scale_y'], truth=truth)
    with np.load(path) as saved:
        return dict(saved)


def train_model(model, method, data, cfg, batch, fit_key, directory):
    marker = directory / 'training.json'
    if marker.exists():
        return eqx.tree_deserialise_leaves(directory / 'critic.eqx', model), json.loads(marker.read_text())
    policy = cfg.train.methods[method]
    optimizer = optax.adam(policy.learning_rate)
    state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    objective = OBJECTIVES[method]
    validation = eqx.filter_jit(validation_objective(method, batch))

    @eqx.filter_jit
    def step(model, state, x, y):
        value, grad = eqx.filter_value_and_grad(lambda m: -objective(m, x, y))(model)
        updates, state = optimizer.update(grad, state, eqx.filter(model, eqx.is_inexact_array))
        return eqx.apply_updates(model, updates), state, -value

    ix, vx = data['train_indices'], data['test_indices']
    x, y = jnp.asarray(data['x'][ix]), jnp.asarray(data['y'][ix])
    xv, yv = jnp.asarray(data['x'][vx]), jnp.asarray(data['y'][vx])
    best_score, stale, best_step = -float('inf'), 0, 0
    history, train_history = [], []
    best = model
    start = perf_counter()
    for n, batch_key in enumerate(jax.random.split(fit_key, cfg.train.steps), 1):
        bx, by = get_batch(x, y, batch_key, batch)
        model, state, value = step(model, state, bx, by)
        train_history.append([n, float(value)])
        if n % cfg.train.log_every == 0:
            score = float(validation(model, xv, yv))
            assert np.isfinite(score)
            history.append([n, score])
            if score > best_score:
                best, best_score, best_step, stale = model, score, n, 0
                eqx.tree_serialise_leaves(directory / 'best.eqx', best)
            else:
                stale += 1
            if cfg.train.early_stopping and n >= policy.min_steps and stale >= policy.patience:
                break
    eqx.tree_serialise_leaves(directory / 'last.eqx', model)
    assert all(np.isfinite(a).all() for a in jax.tree_util.tree_leaves(best))
    eqx.tree_serialise_leaves(directory / 'critic.eqx', best)
    metadata = dict(steps=n, best_step=best_step, checkpoint='best_validation',
        learning_rate=policy.learning_rate, patience=policy.patience, min_steps=policy.min_steps,
        early_stopping_triggered=bool(cfg.train.early_stopping and n >= policy.min_steps and stale >= policy.patience), best_validation_objective=best_score,
        seconds=perf_counter()-start, validation_objective=history, train_objective=train_history)
    write_json(marker, metadata)
    return best, metadata


def run_method(task, task_name, cfg, seed, batch, method, data, init_key, fit_key, out):
    directory = out / task_name / f'seed_{seed}' / f'batch_{batch}' / method
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'complete.json').exists():
        return
    print(f'{task_name} seed={seed} B={batch} {method}', flush=True)
    model, architecture = make_critic(method, init_key, task.task.dim_x, task.task.dim_y, cfg.critic, batch)
    model, training = train_model(model, method, data, cfg, batch, fit_key, directory)
    final = prepare_evaluation(task, cfg, seed, data, out / task_name / f'seed_{seed}')
    truth = final['truth']
    x, y = jnp.asarray(final['x']), jnp.asarray(final['y'])
    pmi, raw, mi = evaluate(model, method, x, y, batch)
    np.savez_compressed(directory / 'pointwise.npz', truth=truth, pmi=pmi, raw_critic=raw)
    summary = dict(task=task_name, task_id=task.task.id, seed=seed, batch_size=batch,
                   method=method, estimator=LABELS[method], **architecture,
                   training_steps=training['steps'], best_step=training['best_step'], checkpoint=training['checkpoint'],
                   learning_rate=training['learning_rate'], patience=training['patience'],
                   train_seconds=training['seconds'],
                   early_stopping_triggered=training['early_stopping_triggered'],
                   mi_estimate=mi, mi_true=float(task.task.mutual_information),
                   oracle_test_mean=float(truth.mean()), **errors(pmi, truth))
    summary['mi_error'] = summary['mi_estimate'] - summary['mi_true']
    # Raw InfoNCE scores are saved for inspection, but never labelled absolute PMI.
    summary['pmi_requires_reference'] = method in ('infonce', 'infonce_representation')
    write_json(directory / 'metrics.json', summary)
    if batch == cfg.integration.batch_size:
        dest = directory / 'integration.json'
        integrations = read_integrations(dest)
        for n in cfg.integration.sizes:
            for evaluation_seed in cfg.integration.seeds:
                key = integration_key(n, evaluation_seed)
                if key in integrations:
                    continue
                rx, ry, oracle = task.sample(n, sample_key(evaluation_seed, cfg.integration.stream))
                rx = (rx - jnp.asarray(data['mean_x'])) / jnp.asarray(data['scale_x'])
                ry = (ry - jnp.asarray(data['mean_y'])) / jnp.asarray(data['scale_y'])
                estimate = float(mi_functional(model, method, rx, ry, batch))
                assert np.isfinite(estimate)
                integrations[key] = dict(task=task_name, estimator=LABELS[method], method=method,
                    training_seed=seed, evaluation_seed=evaluation_seed, batch_size=batch,
                    n_points=n, estimate=estimate, oracle_mc=float(oracle.mean()))
                write_integrations(dest, integrations)
    write_json(directory / 'complete.json', dict(complete=True))


@hydra.main(version_base=None, config_path='config', config_name='suite')
def main(cfg: DictConfig):
    assert cfg.evaluation.stream not in (cfg.sampling.training_stream, cfg.integration.stream, cfg.reference.pool_stream, cfg.reference.subset_stream)
    assert cfg.evaluation.n_samples >= 2
    assert list(cfg.methods) == ['sigmi', 'infonce_representation', 'infonce', 'nwj']
    assert cfg.plot.seed in cfg.seeds and cfg.plot.batch_size in cfg.batch_sizes
    assert cfg.integration.batch_size == cfg.reference.batch_size == cfg.plot.batch_size == cfg.baseline_batch_size
    assert max(cfg.batch_sizes) <= int(cfg.n_samples * cfg.train_fraction)
    assert min(cfg.integration.sizes) >= 2
    assert 0 < cfg.train.log_every <= cfg.train.steps
    out = initialize_output(cfg)
    for task_name in cfg.task_names:
        task = OracleTask(cfg.tasks[task_name], cfg.mi_samples)
        for seed in cfg.seeds:
            data, init_key, fit_key = prepare_data(task, cfg, seed, out / task_name / f'seed_{seed}')
            for batch, method in fit_schedule(cfg):
                run_method(task, task_name, cfg, seed, batch, method, data, init_key, fit_key, out)
        print(f'{task_name}: completed all fits and evaluations', flush=True)
    make_artifacts(cfg, out)
    run_reference_study(cfg, out)
    count = len(cfg.task_names) * len(cfg.seeds) * len(list(fit_schedule(cfg)))
    write_json(out / 'complete.json', dict(completed_fits=count, artifacts_complete=True))
    print(f'Completed {count} fits and all artifacts: {out}', flush=True)


if __name__ == '__main__':
    main()
