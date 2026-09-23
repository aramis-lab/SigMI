"""our single entry point: all tasks, fits, evaluations, resume checks and artifacts.

The imported BMI samplers, MLP, batch sampling, optimizer loop and MI objectives
are unchanged. See README.md for the complete, explicit protocol delta.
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
from omegaconf import DictConfig, OmegaConf
from sklearn.preprocessing import StandardScaler
from bmi.estimators.neural._basic_training import basic_training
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


def train_model(model, method, data, cfg, batch, fit_key, directory):
    marker = directory / 'training.json'
    if marker.exists():
        return eqx.tree_deserialise_leaves(directory / 'critic.eqx', model), json.loads(marker.read_text())
    ix = data['train_indices']
    x, y = jnp.asarray(data['x'][ix]), jnp.asarray(data['y'][ix])
    held_out = data['test_indices']
    validation_x, validation_y = jnp.asarray(data['x'][held_out]), jnp.asarray(data['y'][held_out])
    start = perf_counter()
    log, model = basic_training(fit_key, model, OBJECTIVES[method], x, y,
        mi_formula_test=validation_objective(method, batch),
        xs_test=validation_x, ys_test=validation_y, batch_size=batch,
        max_n_steps=cfg.train.steps, test_every_n_steps=cfg.train.log_every,
        early_stopping=cfg.train.early_stopping, learning_rate=cfg.train.learning_rate, verbose=False)
    # BMI stops after two held-out checks without a new best score and returns
    # the final critic; it does not restore the best-scoring checkpoint.
    assert all(np.isfinite(a).all() for a in jax.tree_util.tree_leaves(model))
    metadata = dict(seconds=perf_counter() - start, steps=log.additional_information['n_training_steps'],
                    train_objective=log._mi_train_history,
                    validation_objective=log._mi_test_history,
                    best_validation_objective=float(log.final_mi),
                    early_stopping_triggered=bool(log.early_stop()))
    assert 0 < metadata['steps'] <= cfg.train.steps
    eqx.tree_serialise_leaves(directory / 'critic.eqx', model)
    write_json(marker, metadata)
    return model, metadata


def run_method(task, task_name, cfg, seed, batch, method, data, init_key, fit_key, out):
    directory = out / task_name / f'seed_{seed}' / f'batch_{batch}' / method
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'complete.json').exists():
        return
    print(f'{task_name} seed={seed} B={batch} {method}', flush=True)
    model, architecture = make_critic(method, init_key, task.task.dim_x, task.task.dim_y, cfg.critic, batch)
    model, training = train_model(model, method, data, cfg, batch, fit_key, directory)
    ix = data['test_indices']
    truth = data['truth'][ix]
    x, y = jnp.asarray(data['x'][ix]), jnp.asarray(data['y'][ix])
    pmi, raw, mi = evaluate(model, method, x, y, batch)
    np.savez_compressed(directory / 'pointwise.npz', truth=truth, pmi=pmi, raw_critic=raw)
    summary = dict(task=task_name, task_id=task.task.id, seed=seed, batch_size=batch,
                   method=method, estimator=LABELS[method], **architecture,
                   training_steps=training['steps'], train_seconds=training['seconds'],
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
        # Release compiled shapes before moving to the next dimensionality.
        jax.clear_caches()
    make_artifacts(cfg, out)
    run_reference_study(cfg, out)
    count = len(cfg.task_names) * len(cfg.seeds) * len(list(fit_schedule(cfg)))
    write_json(out / 'complete.json', dict(completed_fits=count, artifacts_complete=True))
    print(f'Completed {count} fits and all artifacts: {out}', flush=True)


if __name__ == '__main__':
    main()
