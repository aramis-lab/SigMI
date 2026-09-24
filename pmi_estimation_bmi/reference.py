"""our fixed-query reference experiment, separate from BMI's integration protocol.

Queries never enter the reference denominator. Saved pools, subset indices and
per-pair predictions allow later analysis without repeating critic inference.
"""

import hashlib
import json
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from pmi_estimation_bmi.critics import make_critic, sigmi_pmi
from pmi_estimation_bmi.evaluation import pair_scores, errors
from pmi_estimation_bmi.plots import LABELS, bmi_plot, panel_grid, plt, save_figure
from pmi_estimation_bmi.tasks import OracleTask, sample_key


@eqx.filter_jit
def reference_pmi(critic, method, xs, ys, reference_y, batch):
    """score fixed joint pairs; only InfoNCE uses the independent reference y's."""
    raw = pair_scores(critic, xs, ys)
    if method == 'sigmi':
        return sigmi_pmi(raw, batch)
    if method == 'nwj':
        return raw - 1
    assert method in ('infonce', 'infonce_representation')

    def row(_, x):
        scores = jax.vmap(critic, in_axes=(None, 0))(x, reference_y)
        return None, jax.scipy.special.logsumexp(scores) - jnp.log(len(reference_y))

    _, log_z = jax.lax.scan(row, None, xs)
    return raw - log_z


def run_reference_study(cfg, out):
    """reload completed fits; never train or modify the stock integration outputs."""
    ref = cfg.reference
    assert ref.batch_size in cfg.batch_sizes
    assert 0 < min(ref.sizes) <= max(ref.sizes) <= ref.pool_size
    assert all((size + 1) & size == 0 for size in ref.sizes)
    assert len(ref.subset_seeds) >= 2 and len(set(ref.subset_seeds)) == len(ref.subset_seeds)
    assert ref.pool_stream not in (cfg.sampling.training_stream, cfg.integration.stream)
    assert ref.subset_stream not in (cfg.sampling.training_stream, cfg.integration.stream, ref.pool_stream)
    root = out / 'reference_sweep'
    root.mkdir(parents=True, exist_ok=True)
    # Independent provenance permits adding this analysis to an older saved run.
    manifest = dict(reference=OmegaConf.to_container(ref, resolve=True),
                    source_run_sha256=hashlib.sha256((out / 'manifest.json').read_bytes()).hexdigest(),
                    analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = root / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest, 'Reference analysis changed: preserve this analysis and use a fresh analysis directory.'
    else:
        path.write_text(json.dumps(manifest, indent=2))
        (root / 'reference_source.py').write_bytes(Path(__file__).read_bytes())
    records = []
    for task_name in cfg.task_names:
        task = OracleTask(cfg.tasks[task_name], cfg.mi_samples)
        for seed in cfg.seeds:
            original = out / task_name / f'seed_{seed}'
            destination = root / task_name / f'seed_{seed}'
            destination.mkdir(parents=True, exist_ok=True)
            with np.load(original / 'samples.npz') as saved:
                data = dict(saved)
            with np.load(original / 'evaluation.npz') as final:
                x, y, truth = jnp.asarray(final['x']), jnp.asarray(final['y']), final['truth']
            ix = np.arange(len(truth))
            pool_path = destination / 'reference_pool.npz'
            if not pool_path.exists():
                rx, ry, _ = task.sample(ref.pool_size, sample_key(seed, ref.pool_stream))
                np.savez_compressed(pool_path, raw_x=rx, raw_y=ry,
                    y=(ry - data['mean_y']) / data['scale_y'])
            with np.load(pool_path) as pool:
                reference_y = jnp.asarray(pool['y'])
            # Nested uniform subsets within each repeat, shared across all methods.
            indices = np.stack([np.asarray(jax.random.permutation(
                jax.random.fold_in(sample_key(seed, ref.subset_stream), repeat), ref.pool_size))
                for repeat in ref.subset_seeds])
            np.savez_compressed(destination / 'queries_and_subsets.npz',
                query_indices=ix, truth=truth, subset_indices=indices,
                subset_seeds=np.asarray(ref.subset_seeds))
            key = jax.random.split(jax.random.PRNGKey(seed), 3)[0]
            for method in cfg.methods:
                fit = original / f'batch_{ref.batch_size}' / method
                assert (fit / 'training.json').exists()
                model, _ = make_critic(method, key, task.task.dim_x, task.task.dim_y, cfg.critic, ref.batch_size)
                model = eqx.tree_deserialise_leaves(fit / 'critic.eqx', model)
                target = destination / method
                target.mkdir(exist_ok=True)
                path = target / 'predictions.npz'
                cached = {}
                if path.exists():
                    with np.load(path) as saved:
                        cached = dict(saved)
                # Invariant pointwise methods are evaluated and stored only once.
                keys = ['fixed'] if method in ('sigmi', 'nwj') else [f'r{size}' for size in ref.sizes]
                for score_key in keys:
                    if score_key in cached:
                        continue
                    if score_key == 'fixed':
                        prediction = np.asarray(reference_pmi(model, method, x, y, reference_y[:1], ref.batch_size))
                    else:
                        size = int(score_key[1:])
                        prediction = np.stack([np.asarray(reference_pmi(model, method, x, y,
                            reference_y[subset[:size]], ref.batch_size)) for subset in indices])
                    assert np.isfinite(prediction).all()
                    cached[score_key] = prediction
                    temporary = path.with_name('predictions.tmp.npz')
                    np.savez_compressed(temporary, **cached)
                    temporary.replace(path)
                for size in ref.sizes:
                    if method in ('sigmi', 'nwj'):
                        predictions = np.broadcast_to(cached['fixed'], (len(ref.subset_seeds), len(ix)))
                    else:
                        predictions = cached[f'r{size}']
                    pair_sd = np.std(predictions.astype(np.float64), axis=0, ddof=1)
                    for repeat, prediction in zip(ref.subset_seeds, predictions):
                        records.append(dict(task=task_name, training_seed=seed, method=method,
                            estimator=LABELS[method], batch_size=ref.batch_size, reference_size=size,
                            subset_seed=repeat, mean_pair_sd=float(pair_sd.mean()), **errors(prediction, truth)))
        jax.clear_caches()
    frame = pd.DataFrame(records)
    frame.to_csv(root / 'results.csv', index=False)
    # First average repeats within each fit; plot SD between training seeds.
    fits = frame.groupby(['task', 'estimator', 'training_seed', 'reference_size'])[
        ['pmi_mae', 'pmi_rmse', 'pmi_bias', 'mean_pair_sd']].mean().reset_index()
    fits.to_csv(root / 'per_fit.csv', index=False)
    fits.groupby(['task', 'estimator', 'reference_size'])[
        ['pmi_mae', 'pmi_rmse', 'pmi_bias', 'mean_pair_sd']].agg(['mean', 'std']).to_csv(root / 'summary.csv')
    for metric, label in [('pmi_mae', 'PMI MAE (nats)'), ('mean_pair_sd', 'Mean per-pair SD across reference subsets (nats)')]:
        fig, axes = panel_grid(len(cfg.task_names), cfg)
        for ax, task_name in zip(axes, cfg.task_names):
            for method in cfg.methods:
                name = LABELS[method]
                values = fits[(fits.task == task_name) & (fits.estimator == name)]
                summary = values.groupby('reference_size')[metric].agg(['mean', 'std'])
                r, mean, sd = summary.index.to_numpy(), summary['mean'].to_numpy(), summary['std'].to_numpy()
                color = bmi_plot.ESTIMATOR_COLORS[name]
                ax.plot(r + 1, mean, label=name, color=color, marker=bmi_plot.ESTIMATOR_MARKERS[name])
                if len(cfg.seeds) > 1:
                    ax.fill_between(r + 1, mean-sd, mean+sd, color=color, alpha=.15)
            ax.set_title(task_name)
            ax.set_xscale('log', base=2)
            ax.set_xticks([size + 1 for size in ref.sizes],
                [rf'$2^{{{int(np.log2(size + 1))}}}-1$' for size in ref.sizes],
                fontsize=7, rotation=45)
            ax.set_xlabel(r'Reference samples $R=2^k-1$')
            ax.set_ylabel(label)
        axes[0].legend(fontsize=7)
        fig.suptitle('Fixed held-out query pairs\nBands: SD across training seeds', fontsize=10)
        save_figure(fig, root / metric, cfg)
    (root / 'complete.json').write_text(json.dumps(dict(complete=True, records=len(frame))))


@hydra.main(version_base=None, config_path='config', config_name='suite')
def main(cfg):
    """add reference analysis to a saved study without entering the training runner."""
    out = Path(cfg.output_dir).resolve()
    saved = OmegaConf.load(out / 'config.yaml')
    saved.reference = cfg.reference
    run_reference_study(saved, out)


if __name__ == '__main__':
    main()
