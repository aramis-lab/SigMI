"""our orchestration of artifacts; BMI's plotting/centering functions stay verbatim.

All aggregate tables keep datasets separate. Bands are SD, never standard errors.
Integration bands pool training seeds and evaluation draws; batch bands use
training seeds only. Profile/surface figures use the configured illustrative fit.
"""

import json
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pmi_estimation_bmi import bmi_plot_functions as bmi_plot
from pmi_estimation_bmi.schedule import fit_schedule
from pmi_estimation_bmi.integration_store import integration_key, read_integrations
from pmi_estimation_bmi.critics import make_critic, sigmi_pmi
from pmi_estimation_bmi.evaluation import pair_scores
from pmi_estimation_bmi.tasks import OracleTask


LABELS = {'sigmi': 'SigMI', 'infonce_representation': 'RepInfoNCE', 'infonce': 'InfoNCE', 'nwj': 'NWJ'}


def save_figure(fig, path, cfg):
    fig.savefig(path.with_suffix('.png'), dpi=cfg.plot.dpi)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)


def panel_grid(n, cfg):
    columns = min(cfg.plot.columns, n)
    rows = math.ceil(n / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows),
                             squeeze=False, constrained_layout=True)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()


def plot_profiles(cfg, out, task_name):
    directory = out / task_name
    fig, axes = plt.subplots(2, len(cfg.methods), figsize=(13, 6), constrained_layout=True)
    bins = np.linspace(*cfg.plot.histogram_range, cfg.plot.histogram_bins + 1)
    for col, method in enumerate(cfg.methods):
        path = directory / f'seed_{cfg.plot.seed}' / f'batch_{cfg.plot.batch_size}' / method / 'pointwise.npz'
        with np.load(path) as points:
            truth, pmi = points['truth'], points['pmi']
        axes[0, col].hist(truth, bins=bins, density=True, alpha=.4, color='green', label='Oracle PMI')
        axes[0, col].hist(pmi, bins=bins, density=True, alpha=.4, color='red', label='Estimated PMI')
        axes[0, col].set_title(LABELS[method])
        axes[0, col].set_xlabel('PMI (nats)')
        axes[0, col].legend(fontsize=8)
        ax = axes[1, col]
        ax.scatter(truth[:cfg.plot.scatter_points], pmi[:cfg.plot.scatter_points], s=3, alpha=.3)
        low, high = min(truth.min(), pmi.min()), max(truth.max(), pmi.max())
        ax.plot([low, high], [low, high], 'k:', linewidth=1)
        ax.set_xlabel('Oracle PMI (nats)')
        ax.set_ylabel('Estimated PMI (nats)')
    fig.suptitle(f'{task_name}: independent test pairs; seed={cfg.plot.seed}, B={cfg.plot.batch_size}\nInfoNCE estimates use BMI sample normalization; SigMI/NWJ need no reference')
    save_figure(fig, directory / 'profiles_and_pairs', cfg)


def plot_surfaces(cfg, out, task_name, task):
    directory = out / task_name
    seed_directory = directory / f'seed_{cfg.plot.seed}'
    with np.load(seed_directory / 'samples.npz') as data:
        mean_x, scale_x, mean_y, scale_y = data['mean_x'], data['scale_x'], data['mean_y'], data['scale_y']
    x, y, truth = task.grid(cfg.plot.extent, cfg.plot.grid_steps)
    fig, axes = plt.subplots(2, len(cfg.methods), figsize=(12, 6), constrained_layout=True)
    key = jax.random.split(jax.random.PRNGKey(cfg.plot.seed), 3)[0]
    for col, method in enumerate(cfg.methods):
        model, _ = make_critic(method, key, 1, 1, cfg.critic, cfg.plot.batch_size)
        model = eqx.tree_deserialise_leaves(seed_directory / f'batch_{cfg.plot.batch_size}' / method / 'critic.eqx', model)
        scores = pair_scores(model, (x - mean_x) / scale_x, (y - mean_y) / scale_y).reshape(truth.shape)
        if method == 'sigmi':
            scores, oracle = sigmi_pmi(scores, cfg.plot.batch_size), truth
            title = 'SigMI: corrected logit'
        elif method == 'nwj':
            scores, oracle = scores - 1, truth
            title = 'NWJ: f - 1'
        else:
            # EXACT BMI centering on the plotting grid, not PMI normalization.
            scores, oracle = bmi_plot.remove_nce_dofs(scores), bmi_plot.remove_nce_dofs(truth)
            title = f'{LABELS[method]}: f - mean_y'
        for row, values in enumerate((scores, oracle)):
            bmi_plot.plot_grid(axes[row, col], values, xrange=tuple(cfg.plot.extent),
                vmin=cfg.plot.pmi_limits[0], vmax=cfg.plot.pmi_limits[1], cmap='jet')
            axes[row, col].set_title(title if row == 0 else ('PMI - mean_y' if 'infonce' in method else 'PMI'))
            axes[row, col].set_xlabel('x')
            axes[row, col].set_ylabel('y')
    fig.suptitle(f'{task_name}: BMI critic-surface comparison; seed={cfg.plot.seed}, B={cfg.plot.batch_size}')
    save_figure(fig, directory / 'critic_surfaces', cfg)


def make_artifacts(cfg, out):
    records, integration = [], []
    for task_name in cfg.task_names:
        for seed in cfg.seeds:
            for batch, method in fit_schedule(cfg):
                directory = out / task_name / f'seed_{seed}' / f'batch_{batch}' / method
                assert json.loads((directory / 'complete.json').read_text())['complete']
                records.append(json.loads((directory / 'metrics.json').read_text()))
                if batch == cfg.integration.batch_size:
                    table = read_integrations(directory / 'integration.json')
                    for n in cfg.integration.sizes:
                        for s in cfg.integration.seeds:
                            integration.append(table[integration_key(n, s)])
    metrics, estimates = pd.DataFrame(records), pd.DataFrame(integration)
    metrics.to_csv(out / 'results.csv', index=False)
    estimates.to_csv(out / 'integration.csv', index=False)
    counts = metrics[['task', 'method', 'parameters', 'baseline_parameters', 'parameter_ratio', 'representation_hidden']].drop_duplicates()
    counts.to_csv(out / 'parameter_counts.csv', index=False)
    summary = metrics.groupby(['task', 'batch_size', 'estimator'])[['pmi_mae', 'pmi_rmse', 'pmi_bias', 'mi_estimate', 'mi_error']].agg(['mean', 'std'])
    summary.to_csv(out / 'summary.csv')
    (out / 'benchmark.html').write_text('<html><meta charset="utf-8"><title>BMI BMM study</title><body>'
        '<h1>BMI BMM study</h1><p>Best validation checkpoints; independent final queries. Mean and SD across training seeds. One-seed SD is undefined. '
        'InfoNCE PMI errors use sample normalization; SigMI/NWJ pair scores are reference-free. '
        'Integration curves use joint evaluation size N, not an independent reference size.</p>'
        + summary.to_html(float_format=lambda x: f'{x:.4f}') + '<h2>Parameter budgets</h2>'
        + counts.to_html(index=False) + '</body></html>')
    fig, axes = panel_grid(len(cfg.task_names), cfg)
    for ax, task_name in zip(axes, cfg.task_names):
        directory = out / task_name
        subset = estimates[estimates.task == task_name]
        subset.to_csv(directory / 'integration.csv', index=False)
        truth = float(metrics[metrics.task == task_name].mi_true.iloc[0])
        (directory / 'ground_truth.json').write_text(json.dumps(dict(mi_mean=truth)))
        # Actual upstream plotting function, not a lookalike implementation.
        bmi_plot.plot_estimates(ax, directory / 'integration.csv', directory / 'ground_truth.json')
        ax.set_title(task_name)
        ax.set_xscale('log', base=2)
        ax.set_xlabel('Evaluation points N')
        ax.set_ylabel('MI estimate (nats)')
        ax.spines[['right', 'top']].set_visible(False)
        single, single_ax = plt.subplots(figsize=(5, 3.5), constrained_layout=True)
        bmi_plot.plot_estimates(single_ax, directory / 'integration.csv', directory / 'ground_truth.json')
        single_ax.set_xscale('log', base=2)
        single_ax.set_xlabel('Evaluation points N')
        single_ax.set_ylabel('MI estimate (nats)')
        single_ax.set_title(task_name)
        single_ax.legend(fontsize=8)
        save_figure(single, directory / 'integration', cfg)
        plot_profiles(cfg, out, task_name)
        task = OracleTask(cfg.tasks[task_name], cfg.mi_samples)
        if task.task.dim_x == task.task.dim_y == 1:
            plot_surfaces(cfg, out, task_name, task)
    axes[0].legend(fontsize=7)
    fig.suptitle(f'BMI integration protocol, frozen critics at B={cfg.integration.batch_size}; bands: SD across training seeds and evaluation draws')
    save_figure(fig, out / 'integration_all_tasks', cfg)
    for metric, label in [('pmi_mae', 'PMI MAE (nats)'), ('mi_error', 'MI error (nats)')]:
        fig, axes = panel_grid(len(cfg.task_names), cfg)
        for ax, task_name in zip(axes, cfg.task_names):
            task_metrics = metrics[metrics.task == task_name]
            for method in cfg.batch_sweep_methods:
                data = task_metrics[task_metrics.method == method].groupby('batch_size')[metric].agg(['mean', 'std'])
                points, mean, std = data.index.to_numpy(), data['mean'].to_numpy(), data['std'].to_numpy()
                name = LABELS[method]
                ax.plot(points, mean, marker=bmi_plot.ESTIMATOR_MARKERS[name], color=bmi_plot.ESTIMATOR_COLORS[name], label=name)
                if len(cfg.seeds) > 1:
                    ax.fill_between(points, mean - std, mean + std, alpha=.15, color=bmi_plot.ESTIMATOR_COLORS[name])
            ax.set_title(task_name)
            ax.set_xscale('log', base=2)
            ax.set_xticks(list(cfg.batch_sizes), list(cfg.batch_sizes))
            ax.set_xlabel('Training batch size B')
            ax.set_ylabel(label)
        axes[0].legend(fontsize=7)
        fig.suptitle(f'Fixed independent test size; bands: SD across {len(cfg.seeds)} training seeds')
        save_figure(fig, out / f'batch_{metric}_all_tasks', cfg)
