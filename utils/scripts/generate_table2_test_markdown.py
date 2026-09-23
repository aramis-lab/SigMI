"""write table 2 test means and population standard deviations with run provenance."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median, pstdev

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import yaml


DATASETS = ('lumir', 'resect')
METHODS = ('LoCoR', 'ANTs SyN', 'multiGradICON', 'SynthMorph', 'Best SigMI (ours)')
KEYS = {
    'lumir': ('lumir_public_dice', 'lumir_public_dice_mean', 'identity_lumir_public_dice'),
    'resect': ('curious2018_tre_mean_mm', 'curious2018_tre_mean_mm', 'identity_curious2018_tre_mean_mm'),
}


def read_run(path, dataset):
    """validate the test arm and compute casewise statistics like table 1."""
    cfg = yaml.safe_load((path / '.hydra/config.yaml').read_text())
    reg = cfg['eval']['registration']
    assert reg['dataset']['split'] == 'test', path
    assert reg['dataset']['sample_ids'] is None and reg['dataset']['n_samples'] is None, path
    assert reg['data']['name'] == dataset, path
    artifact = path / reg['artifact_dir']
    result = json.loads((artifact / 'results.json').read_text())
    with (artifact / 'sample_metrics.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    count = 18 if dataset == 'lumir' else 14
    ids = [row['sample_id'] for row in rows]
    assert len(rows) == len(set(ids)) == result['num_samples'] == count, path
    assert all(row['local_metrics_computed'] == 'True' for row in rows), path
    key, aggregate_key, identity_key = KEYS[dataset]
    values = [float(row[key]) for row in rows]
    identity = {row['sample_id']: float(row[identity_key]) for row in rows}
    assert all(math.isfinite(v) for v in values + list(identity.values())), path
    assert math.isclose(fmean(values), result[aggregate_key], rel_tol=1e-8, abs_tol=1e-8), path
    return (fmean(values), pstdev(values)), identity, values


def plot_distributions(distributions, output):
    """plot the actual case distributions; whiskers use the 1.5-IQR convention."""
    methods = ('Unregistered', *METHODS)
    colors = ('#81a9c7', '#75b58b', '#b8a4cb', '#d6a780', '#9cabb9', '#ee8c75')
    fig = Figure(figsize=(12, 6.2), facecolor='white')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.075, right=.985, bottom=.24, top=.77, wspace=.25)
    for index, (ax, dataset) in enumerate(zip(axes, DATASETS)):
        scale = 100 if dataset == 'lumir' else 1
        values = [[v * scale for v in distributions[method, dataset]] for method in methods]
        boxes = ax.boxplot(values, widths=.62, patch_artist=True, whis=1.5,
                           medianprops={'color': '#252525', 'linewidth': 1.4},
                           boxprops={'edgecolor': '#333333', 'linewidth': 1.1},
                           whiskerprops={'color': '#333333'}, capprops={'color': '#333333'},
                           flierprops={'marker': 'o', 'markersize': 3.5,
                                       'markerfacecolor': '#777777', 'markeredgecolor': '#333333'})
        for box, color in zip(boxes['boxes'], colors):
            box.set_facecolor(color)
        ax.set_xticks(range(1, 7))
        ax.set_xticklabels(['Unregistered', 'LoCoR', 'ANTs SyN', 'multiGradICON',
                            'SynthMorph', 'Best SigMI'], rotation=35, ha='right', fontsize=10)
        ax.axvline(5.5, color='#dce1e7', linewidth=.7, zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dce1e7', linestyle='--', linewidth=.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(.5, 6.5)
        low, high = min(map(min, values)), max(map(max, values))
        if dataset == 'lumir':
            ax.set_ylim(max(0, low - 5), min(100, high + 4))
            title, ylabel = '(a) LuMIR — Dice (%) ↑', 'Dice (%)'
        else:
            ax.set_ylim(0, high * 1.12)
            title, ylabel = '(b) RESECT — TRE (mm) ↓', 'TRE (mm)'
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=15, fontweight='bold', y=1.24)
        ax.text(0, 1.13, f'Medians · n={len(values[0])} pairs', transform=ax.transAxes,
                fontsize=9, color='#505965')
        medians = [median(sample) for sample in values]
        best_median = max(medians) if dataset == 'lumir' else min(medians)
        for x, sample in enumerate(values, 1):
            ax.text(x, 1.045, f'{median(sample):.2f}', transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=10,
                    fontweight='bold' if median(sample) == best_median else 'normal',
                    bbox={'facecolor': '#f0f3f6', 'edgecolor': 'none', 'pad': 4})
    for suffix in ('.png', '.pdf'):
        path = output.with_suffix(suffix)
        fig.savefig(path, dpi=220, facecolor='white')
        print(f'WROTE {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    runs = {}
    names = {'locor': 'LoCoR', 'ants_syn': 'ANTs SyN', 'synthmorph': 'SynthMorph'}
    for row in json.loads((repo / 'table2_test_runs.json').read_text()):
        for index, dataset in enumerate(DATASETS):
            runs[names[row['method']], dataset] = Path(row['root']) / f"{index}_{row['run_id']}"
    extra = {
        ('multiGradICON', 'lumir'): '20260920_044246_multigradicon_lumir_test_h100',
        ('multiGradICON', 'resect'): '20260922_030254_multigradicon_resect_test_usnorm_h100',
        ('Best SigMI (ours)', 'lumir'): '20260917_203142_table1_test_lumir_svf_sigmi9_mask07_h100dev',
        ('Best SigMI (ours)', 'resect'): '20260914_025034_table1_test_resect_svf_sigmi17_mask07_h100dev',
    }
    for key, run_id in extra.items():
        runs[key] = repo / 'outputs_multirun' / run_id / f'0_{run_id}'
    scores = {}
    baselines = {}
    distributions = {}
    for (method, dataset), path in runs.items():
        scores[method, dataset], identity, distributions[method, dataset] = read_run(path, dataset)
        if dataset in baselines:
            assert identity.keys() == baselines[dataset].keys(), path
            assert all(math.isclose(v, baselines[dataset][k], rel_tol=1e-7, abs_tol=1e-7)
                       for k, v in identity.items()), path
        else:
            baselines[dataset] = identity
    for dataset, identity in baselines.items():
        scores['Unregistered', dataset] = (fmean(identity.values()), pstdev(identity.values()))
        distributions['Unregistered', dataset] = list(identity.values())
    lines = ['# Table 2 — test-set registration performance', '',
             'Mean ± population standard deviation across 18 annotated LuMIR and 14 RESECT test pairs. '
             'Dice is percent; TRE is millimetres. All entries are test results.', '',
             '| Method | LuMIR Dice (%) ↑ | RESECT TRE (mm) ↓ |',
             '|---|---:|---:|']
    for method in ('Unregistered', *METHODS):
        cells = []
        for dataset in DATASETS:
            mean, std = scores[method, dataset]
            scale = 100 if dataset == 'lumir' else 1
            cells.append(f'{mean * scale:.2f} ± {std * scale:.2f}')
        lines.append(f'| {method} | {cells[0]} | {cells[1]} |')
    lines += ['', 'Best SigMI is the table 1 configuration: MultiresSVF + RF9 on LuMIR and '
              'MultiresSVF + RF17 on RESECT, both with masking probability 0.7. '
              'Standard deviations are computed from per-case metrics (ddof=0), not across HPO repeats.',
              '', '## Source runs', '']
    for method in METHODS:
        for dataset in DATASETS:
            lines.append(f'- {method}, {dataset}: `{runs[method, dataset]}`')
    output = args.output or repo / 'table2_test_markdown.md'
    plot_output = output.with_name('table2_test_boxplot')
    plot_distributions(distributions, plot_output)
    lines += ['', '## Per-case distributions', '',
              f'![Test-set box plots]({plot_output.with_suffix(".png").name})', '',
              'Boxes show the interquartile range, horizontal lines the median, whiskers extend '
              'to the most extreme observations within 1.5 IQR, and dots show outliers. '
              'Labels above boxes are actual per-case medians; the table reports means ± SD.']
    output.write_text('\n'.join(lines) + '\n')
    print(f'WROTE {output}')
    print('\n'.join(lines[:12]))


if __name__ == '__main__':
    main()
