"""plot full methods beside each metric's strongest table 1 test configuration."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib import rc_context, rcParamsDefault

from utils.scripts.generate_table2_test_markdown import DATASETS, read_run


METRICS = {'local_ncc': 'Squared LNCC', 'mattes_mi': 'Mattes MI', 'nmi': 'NMI',
           'srwcr': 'SRWCR', 'mindssc': 'MIND-SSC', 'anatomix': 'Anatomix',
           'sigmi9_mask07': 'SigMI', 'sigmi17_mask07': 'SigMI'}
FAMILIES = ('svf', 'ca', 'syn')
METHODS = ('Unregistered', 'multiGradICON', 'ANTs SyN', 'SynthMorph', 'LoCoR',
           'Squared LNCC', 'Mattes MI', 'NMI', 'SRWCR', 'MIND-SSC', 'Anatomix', 'SigMI')


def collect(repo):
    """select by mean test score, retaining exact run provenance and matched cases."""
    candidates = {}
    baselines = {}
    records = {}

    def record(path, dataset):
        stats, identity, values = read_run(path, dataset)
        if dataset in baselines:
            assert identity.keys() == baselines[dataset].keys(), path
            assert all(math.isclose(v, baselines[dataset][k], rel_tol=1e-7, abs_tol=1e-7)
                       for k, v in identity.items()), path
        else:
            baselines[dataset] = identity
        return {'run_dir': str(path), 'mean': stats[0], 'std': stats[1], 'values': values}

    # Only table 1 roots and immediate arms; never descend into HPO artifacts.
    for root in sorted((repo / 'outputs_multirun').glob('*table1*')):
        for override_path in sorted(root.glob('*/.hydra/overrides.yaml')):
            overrides = yaml.safe_load(override_path.read_text())
            selected = [v.removeprefix('eval/registration=table1/') for v in overrides
                        if v.startswith('eval/registration=table1/')]
            if not selected:
                continue
            assert len(selected) == 1
            parts = selected[0].split('_', 2)
            dataset, family, metric = parts
            if dataset not in DATASETS or metric not in METRICS:
                continue
            path = override_path.parents[1]
            cfg = yaml.safe_load((path / '.hydra/config.yaml').read_text())
            reg = cfg['eval']['registration']
            if not (path / reg['artifact_dir'] / 'results.json').is_file():
                continue
            key = (dataset, family, metric)
            assert key not in candidates, f'duplicate completed arm: {key}'
            candidates[key] = record(path, dataset) | {'solver': reg['solver']['name'],
                                                       'preset': selected[0]}
    for dataset in DATASETS:
        for family in FAMILIES:
            for metric in METRICS:
                assert (dataset, family, metric) in candidates, (dataset, family, metric)
        for label in dict.fromkeys(METRICS.values()):
            options = [r for (ds, _, metric), r in candidates.items()
                       if ds == dataset and METRICS[metric] == label]
            choose = max if dataset == 'lumir' else min
            records[label, dataset] = choose(options, key=lambda r: r['mean'])
    names = {'locor': 'LoCoR', 'ants_syn': 'ANTs SyN', 'synthmorph': 'SynthMorph'}
    for method, label in names.items():
        run_id = f'20260923_181204_table2_test_{method}'
        root = Path('/lustre/fsn1/projects/rech/yll/uqe36zn/outputs_multirun') / run_id
        for index, dataset in enumerate(DATASETS):
            path = root / f'{index}_{run_id}'
            records[label, dataset] = record(path, dataset)
    for dataset, run_id in {
        'lumir': '20260920_044246_multigradicon_lumir_test_h100',
        'resect': '20260922_030254_multigradicon_resect_test_usnorm_h100',
    }.items():
        records['multiGradICON', dataset] = record(
            repo / 'outputs_multirun' / run_id / f'0_{run_id}', dataset)
    for dataset in DATASETS:
        records['Unregistered', dataset] = {'values': list(baselines[dataset].values())}
    return records


def plot(records, output, all_metrics):
    """show three separated groups with actual case means and Tukey whiskers."""
    methods = METHODS if all_metrics else (*METHODS[:5], 'SigMI')
    positions = [1, 2.25, 3.25, 4.25, 5.25, *[6.5 + i for i in range(7)]] if all_metrics else [1, 2.25, 3.25, 4.25, 5.25, 6.5]
    # Softer shades of the line-plot palette; SigMI stays blue in both variants.
    palette = ['#aaaaaa', '#cf9b67', '#aa8cb3', '#c57e7c', '#8aaa82',
               '#91b8aa', '#ae917c', '#c5a0b6', '#b9ab76', '#7ea99a', '#9992b6', '#779ebd']
    colors = palette if all_metrics else [*palette[:5], palette[-1]]
    fig = Figure(figsize=(23 if all_metrics else 13, 5.0), facecolor='white')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.09, right=.85, bottom=.08, top=.80, wspace=.23)
    for ax, dataset in zip(axes, DATASETS):
        scale = 100 if dataset == 'lumir' else 1
        values = [[v * scale for v in records[method, dataset]['values']] for method in methods]
        boxes = ax.boxplot(values, positions=positions, widths=.62, patch_artist=True, whis=1.5,
                           medianprops={'color': '#252525', 'linewidth': 1.4},
                           boxprops={'edgecolor': '#333333', 'linewidth': 1.0},
                           whiskerprops={'color': '#444444'}, capprops={'color': '#444444'},
                           flierprops={'marker': 'o', 'markersize': 3,
                                       'markerfacecolor': '#888888', 'markeredgecolor': '#444444'})
        for box, color in zip(boxes['boxes'], colors):
            box.set_facecolor(color)
        ax.set_xticks([])
        for boundary in (1.625, 5.875):
            ax.axvline(boundary, color='#cdd3da', linewidth=.8, zorder=0)
        ax.set_xlim(.4, positions[-1] + .6)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dce1e7', linestyle='--', linewidth=.8)
        ax.spines[['top', 'right']].set_visible(False)
        low, high = min(map(min, values)), max(map(max, values))
        if dataset == 'lumir':
            ax.set_ylim(max(0, low - 4), min(100, high + 3))
            title, ylabel = 'LuMIR', 'Dice (%)'
        else:
            ax.set_ylim(0, high * 1.1)
            title, ylabel = 'RESECT', 'TRE (mm)'
        ax.set_ylabel(ylabel, fontsize=14)
        ax.tick_params(axis='y', labelsize=14)
        ax.set_title(title, fontsize=14, fontweight='bold', y=1.09, pad=4)
        ax.text(-.025, 1.005, 'Means', transform=ax.transAxes, fontsize=14,
                fontweight='bold', ha='right', va='baseline', color='#252525')
        ax.spines['left'].set_bounds(ax.get_ylim()[0], high)
        means = [fmean(v) for v in values]
        ranked = sorted(set(means), reverse=dataset == 'lumir')
        best, second = ranked[:2]
        second_labels = []
        for x, value in zip(positions, means):
            label = ax.text(x, 1.005, f'{value:.2f}', transform=ax.get_xaxis_transform(),
                    ha='center', fontsize=12, fontweight='bold' if value == best else 'normal',
                    bbox={'facecolor': '#f0f3f6', 'edgecolor': 'none', 'pad': 3})
            if value == second:
                second_labels.append(label)
        fig.canvas.draw()
        for label in second_labels:
            bounds = label.get_window_extent(fig.canvas.get_renderer())
            inverse = ax.transAxes.inverted()
            left, right = inverse.transform([(bounds.x0, bounds.y0 - 1.5),
                                              (bounds.x1, bounds.y0 - 1.5)])
            ax.plot([left[0], right[0]], [left[1], right[1]], transform=ax.transAxes,
                    color='#252525', linewidth=.7, clip_on=False, zorder=4)
    handles = [Patch(facecolor=color, edgecolor='#444444', label=method)
               for method, color in zip(methods, colors)]
    legend = fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.87, .44),
                        frameon=False, fontsize=14, handlelength=1.5, labelspacing=.35,
                        borderaxespad=0)
    fig.canvas.draw()
    assert legend.get_window_extent(fig.canvas.get_renderer()).x0 > axes[1].bbox.x1
    for suffix in ('.png', '.pdf'):
        path = output.with_suffix(suffix)
        fig.savefig(path, dpi=220, facecolor='white', bbox_inches='tight', pad_inches=.01)
        print(f'WROTE {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    output = args.output or repo / 'registration_groups_boxplot'
    records = collect(repo)
    # Match the default typography used by pmi_estimation_bmi/plots.py.
    with rc_context(rc=rcParamsDefault):
        for all_metrics, suffix in ((False, 'sigmi'), (True, 'all_metrics')):
            plot(records, output.with_name(f'{output.name}_{suffix}'), all_metrics)
    provenance = {'selection': 'highest mean test Dice / lowest mean test TRE across table 1 solvers; '
                  'SigMI also selected across RF9 and RF17; descriptive test-set comparison',
                  'boxplot': 'Q1-Q3, median, 1.5 IQR whiskers; dots are outliers',
                  'records': {ds: {method: records[method, ds] for method in METHODS} for ds in DATASETS}}
    output.with_suffix('.json').write_text(json.dumps(provenance, indent=2) + '\n')
    for ds in DATASETS:
        for method in METHODS[5:]:
            rec = records[method, ds]
            print(f"{ds}: {method}: {rec['preset']} mean={rec['mean']:.6f}")


if __name__ == '__main__':
    main()
