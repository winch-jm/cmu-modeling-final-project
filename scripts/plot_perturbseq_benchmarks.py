#!/usr/bin/env python
"""Collect completed experiments and produce editable, condition-specific plots."""

import argparse
import json
from pathlib import Path

import matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from perturbseq_models import CONDITIONS, MODEL_NAMES
from run_perturbseq_benchmarks import DEFAULT_OUTPUT

COLORS = dict(A='#4477AA', B='#66CCEE', C='#CC6677', D='#AA3377', training_condition_mean='#555555')
LABELS = dict(A='A: shared direct', B='B: shared low rank', C='C: condition direct',
              D='D: condition low rank', training_condition_mean='Condition mean baseline')
CONDITION_ORDER = ('All', *CONDITIONS)


def save_figure(fig, path):
    fig.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')


def comparison_plot(metrics, protocol, title, split='test', metric='rmse'):
    """Each dot is one partition; error bars are descriptive SD across partitions."""
    data = metrics[(metrics.protocol == protocol) & (metrics.split == split)]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), layout='constrained')
    names = list(COLORS)
    for ax, condition in zip(axes, CONDITION_ORDER):
        subset = data[data.condition == condition]
        for index, name in enumerate(names):
            values = subset.loc[subset.model == name].sort_values('repeat')[metric].to_numpy()
            offset = np.linspace(-0.10, 0.10, len(values))
            ax.scatter(index + offset, values, s=25, color=COLORS[name], alpha=.8)
            ax.errorbar(index, np.mean(values), yerr=np.std(values, ddof=1), fmt='_', markersize=18,
                        color='black', capsize=4, linewidth=1.3)
        ax.set(xticks=range(len(names)), xticklabels=['A', 'B', 'C', 'D', 'Baseline'],
               title='All conditions' if condition == 'All' else condition, ylabel=metric.upper())
        ax.grid(axis='y', alpha=.2)
    fig.suptitle(f'{title} — {split}; five splits (mean ± SD)')
    return fig


def learning_plot(metrics, split='test', metric='rmse'):
    data = metrics[(metrics.protocol == 'training_size') & (metrics.split == split)]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), layout='constrained')
    for ax, condition in zip(axes, CONDITION_ORDER):
        for name, color in COLORS.items():
            summary = data[(data.condition == condition) & (data.model == name)].groupby('training_size')[metric].agg(['mean', 'std'])
            x = summary.index.to_numpy()
            ax.plot(x, summary['mean'], 'o-' if name in MODEL_NAMES else '--', color=color, label=LABELS[name], markersize=4)
            ax.fill_between(x, summary['mean'] - summary['std'], summary['mean'] + summary['std'], color=color, alpha=.10)
        ax.set(title='All conditions' if condition == 'All' else condition,
               xlabel='Training perturbation targets', ylabel=metric.upper(), xticks=sorted(data.training_size.unique()))
        ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=5, frameon=False)
    fig.suptitle(f'Nested training-size sensitivity — {split}; mean ± SD over five parent splits')
    return fig


def strata_plot(strata, protocol, group, metric='rmse'):
    data = strata[(strata.protocol == protocol) & (strata.split == 'test') & (strata.stratum_column == group)]
    if group == 'leiden_cluster':
        levels = sorted(data.stratum.unique(), key=lambda x: int(x))
    elif group == 'go_breadth_category':
        levels = [label for label in ('low', 'medium', 'high', 'unannotated') if label in set(data.stratum)]
    else:
        levels = sorted(data.stratum.unique())
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), layout='constrained')
    for ax, condition in zip(axes, CONDITION_ORDER):
        for index, name in enumerate(MODEL_NAMES):
            summary = data[(data.condition == condition) & (data.model == name)].groupby('stratum')[metric].agg(['mean', 'std']).reindex(levels)
            x = np.arange(len(levels)) + (index - 1.5) * .16
            ax.errorbar(x, summary['mean'], yerr=summary['std'].fillna(0), fmt='o', color=COLORS[name],
                        markersize=4, capsize=2, label=name)
        ax.set(title='All conditions' if condition == 'All' else condition, ylabel=metric.upper(),
               xticks=range(len(levels)), xticklabels=levels, xlabel=group)
        ax.grid(axis='y', alpha=.2)
    axes[-1].legend(title='Model', frameon=False)
    fig.suptitle(f'{protocol}: held-out performance by {group} (mean ± SD where repeated)')
    return fig


def collect(output):
    plan = json.loads((output / 'splits/plan.json').read_text())
    frames = {name: [] for name in ('metrics', 'per_target_metrics', 'stratified_metrics', 'test_embedding_novelty')}
    configurations, sizes = [], []
    for partition in plan['partitions']:
        folder = output / 'runs' / partition['run_id']
        if not (folder / 'complete.json').exists():
            raise ValueError(f'Incomplete experiment: {partition["run_id"]}; aggregation requires every run.')
        record = json.loads((folder / 'complete.json').read_text())
        configurations.append(record)
        sizes.append({key: record[key] for key in ('run_id', 'protocol', 'repeat', 'seed', 'training_size', 'validation_size', 'test_size', 'pca_components')}
                     | dict(heldout_clusters=';'.join(partition['heldout_clusters'])))
        for name in frames:
            frames[name].append(pd.read_csv(folder / f'{name}.csv', dtype={'stratum': str, 'leiden_cluster': str}))
    summary = output / 'summary'
    summary.mkdir(exist_ok=True)
    result = {}
    for name, parts in frames.items():
        result[name] = pd.concat(parts, ignore_index=True)
        result[name].to_csv(summary / f'{name}.csv', index=False)
    pd.DataFrame(sizes).to_csv(summary / 'partition_sizes.csv', index=False)
    # Record proportional allocation diagnostics relative to each parent training pool.
    targets = pd.read_csv(output / 'pool/targets.csv', dtype={'leiden_cluster': str})
    by_id = {p['run_id']: p for p in plan['partitions']}
    allocations = []
    for partition in plan['partitions']:
        if partition['protocol'] != 'training_size':
            continue
        parent = by_id[partition['parent_run_id']]
        population = targets[targets.target_contrast.isin(parent['train_ids'])]
        selected = targets[targets.target_contrast.isin(partition['train_ids'])]
        for groups in (['leiden_cluster'], ['leiden_cluster', 'go_breadth_category']):
            counts = population.groupby(groups, observed=True).size()
            actual = selected.groupby(groups, observed=True).size().reindex(counts.index, fill_value=0)
            for key, count in counts.items():
                labels = key if isinstance(key, tuple) else (key,)
                allocations.append(dict(run_id=partition['run_id'], parent_run_id=parent['run_id'],
                                        training_size=len(partition['train_ids']), level='+'.join(groups),
                                        **dict(zip(groups, labels)), parent_stratum_size=int(count),
                                        expected_count=len(partition['train_ids']) * int(count) / len(population),
                                        actual_count=int(actual.loc[key])))
    pd.DataFrame(allocations).to_csv(summary / 'training_stratum_allocation.csv', index=False)
    (summary / 'model_configurations.json').write_text(json.dumps(configurations, indent=2) + '\n')
    metrics = result['metrics']
    report = metrics[metrics.split == 'test'].groupby(['protocol', 'training_size', 'model', 'condition']).rmse.agg(['mean', 'std', 'count']).reset_index()
    report.to_csv(summary / 'test_rmse_summary.csv', index=False)
    # Paired comparisons use the same targets within each run.
    paired = metrics[metrics.split == 'test'].pivot(index=['run_id', 'protocol', 'repeat', 'training_size', 'condition'], columns='model', values='rmse')
    for name in MODEL_NAMES:
        paired[f'{name}_minus_condition_mean'] = paired[name] - paired.training_condition_mean
    paired.reset_index().to_csv(summary / 'paired_test_rmse.csv', index=False)
    # Full-size learning runs must reproduce their random parents.
    for repeat in range(5):
        parent = metrics[(metrics.run_id == f'random_{repeat:02d}') & (metrics.split == 'test')].set_index(['model', 'condition']).rmse.sort_index()
        children = metrics[(metrics.protocol == 'training_size') & (metrics.repeat == repeat)]
        full = children[(children.training_size == children.training_size.max()) & (children.split == 'test')].set_index(['model', 'condition']).rmse.sort_index()
        if not np.allclose(parent, full, atol=1e-12, rtol=1e-10):
            raise ValueError(f'Full training subset differs from parent split {repeat}.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    data = collect(output)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    for protocol, title in [('random_holdout', 'Random target holdout'), ('cluster_holdout', 'Whole-cluster holdout')]:
        fig = comparison_plot(data['metrics'], protocol, title)
        save_figure(fig, figures / f'{protocol}_test_rmse')
        plt.close(fig)
        for group in ('leiden_cluster', 'go_breadth_category', 'go_bp_slim_term_count_bin'):
            fig = strata_plot(data['stratified_metrics'], protocol, group)
            save_figure(fig, figures / f'{protocol}_{group}_test_rmse')
            plt.close(fig)
    fig = learning_plot(data['metrics'])
    save_figure(fig, figures / 'training_size_test_rmse')
    plt.close(fig)
    report = data['metrics'][(data['metrics'].split == 'test') & (data['metrics'].condition == 'All')]
    print(report.groupby(['protocol', 'training_size', 'model']).rmse.agg(['mean', 'std']).to_string(), flush=True)
    print(f'Saved combined results and figures in {output}', flush=True)


if __name__ == '__main__':
    main()
