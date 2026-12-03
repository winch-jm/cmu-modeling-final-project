#!/usr/bin/env python
"""Four research-question figures from the existing 1,000-target benchmark."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter, MaxNLocator
import seaborn as sns

from perturbseq_models import CONDITIONS, EmbeddingPCA, LinearResponseModel, dense, regression_metrics
from plot_presentation_summary import (COLORS, EFFECTS, PROTOCOLS, PROTOCOL_LABELS, audit, close,
                                       derive_tables, paired, require, sha256)

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = ('context_direct', 'context_low_rank')
LOW_RANK = ('low_rank_shared', 'low_rank_context')
CATEGORIES = ('low', 'medium', 'high')
CAPTIONS = {}


def style():
    sns.set_theme(style='ticks', context='talk', font='DejaVu Sans', font_scale=.8,
                  rc={'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.titlesize': 15,
                      'axes.labelsize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
                      'legend.fontsize': 11, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, output, name, caption):
    path = output / name
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(path.with_suffix('.' + extension), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    CAPTIONS[name] = caption


def clean(ax, absolute=False):
    sns.despine(ax=ax)
    ax.grid(axis='y', color='#E8E8E8', linewidth=.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if absolute:
        ax.set_ylim(bottom=0)


def footer(fig, text):
    fig.text(.5, -.012, text, ha='center', va='top', fontsize=10.5, color='#444444')


def mean_sd(values):
    values = np.asarray(values, float)
    require(len(values) == 5 and np.isfinite(values).all(), 'Each plotted estimate requires all five observed split values.')
    return values.mean(), values.std(ddof=1)


def dots_and_mean(ax, x, values, color, marker='D'):
    mean, sd = mean_sd(values)
    ax.scatter(x + np.linspace(-.035, .035, len(values)), values, s=32, color=color,
               alpha=.48, edgecolor='white', linewidth=.4, zorder=3)
    ax.errorbar(x, mean, yerr=sd, fmt=marker, color=color, markeredgecolor='black',
                markeredgewidth=.5, markersize=7, capsize=4, linewidth=1.5, zorder=4)
    return mean, sd


def effect_label(effect):
    return {'context_direct': 'A − C: context, direct', 'context_low_rank': 'B − D: context, low rank',
            'low_rank_shared': 'A − B: low rank, shared', 'low_rank_context': 'C − D: low rank, context'}[effect]


def load_condition_metrics(results, data):
    records = []
    for partition in data['plan']['partitions']:
        rows = pd.read_csv(results / 'runs' / partition['run_id'] / 'metrics.csv')
        rows = rows[rows.split.eq('test') & rows.model.isin(['A', 'B', 'C', 'D', 'training_condition_mean'])]
        records.append(rows)
    metrics = pd.concat(records, ignore_index=True)
    index = ['run_id', 'protocol', 'repeat', 'seed', 'training_size', 'validation_size', 'test_size', 'condition']
    improvements = paired(metrics, index)
    return metrics, improvements


def audit_rank_sweep(results, sweep, data, output):
    complete = json.loads((sweep / 'complete.json').read_text())
    plan = json.loads((sweep / 'predefined_plan.json').read_text())
    require(complete['plan_sha256'] == sha256(sweep / 'predefined_plan.json'), 'Rank plan hash mismatch.')
    require(plan['n_targets'] == data['config']['n_targets'] == 1000, 'Wrong source dataset in rank sweep.')
    require(plan['source_config_sha256'] == sha256(results / 'config.json'), 'Rank sweep configuration differs.')
    require(plan['source_plan_sha256'] == sha256(results / 'splits/plan.json'), 'Rank sweep splits differ.')
    metrics = pd.read_csv(sweep / 'metrics.csv')
    choices = pd.read_csv(sweep / 'selection_provenance.csv')
    require(not metrics.duplicated(['run_id', 'model', 'rank', 'split']).any(), 'Duplicate rank metrics.')
    require(set(plan['ranks']) == set(data['config']['ranks']), 'The predefined rank grid changed.')
    embeddings = ad.read_h5ad(results / 'pool/gene_embeddings.h5ad')
    profiles = ad.read_h5ad(results / 'pool/target_condition_lfc.h5ad')
    originals = {p['run_id']: p for p in data['plan']['partitions']}
    audit_rows = []
    for partition in plan['partitions']:
        run_id = partition['run_id']
        require(partition == originals[run_id], 'Rank experiment does not use the original target assignments.')
        saved = ad.read_h5ad(sweep / run_id / 'fixed_rank_predictions.h5ad')
        require(saved.var_names.equals(profiles.var_names), 'Rank sweep response panel differs.')
        require(not saved.obs.duplicated(['target_contrast', 'culture_condition']).any(), 'Duplicated rank observations.')
        require(set(saved.obs.target_contrast) == set(partition['validation_ids'] + partition['test_ids']), 'Rank targets differ.')
        expected_split = saved.obs.target_contrast.map({t: s for s in ('validation', 'test') for t in partition[f'{s}_ids']})
        require(saved.obs['split'].astype(str).eq(expected_split).all(), 'Rank prediction split labels disagree with the saved partition.')
        pca = EmbeddingPCA.load(results / 'runs' / run_id / 'embedding_pca.npz')
        require(set(pca.train_target_ids) == set(partition['train_ids']), 'Rank PCA training targets differ.')
        x = pca.transform(embeddings.X)[embeddings.obs_names.get_indexer(saved.obs.target_contrast)]
        conditions = saved.obs.culture_condition.astype(str).to_numpy()
        weights = saved.obs.profile_weight.to_numpy(float)
        truth = dense(saved.X)
        source_positions = profiles.obs_names.get_indexer(saved.obs_names)
        require((source_positions >= 0).all(), 'Rank profiles absent from original pool.')
        require(np.array_equal(truth, dense(profiles.X)[source_positions]), 'Rank sweep outcomes changed.')
        for name in ('B', 'D'):
            for rank in plan['ranks']:
                checkpoint = LinearResponseModel.load(sweep / run_id / f'{name}_K{rank:02d}.npz')
                selected = choices[(choices.run_id == run_id) & (choices.model == name) & (choices['rank'] == rank)]
                require(len(selected) == 1, 'Missing rank selection provenance.')
                require(checkpoint.rank == rank and checkpoint.ridge_strength == selected.ridge_strength.item(), 'Rank settings differ.')
                predicted = checkpoint.predict(x, conditions)
                close(dense(saved.layers[f'{name}_K{rank:02d}']), predicted, 'Saved rank predictions differ.', atol=2e-7, rtol=1e-7)
                for split in ('validation', 'test'):
                    mask = saved.obs.split.eq(split).to_numpy()
                    require(mask.sum() == 3 * len(partition[f'{split}_ids']), 'Missing rank condition observations.')
                    observed = regression_metrics(truth[mask], predicted[mask], weights[mask])
                    row = metrics[(metrics.run_id == run_id) & (metrics.model == name) & (metrics['rank'] == rank) & (metrics.split == split)]
                    require(len(row) == 1, 'Missing fixed-rank evaluation result.')
                    close(observed['rmse'], row.rmse.item(), 'Rank RMSE aggregation mismatch.')
                audit_rows.append(dict(run_id=run_id, model=name, rank=rank, n_test_targets=len(partition['test_ids']),
                                       input_dimension=pca.components.shape[0], validation_selected_ridge=checkpoint.ridge_strength,
                                       identical_partitions_and_observations=True, all_checks_passed=True))
    pd.DataFrame(audit_rows).to_csv(output / 'rank_sweep_validation.csv', index=False)
    test = metrics[metrics.split.eq('test')].copy()
    references = test[test.model.isin(['A', 'C'])].set_index(['run_id', 'model'])
    effects = []
    for row in test[test.model.isin(['B', 'D'])].itertuples():
        left = 'A' if row.model == 'B' else 'C'
        reference = references.loc[(row.run_id, left)]
        effects.append(dict(run_id=row.run_id, protocol=row.protocol, repeat=row.repeat, seed=row.seed,
                            training_size=row.training_size, validation_size=row.validation_size, test_size=row.test_size,
                            condition='All', rank=row.rank, effect='low_rank_shared' if row.model == 'B' else 'low_rank_context',
                            left_model=left, right_model=row.model, metric='rmse', improvement=reference.rmse - row.rmse))
    return test, pd.DataFrame(effects), complete


def context_figure(improvements, output):
    frame = improvements[improvements.protocol.isin(PROTOCOLS) & improvements.condition.isin(CONDITIONS) & improvements.effect.isin(CONTEXT)]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), layout='constrained', sharey=True)
    for ax, protocol in zip(axes, PROTOCOLS):
        for j, effect in enumerate(CONTEXT):
            color = COLORS['C' if j == 0 else 'D']
            for x, condition in enumerate(CONDITIONS):
                values = frame[(frame.protocol == protocol) & (frame.effect == effect) & (frame.condition == condition)].sort_values('repeat').improvement
                dots_and_mean(ax, x + (j - .5) * .20, values, color)
        ax.axhline(0, color='#555555', ls='--', lw=1)
        ax.set(xticks=range(3), xticklabels=CONDITIONS, xlabel='Stimulation condition', title=PROTOCOL_LABELS[protocol])
        clean(ax)
    axes[0].set_ylabel('Paired test RMSE improvement')
    handles = [Line2D([0], [0], color=COLORS[m], marker='D', ls='', label=effect_label(e)) for m, e in zip(('C', 'D'), CONTEXT)]
    fig.legend(handles=handles, loc='outside upper center', ncol=2, frameon=False)
    footer(fig, 'Positive: second model improves · Small points: five splits · Diamonds/error bars: mean ±1 split SD')
    save(fig, output, 'context_benefit',
         'Paired test RMSE improvements by stimulation condition for five random and five whole-Leiden-cluster holdouts of the 1,000-target pool. '
         'Each split tests 150 targets on the same 1,500 response genes for all four models. Points represent splits; diamonds and bars show mean ± sample SD across five overlapping splits, not biological replication or confidence intervals. '
         'Models C/D change both the condition-specific intercepts μ_c and mapping coefficients W_c or U_c. Consequently A−C and B−D measure their combined predictive benefit and do not isolate perturbation–context interactions. '
         'The existing training-condition-mean LFC baseline is reported in the data tables. Pooled-condition improvements are included in summary_metrics.csv.')


def breadth_figure(data, output, protocol='random_holdout', name='biological_breadth'):
    performance = data['go_breadth_performance_by_split']
    improvements = data['go_breadth_paired_improvements_by_split']
    counts = data['go_breadth_unique_test_counts'].query('protocol == @protocol').set_index('category')
    labels = [f'{category.title()}\nn = {int(counts.loc[category, "n_unique_test_perturbations"])}' for category in CATEGORIES]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), layout='constrained')
    for j, model in enumerate(('C', 'D')):
        means = []
        for x, category in enumerate(CATEGORIES):
            values = performance[(performance.protocol == protocol) & (performance.model == model) & (performance.category == category)].sort_values('repeat').rmse
            mean, _ = dots_and_mean(axes[0], x + (j - .5) * .20, values, COLORS[model])
            means.append(mean)
        axes[0].plot(np.arange(3) + (j - .5) * .20, means, color=COLORS[model], lw=1)
        effect = CONTEXT[j]
        means = []
        for x, category in enumerate(CATEGORIES):
            values = improvements[(improvements.protocol == protocol) & (improvements.effect == effect) & (improvements.category == category)].sort_values('repeat').improvement
            mean, _ = dots_and_mean(axes[1], x + (j - .5) * .20, values, COLORS[model])
            means.append(mean)
        axes[1].plot(np.arange(3) + (j - .5) * .20, means, color=COLORS[model], lw=1)
    for ax in axes:
        ax.set(xticks=range(3), xticklabels=labels, xlim=(-.45, 2.45), xlabel='Known functional breadth\n(GO Slim annotation count)')
    axes[0].set(title='A · Prediction difficulty', ylabel='Test RMSE')
    axes[1].set(title='B · Context benefit', ylabel='Paired test RMSE improvement')
    axes[1].axhline(0, color='#555555', ls='--', lw=1)
    clean(axes[0], absolute=True)
    clean(axes[1])
    for j, (ax, labels_legend) in enumerate(zip(axes, (['C: condition direct', 'D: condition low rank'], [effect_label(e) for e in CONTEXT]))):
        handles = [Line2D([0], [0], color=COLORS[m], marker='D', lw=1, label=label) for m, label in zip(('C', 'D'), labels_legend)]
        ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0, .07 if j else 0), frameon=False)
    footer(fig, f'{PROTOCOL_LABELS[protocol]} · n: unique test targets across repeats · Points: splits · Mean ±1 split SD')
    count_text = '; '.join(f'{c}: {int(counts.loc[c, "n_unique_test_perturbations"])} unique targets / {int(counts.loc[c, "n_target_appearances"])} appearances' for c in CATEGORIES)
    save(fig, output, name,
         f'{PROTOCOL_LABELS[protocol]}, all stimulation conditions pooled. Panel A shows Models C/D; Panel B shows paired A−C and B−D within each category and split. '
         'Known functional breadth uses the existing generic GO Slim BP annotation-count categories: low 1–2, medium 3, high ≥4. '
         f'Test coverage across five splits is {count_text}. Repeated appearances are not additional unique targets. '
         'Diamonds/bars show mean ± sample SD across five overlapping splits; small points show individual split/category estimates. '
         'Category RMSE pools weighted squared errors before its square root. Annotation breadth is not a measure of biological response complexity; no significance follows from SD-bar overlap. '
         'Context benefits include both condition-specific intercepts and mapping coefficients.')


def scarcity_figure(metrics, improvements, output):
    frame = metrics[metrics.protocol.eq('training_size') & metrics.condition.eq('All') & metrics.model.isin(['A', 'B', 'C', 'D'])]
    differences = improvements[improvements.protocol.eq('training_size') & improvements.condition.eq('All') & improvements.effect.isin(LOW_RANK)]
    sizes = sorted(frame.training_size.unique())
    require(sizes == [25, 50, 100, 150, 700], 'Unexpected training sizes; do not substitute the smaller dataset.')
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), layout='constrained')
    for model, marker, line in zip(('A', 'B', 'C', 'D'), ('o', 's', '^', 'D'), ('-', '--', '-', '--')):
        summary = frame[frame.model.eq(model)].groupby('training_size').rmse.agg(['mean', 'std'])
        require(frame[frame.model.eq(model)].groupby('training_size').size().eq(5).all(), 'Missing parent split.')
        axes[0].plot(summary.index, summary['mean'], color=COLORS[model], marker=marker, ls=line,
                     ms=6, lw=1.8, mfc='white' if model in ('B', 'D') else COLORS[model], label=f'Model {model}')
        axes[0].fill_between(summary.index, summary['mean'] - summary['std'], summary['mean'] + summary['std'], color=COLORS[model], alpha=.09)
    for effect, model in zip(LOW_RANK, ('B', 'D')):
        rows = differences[differences.effect.eq(effect)]
        for _, parent in rows.groupby('repeat'):
            parent = parent.sort_values('training_size')
            axes[1].plot(parent.training_size, parent.improvement, color=COLORS[model], lw=.7, alpha=.25)
        summary = rows.groupby('training_size').improvement.agg(['mean', 'std'])
        axes[1].errorbar(summary.index, summary['mean'], yerr=summary['std'], color=COLORS[model], fmt='o-', capsize=3, lw=1.8, ms=5, label=effect_label(effect))
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xticks(sizes)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_xlabel('Unique training perturbation targets\n(log scale)')
    axes[0].set(title='A · Held-out prediction error', ylabel='Test RMSE')
    axes[1].set(title='B · Low-rank benefit', ylabel='Paired test RMSE improvement')
    axes[1].axhline(0, ls='--', color='#555555', lw=1)
    clean(axes[0], absolute=True)
    clean(axes[1])
    axes[0].legend(loc='lower left', frameon=False, ncol=2)
    axes[1].legend(loc='best', frameon=False)
    footer(fig, 'Verified nested subsets · Validation/test targets fixed within parent · Uncertainty: SD across five parent splits')
    save(fig, output, 'data_scarcity',
         'All-condition test RMSE and paired low-rank benefits at the saved 25/50/100/150/700 training-target counts. '
         'Saved IDs and balanced-order prefixes verify that subsets are nested, with the same 150 validation and 150 test targets within each parent. '
         'Each of five parent random splits has one seeded proportional ordering (Leiden cluster → GO Slim count category → shuffled target). '
         'The SD therefore reflects variation across parent splits and their training orders/test compositions; there are no additional independent subsampling repetitions within a parent. '
         'Panel A uses mean ± SD ribbons; Panel B uses mean ± SD bars with faint parent trajectories. The training-count axis is logarithmic. '
         'PCA is training-only with 24 components at n=25 and 32 otherwise. Positive paired differences favor the low-rank model; no small-data advantage is assumed.')


def complexity_figures(rank_metrics, rank_effects, sweep_info, output):
    low_rank = rank_metrics[rank_metrics.model.isin(['B', 'D'])]
    ranks = sorted(low_rank['rank'].astype(int).unique())
    require(ranks == [4, 8, 16, 32], 'Missing predefined rank observations.')
    fig, ax = plt.subplots(figsize=(12.8, 7.2), layout='constrained')
    for j, model in enumerate(('B', 'D')):
        rows = low_rank[low_rank.model.eq(model)]
        summary = rows.groupby('rank').rmse.agg(['mean', 'std'])
        for rank in ranks:
            values = rows[rows['rank'].eq(rank)].sort_values('repeat').rmse.to_numpy()
            mean_sd(values)
            ax.scatter(rank + np.linspace(-.25, .25, 5), values, s=30, color=COLORS[model], alpha=.40, lw=0)
        ax.plot(summary.index, summary['mean'], 'o-' if model == 'B' else 'D-', color=COLORS[model], lw=1.8, ms=7, label=f'Model {model}: fixed rank')
        ax.fill_between(summary.index, summary['mean'] - summary['std'], summary['mean'] + summary['std'], color=COLORS[model], alpha=.10)
    for model in ('A', 'C'):
        mean = rank_metrics.loc[rank_metrics.model.eq(model), 'rmse'].mean()
        ax.axhline(mean, color=COLORS[model], ls='--', lw=1.5, label=f'Model {model}: direct reference')
    ax.set(xticks=ranks, xticklabels=['4', '8', '16', '32 (= d)'], xlabel='Number of shared response programs, K', ylabel='Test RMSE', title='Program complexity: matched splits across K')
    clean(ax, absolute=True)
    ax.legend(loc='lower left', ncol=2, frameon=False)
    footer(fig, 'Fixed K grid · Ridge selected by validation only at each K · Means/ribbons: ±1 split SD · d = 32')
    save(fig, output, 'program_complexity',
         'Predefined K = 4/8/16/32 sweep on the five original 700/150/150 random splits. For each K, model, and split, ridge strength was selected using the existing saved validation MSE search only. '
         'The original output contained test predictions only for the selected K, so the missing fixed-rank checkpoints were fitted on training profiles using the already saved training-only PCA; '
         f'{sweep_info["reused_low_rank_checkpoints"]} B/D checkpoints were reused and {sweep_info["fitted_missing_low_rank_checkpoints"]} missing fixed-rank checkpoints were fitted. '
         'All regenerated validation scores reproduce the original search. Original Models A–D are unchanged. Test outcomes did not select K or ridge strength. '
         'Points show splits; lines/ribbons show mean ± sample split SD. Dashed A/C references are the means of the original validation-selected direct models on those same tests. '
         'For each condition, effective linear mapping rank is at most min(K,d), with d=32 here. B at K=d can recover A with the same ridge strength; D also constrains conditions to one shared response basis, so K=d need not recover unrestricted C.')
    fig, ax = plt.subplots(figsize=(12.8, 7.2), layout='constrained')
    for effect, model in zip(LOW_RANK, ('B', 'D')):
        rows = rank_effects[rank_effects.effect.eq(effect)]
        summary = rows.groupby('rank').improvement.agg(['mean', 'std'])
        for rank in ranks:
            values = rows[rows['rank'].eq(rank)].sort_values('repeat').improvement
            ax.scatter(rank + np.linspace(-.25, .25, 5), values, s=30, color=COLORS[model], alpha=.45, lw=0)
        ax.errorbar(summary.index, summary['mean'], yerr=summary['std'], fmt='o-', color=COLORS[model], label=effect_label(effect), lw=1.8, capsize=4)
    ax.axhline(0, color='#555555', ls='--', lw=1)
    ax.set(xticks=ranks, xticklabels=['4', '8', '16', '32 (= d)'], xlabel='Number of shared response programs, K', ylabel='Paired test RMSE improvement', title='Low-rank benefit across the predefined K grid')
    clean(ax)
    ax.legend(frameon=False, loc='best')
    footer(fig, 'Positive: low rank improves · Paired within split and K · Mean ±1 SD over five overlapping splits')
    save(fig, output, 'supplementary/low_rank_benefit_by_rank',
         'Paired A−B and C−D at each predefined rank, using the same test observations and original direct reference within each split. '
         'Other settings and validation-only selection follow Figure 4. Points show split-level values; bars are mean ± sample split SD. '
         'This is a difference plot centered on zero, allowing small signed effects to be read without truncating an absolute RMSE axis. No test-based rank selection or significance claim is made.')


def write_outputs(data, metrics, improvements, rank_metrics, rank_effects, sweep_info, results, sweep, output):
    frames = [metrics.assign(record_type='saved_model_test_performance'),
              improvements.assign(record_type='paired_test_rmse_improvement'),
              data['go_breadth_performance_by_split'].assign(record_type='go_breadth_test_performance', condition='All'),
              data['go_breadth_paired_improvements_by_split'].assign(record_type='go_breadth_paired_improvement', condition='All'),
              rank_metrics.assign(record_type='predefined_rank_test_performance'),
              rank_effects.assign(record_type='predefined_rank_paired_improvement')]
    pd.concat(frames, ignore_index=True, sort=False).to_csv(output / 'summary_metrics.csv', index=False)
    caption_lines = ['# Figure captions', '',
                     'All metrics use the 1,000-target benchmark and its fixed 1,500-gene panel. '
                     'RMSE is calculated globally as sqrt(weighted mean of gene-wise squared residuals across target-condition profiles), '
                     'with equal target and condition weights. It is not the mean of per-target RMSEs. '
                     'Uncertainty is sample SD (ddof=1) over five overlapping splits or parent splits, never SEM or a confidence interval.', '']
    for name, caption in CAPTIONS.items():
        caption_lines += [f'## {name}', '', caption, '', f'- PNG: `{(output / name).with_suffix(".png").resolve()}`',
                          f'- PDF: `{(output / name).with_suffix(".pdf").resolve()}`', '']
    (output / 'figure_captions.md').write_text('\n'.join(caption_lines) + '\n')
    summary = ['# Results summary: 1,000 perturbation targets', '']
    context = improvements[improvements.protocol.isin(PROTOCOLS) & improvements.condition.isin(CONDITIONS) & improvements.effect.isin(CONTEXT)]
    means = context.groupby(['protocol', 'condition', 'effect']).improvement.mean()
    summary += ['## 1. Stimulation context', '',
                f'Mean paired condition-specific RMSE improvements range from {means.min():+.5f} to {means.max():+.5f} over the displayed condition/protocol/architecture comparisons. '
                'These changes combine condition-specific intercepts and mapping coefficients and cannot establish perturbation–context interactions alone. '
                'The previous baseline is the weighted mean training perturbation LFC per condition, not NTC expression; Models C/D closely match it in the pooled saved evaluations.', '']
    counts = data['go_breadth_unique_test_counts'].query('protocol == "random_holdout"').set_index('category')
    observed = data['go_breadth_performance_summary']
    observed = observed[observed.protocol.eq('random_holdout') & observed.model.isin(['C', 'D'])]
    gaps = data['go_breadth_paired_improvements_summary']
    gaps = gaps[gaps.protocol.eq('random_holdout') & gaps.effect.isin(CONTEXT)]
    summary += ['## 2. Known functional breadth', '',
                f'Mean C/D category RMSE spans {observed["mean"].min():.5f}–{observed["mean"].max():.5f}; paired context improvements span {gaps["mean"].min():+.5f}–{gaps["mean"].max():+.5f}. '
                'The low/medium/high categories contain ' + ', '.join(f'{int(counts.loc[c,"n_unique_test_perturbations"])} unique targets ({int(counts.loc[c,"n_target_appearances"])} appearances)' for c in CATEGORIES) + ', respectively, over five random splits. '
                'This is an observational breakdown by known annotation breadth, not evidence about response complexity or statistical significance.', '']
    curves = metrics[metrics.protocol.eq('training_size') & metrics.condition.eq('All') & metrics.model.isin(['A','B','C','D'])]
    curve_means = curves.groupby(['model', 'training_size']).rmse.mean()
    low = improvements[improvements.protocol.eq('training_size') & improvements.condition.eq('All') & improvements.effect.isin(LOW_RANK)]
    low_mean = low.groupby(['effect', 'training_size']).improvement.mean()
    summary += ['## 3. Data scarcity', '',
                f'Model C mean test RMSE is {curve_means.loc[("C",25)]:.5f} at n=25 and {curve_means.loc[("C",700)]:.5f} at n=700; all saved training sizes are 25/50/100/150/700. '
                f'Paired low-rank mean improvements across these sizes span {low_mean.min():+.6f}–{low_mean.max():+.6f}, with SD across five parent splits. '
                'Subsets are verified nested, validation/test IDs remain fixed within each parent, and each parent contributes one balanced ordering rather than additional subsampling repetitions.', '']
    rm = rank_metrics[rank_metrics.model.isin(['B','D'])].groupby(['model','rank']).rmse.mean()
    summary += ['## 4. Program complexity', '',
                f'Across predefined K=4/8/16/32, Model B mean test RMSE spans {rm.loc["B"].min():.6f}–{rm.loc["B"].max():.6f}, and Model D spans {rm.loc["D"].min():.6f}–{rm.loc["D"].max():.6f}. '
                f'Only validation-selected K had existing test predictions, so {sweep_info["fitted_missing_low_rank_checkpoints"]} missing fixed-rank checkpoints were fitted while {sweep_info["reused_low_rank_checkpoints"]} were reused; ridge selection used saved validation scores only. '
                'The embedding dimension is d=32 in this sweep, limiting each condition’s linear map rank; no best K is chosen from test results.', '',
                '## Validation and limitations', '',
                'All original 35 runs and all 40 fixed-rank model/split evaluations passed checks for matching targets, conditions, genes, assignments, weights and saved predictions/metrics. '
                'The fixed panel was chosen before resplitting, so results are conditional on it; cluster holdouts exclude oversized clusters and evaluate a different target composition from random holdout. '
                'Repeated target appearances and overlapping splits are not independent biological observations.', '']
    for pair in ('A/B', 'C/D'):
        identity = data['identity'][data['identity'].comparison.eq(pair)]
        summary.append(f'- {pair} prediction comparison: {int(identity.numerically_equal_predictions.sum())}/{len(identity)} original runs are numerically equivalent (atol=1e-12, rtol=1e-10); '
                       f'RMS prediction differences range from {identity.prediction_rms_difference.min():.3g} to {identity.prediction_rms_difference.max():.3g}. '
                       'Full details and selected settings are in data/prediction_identity_audit.csv.')
    summary += ['', 'Regenerate with `python scripts/plot_presentation_final.py` after generating the rank sweep with `python scripts/evaluate_perturbseq_rank_sweep.py`. '
                'Original benchmark outputs and the previously shared evaluation bundle remain unchanged.']
    (output / 'results_summary.md').write_text('\n'.join(summary) + '\n')
    validation = dict(n_targets=1000, n_response_genes=1500, original_runs_validated=35,
                      fixed_rank_model_split_evaluations_validated=40, all_checks_passed=True,
                      identical_model_assignments=True, whole_targets_held_out=True,
                      missing_or_duplicated_target_condition_observations=0, nested_subsets_verified=True,
                      fixed_validation_test_per_parent=True, test_based_rank_or_ridge_selection=False,
                      baseline='training_condition_mean: weighted mean training perturbation LFC per condition',
                      uncertainty='sample SD across five overlapping splits/parents; not SEM or CI',
                      original_config_sha256=sha256(results/'config.json'),
                      source_plan_sha256=sha256(results/'splits/plan.json'),
                      rank_plan_sha256=sha256(sweep/'predefined_plan.json'))
    (output/'validation_report.json').write_text(json.dumps(validation,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT/'results/perturbseq_protocols_pca32_1000')
    parser.add_argument('--rank-sweep', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'figures/presentation_final')
    args = parser.parse_args()
    results, output = args.results.resolve(), args.output.resolve()
    sweep = (args.rank_sweep or results/'program_complexity').resolve()
    output.mkdir(parents=True, exist_ok=True)
    table_dir=output/'data'
    table_dir.mkdir(exist_ok=True)
    require(json.loads((results/'config.json').read_text())['n_targets']==1000, 'Use the 1,000-target results, not the earlier 255-target run.')
    data=derive_tables(audit(results,table_dir),table_dir)
    metrics, improvements=load_condition_metrics(results,data)
    rank_metrics, rank_effects, sweep_info=audit_rank_sweep(results,sweep,data,table_dir)
    style()
    context_figure(improvements,output)
    breadth_figure(data,output)
    breadth_figure(data,output,'cluster_holdout','supplementary/biological_breadth_cluster')
    scarcity_figure(metrics,improvements,output)
    complexity_figures(rank_metrics,rank_effects,sweep_info,output)
    write_outputs(data,metrics,improvements,rank_metrics,rank_effects,sweep_info,results,sweep,output)
    print(f'Generated four primary figures, two supplementary figures, captions and audited tables under {output}',flush=True)


if __name__=='__main__':
    main()
