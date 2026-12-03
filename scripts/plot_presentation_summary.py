#!/usr/bin/env python
"""Audit saved Perturb-seq evaluations and render publication summary figures.

No model fitting or parameter selection is performed. Saved model inference is
used only to check the precision of the saved prediction layers and metrics.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/perturbseq-presentation-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import anndata as ad
import numpy as np
import pandas as pd
import seaborn as sns

from perturbseq_models import CONDITIONS, EmbeddingPCA, LinearResponseModel, dense

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('A', 'B', 'C', 'D')
COLORS = dict(A='#4477AA', B='#66CCEE', C='#CC6677', D='#AA3377')
PROTOCOLS = ('random_holdout', 'cluster_holdout')
PROTOCOL_LABELS = dict(random_holdout='Random target holdout', cluster_holdout='Whole-cluster holdout')
CATEGORIES = ('low', 'medium', 'high')
EFFECTS = {
    'context_direct': ('A', 'C', 'Context, direct\nA − C', 'C'),
    'context_low_rank': ('B', 'D', 'Context, low rank\nB − D', 'D'),
    'low_rank_shared': ('A', 'B', 'Low rank, shared\nA − B', 'B'),
    'low_rank_context': ('C', 'D', 'Low rank, context\nC − D', 'D'),
}
CAPTIONS = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def close(actual, expected, message, atol=2e-12, rtol=2e-10):
    require(np.allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=False), message)


def audit(results, output):
    """Validate every run against observations, weights, source IDs and saved fits."""
    plan = json.loads((results / 'splits/plan.json').read_text())
    config = json.loads((results / 'config.json').read_text())
    embeddings = ad.read_h5ad(results / 'pool/gene_embeddings.h5ad')
    profiles = ad.read_h5ad(results / 'pool/target_condition_lfc.h5ad')
    keys = ['target_contrast', 'culture_condition']
    require(not profiles.obs.duplicated(keys).any(), 'Duplicate observations in source profiles.')
    require(profiles.var_names.is_unique, 'Duplicate response genes.')
    require(embeddings.obs_names.is_unique, 'Duplicate embedding target IDs.')
    pool_ids = set(embeddings.obs_names)
    require(set(profiles.obs.target_contrast) == pool_ids, 'Embedding/response target pools disagree.')
    gene_hash = hashlib.sha256('\n'.join(profiles.var_names).encode()).hexdigest()
    require(gene_hash == config['response_gene_panel_sha256'], 'Response-gene panel hash differs.')
    raw_embeddings = dense(embeddings.X)
    norms = np.linalg.norm(raw_embeddings, axis=1)
    require((norms > 0).all(), 'Zero embedding vector: cosine distance undefined.')
    normalized = raw_embeddings / norms[:, None]
    metrics_all, target_all, breadth_all, novelty_all = [], [], [], []
    run_audit, identity, coverage, profile_mse = [], [], [], []
    by_id = {p['run_id']: p for p in plan['partitions']}
    for partition in plan['partitions']:
        run = partition['run_id']
        directory = results / 'runs' / run
        manifest = json.loads((directory / 'complete.json').read_text())
        require(manifest['partition'] == partition, f'{run}: plan/manifest disagree.')
        require(manifest['panel_sha256'] == gene_hash, f'{run}: inconsistent response panel.')
        require(manifest['pool_config_sha256'] == sha256(results / 'config.json'), f'{run}: configuration changed.')
        assignment = pd.read_csv(directory / 'assignments.csv', dtype={'leiden_cluster': str})
        require(not assignment.target_contrast.duplicated().any(), f'{run}: duplicate split assignments.')
        require(set(assignment.target_contrast) == pool_ids, f'{run}: incomplete target assignments.')
        assignment = assignment.set_index('target_contrast')
        for split in ('train', 'validation', 'test', 'unused'):
            require(set(assignment.index[assignment.split.eq(split)]) == set(partition[f'{split}_ids']),
                    f'{run}: {split} IDs disagree.')
        require(not set(partition['train_ids']) & set(partition['test_ids']), f'{run}: train/test overlap.')
        pca = EmbeddingPCA.load(directory / 'embedding_pca.npz')
        require(set(pca.train_target_ids) == set(partition['train_ids']), f'{run}: PCA training IDs disagree.')
        if partition['protocol'] == 'cluster_holdout':
            test_clusters = set(assignment.loc[partition['test_ids'], 'leiden_cluster'])
            other_clusters = set(assignment.loc[partition['train_ids'] + partition['validation_ids'], 'leiden_cluster'])
            require(not test_clusters & other_clusters, f'{run}: held-out cluster crosses partitions.')
            require(test_clusters == set(partition['heldout_clusters']), f'{run}: held-out labels disagree.')
        saved = ad.read_h5ad(directory / 'evaluation_predictions.h5ad')
        require(saved.var_names.equals(profiles.var_names), f'{run}: gene panels or order disagree.')
        require(saved.obs_names.is_unique and not saved.obs.duplicated(keys).any(), f'{run}: duplicate target-condition observations.')
        expected_ids = set(partition['validation_ids']) | set(partition['test_ids'])
        require(set(saved.obs.target_contrast) == expected_ids, f'{run}: missing/extra evaluation targets.')
        for target, rows in saved.obs.groupby('target_contrast', observed=True):
            require(set(rows.culture_condition.astype(str)) == set(CONDITIONS) and len(rows) == 3,
                    f'{run}/{target}: missing/duplicated conditions.')
        require(set(MODELS) <= set(saved.layers), f'{run}: missing model predictions.')
        require(saved.obs['split'].astype(str).eq(saved.obs.target_contrast.map(assignment.split)).all(),
                f'{run}: prediction split assignments disagree.')
        source_rows = profiles.obs_names.get_indexer(saved.obs_names)
        require((source_rows >= 0).all(), f'{run}: unknown source profile.')
        truth = dense(saved.X)
        require(np.array_equal(truth, dense(profiles.X)[source_rows]), f'{run}: response values differ from source.')
        weights = saved.obs.profile_weight.to_numpy(float)
        require(np.isfinite(truth).all() and (weights > 0).all(), f'{run}: nonfinite response or invalid weights.')
        close(weights, profiles.obs.iloc[source_rows].profile_weight.to_numpy(float), f'{run}: profile weights changed.')
        for col in ('leiden_cluster', 'go_breadth_category', 'go_bp_slim_term_count'):
            require(saved.obs[col].astype(str).eq(saved.obs.target_contrast.map(assignment[col]).astype(str)).all(),
                    f'{run}: annotation mismatch for {col}.')
        conditions = saved.obs.culture_condition.astype(str).to_numpy()
        x = pca.transform(raw_embeddings)[embeddings.obs_names.get_indexer(saved.obs.target_contrast)]
        metric = pd.read_csv(directory / 'metrics.csv')
        targets = pd.read_csv(directory / 'per_target_metrics.csv', dtype={'leiden_cluster': str})
        breadth = pd.read_csv(directory / 'stratified_metrics.csv', dtype={'stratum': str})
        require(not metric.duplicated(['model', 'split', 'condition']).any(), f'{run}: duplicate metric rows.')
        require(not targets.duplicated(['model', 'split', 'condition', 'target_contrast']).any(), f'{run}: duplicate per-target errors.')
        predictions, max_storage_error = {}, 0.0
        test_mask = saved.obs.split.eq('test').to_numpy()
        for name in MODELS:
            model = LinearResponseModel.load(directory / 'models' / f'{name}.npz')
            require(model.name == name, f'{run}: checkpoint model name mismatch.')
            selected = manifest['selected_models'][name]
            require(model.rank == selected['rank'] and model.ridge_strength == selected['ridge_strength'],
                    f'{run}/{name}: selected checkpoint differs from manifest.')
            prediction = model.predict(x, conditions)  # inference only, never fitting
            stored = dense(saved.layers[name])
            require(stored.shape == truth.shape and np.isfinite(stored).all(), f'{run}/{name}: incomplete predictions.')
            close(stored, prediction, f'{run}/{name}: saved prediction layer differs from checkpoint.', atol=2e-7, rtol=1e-7)
            max_storage_error = max(max_storage_error, float(np.abs(stored - prediction).max()))
            predictions[name] = prediction
            row_mse = np.mean((truth - prediction) ** 2, axis=1)
            for split in ('validation', 'test'):
                mask = saved.obs.split.eq(split).to_numpy()
                expected_observations = set(saved.obs_names[mask])
                original = targets[(targets.model == name) & (targets.split == split)]
                observed_rows = original[original.condition.isin(CONDITIONS)]
                observed_keys = set(observed_rows.target_contrast + '_' + observed_rows.condition)
                require(observed_keys == expected_observations and len(observed_rows) == len(expected_observations),
                        f'{run}/{name}: model test observations differ or are duplicated.')
                for condition in ('All', *CONDITIONS):
                    use = mask if condition == 'All' else mask & (conditions == condition)
                    mse = np.average(row_mse[use], weights=weights[use])
                    record = metric[(metric.model == name) & (metric.split == split) & (metric.condition == condition)]
                    require(len(record) == 1, f'{run}/{name}: missing metric {split}/{condition}.')
                    close(mse, record.mse.iloc[0], f'{run}/{name}: MSE aggregation mismatch.')
                    close(np.sqrt(mse), record.rmse.iloc[0], f'{run}/{name}: RMSE aggregation mismatch.')
                lookup = pd.Series(row_mse[mask], index=saved.obs_names[mask])
                close(observed_rows.mse, lookup.loc[observed_rows.target_contrast + '_' + observed_rows.condition],
                      f'{run}/{name}: per-observation MSE mismatch.')
                for target, rows in saved.obs.loc[mask].groupby('target_contrast', observed=True):
                    use = mask & saved.obs.target_contrast.eq(target).to_numpy()
                    entry = original[(original.target_contrast == target) & (original.condition == 'All')]
                    require(len(entry) == 1, f'{run}/{name}/{target}: missing pooled target MSE.')
                    close(entry.mse.iloc[0], np.average(row_mse[use], weights=weights[use]),
                          f'{run}/{name}/{target}: target pooling differs.')
                categories = saved.obs.loc[mask, 'go_breadth_category'].astype(str).unique()
                for category in categories:
                    use = mask & saved.obs.go_breadth_category.astype(str).eq(category).to_numpy()
                    entry = breadth[(breadth.model == name) & (breadth.split == split) & (breadth.condition == 'All') &
                                    (breadth.stratum_column == 'go_breadth_category') & (breadth.stratum == category)]
                    require(len(entry) == 1, f'{run}/{name}: missing GO breadth metric.')
                    close(entry.mse.iloc[0], np.average(row_mse[use], weights=weights[use]), f'{run}/{name}: GO aggregation differs.')
            for i in np.flatnonzero(test_mask):
                profile_mse.append(dict(run_id=run, protocol=partition['protocol'], repeat=partition['repeat'],
                                        training_size=len(partition['train_ids']), model=name,
                                        target_contrast=str(saved.obs.iloc[i].target_contrast),
                                        condition=conditions[i], mse=float(row_mse[i]), weight=float(weights[i])))
        # Reproduce baseline predictions from training profiles to confirm their definition.
        train_mask = profiles.obs.target_contrast.isin(partition['train_ids']).to_numpy()
        train_y = dense(profiles.X)[train_mask]
        train_obs = profiles.obs.loc[train_mask]
        means = {c: np.average(train_y[train_obs.culture_condition.eq(c)], axis=0,
                               weights=train_obs.loc[train_obs.culture_condition.eq(c), 'profile_weight']) for c in CONDITIONS}
        baseline = np.stack([means[c] for c in conditions[test_mask]])
        baseline_mse = np.average(np.mean((truth[test_mask] - baseline) ** 2, axis=1), weights=weights[test_mask])
        baseline_record = metric[(metric.model == 'training_condition_mean') & (metric.split == 'test') & (metric.condition == 'All')]
        close(baseline_record.mse.iloc[0], baseline_mse, f'{run}: condition-mean baseline differs.')
        for left, right in [('A', 'B'), ('C', 'D')]:
            difference = predictions[left][test_mask] - predictions[right][test_mask]
            rmse_left = metric[(metric.model == left) & (metric.split == 'test') & (metric.condition == 'All')].rmse.iloc[0]
            rmse_right = metric[(metric.model == right) & (metric.split == 'test') & (metric.condition == 'All')].rmse.iloc[0]
            identity.append(dict(run_id=run, protocol=partition['protocol'], comparison=f'{left}/{right}',
                                 training_size=len(partition['train_ids']),
                                 exact_equal_predictions=bool(np.array_equal(predictions[left][test_mask], predictions[right][test_mask])),
                                 numerically_equal_predictions=bool(np.allclose(predictions[left][test_mask], predictions[right][test_mask], atol=1e-12, rtol=1e-10)),
                                 pca_components=pca.components.shape[0],
                                 prediction_rms_difference=float(np.sqrt(np.mean(difference ** 2))),
                                 prediction_max_abs_difference=float(np.max(np.abs(difference))),
                                 rmse_difference=float(rmse_left - rmse_right),
                                 left_ridge=manifest['selected_models'][left]['ridge_strength'],
                                 right_ridge=manifest['selected_models'][right]['ridge_strength'],
                                 right_rank=manifest['selected_models'][right]['rank']))
        # Nearest-neighbor identities and cosine scores are independently recomputed.
        test_ids = partition['test_ids']
        train_ids = partition['train_ids']
        similarities = normalized[embeddings.obs_names.get_indexer(test_ids)] @ normalized[embeddings.obs_names.get_indexer(train_ids)].T
        positions = similarities.argmax(axis=1)
        nearest_scores = similarities[np.arange(len(test_ids)), positions]
        novelty = pd.read_csv(directory / 'test_embedding_novelty.csv', dtype={'leiden_cluster': str}).set_index('target_contrast').loc[test_ids].reset_index()
        require(not novelty.target_contrast.duplicated().any(), f'{run}: duplicate novelty rows.')
        close(novelty.nearest_training_cosine_similarity, nearest_scores, f'{run}: cosine similarity mismatch.')
        require(np.array_equal(novelty.nearest_training_target.to_numpy(), np.asarray(train_ids)[positions]),
                f'{run}: nearest training target mismatch.')
        novelty['nearest_training_cosine_distance'] = 1 - nearest_scores
        novelty_all.append(novelty)
        for category, rows in saved.obs.loc[test_mask].groupby('go_breadth_category', observed=True):
            coverage.append(dict(run_id=run, protocol=partition['protocol'], repeat=partition['repeat'],
                                 training_size=len(train_ids), category=str(category),
                                 n_test_targets=rows.target_contrast.nunique(), n_test_target_conditions=len(rows)))
        metrics_all.append(metric[(metric.split == 'test') & (metric.condition == 'All')].copy())
        target_all.append(targets[(targets.split == 'test') & (targets.condition == 'All')].copy())
        breadth_all.append(breadth[(breadth.split == 'test') & (breadth.condition == 'All') &
                                  (breadth.stratum_column == 'go_breadth_category')].copy())
        run_audit.append(dict(run_id=run, protocol=partition['protocol'], training_size=len(train_ids),
                              validation_size=len(partition['validation_ids']),
                              test_size=len(test_ids), test_target_condition_count=int(test_mask.sum()),
                              response_genes=saved.n_vars, max_float32_prediction_rounding=max_storage_error,
                              all_checks_passed=True))
        print(f'Audited {run}', flush=True)
    # Verify genuine nesting and fixed evaluation sets before describing learning curves.
    for parent_id, order in plan['metadata']['nested_orders'].items():
        parent = by_id[parent_id]
        children = sorted((p for p in by_id.values() if p['parent_run_id'] == parent_id), key=lambda p: len(p['train_ids']))
        previous = set()
        for child in children:
            require(previous <= set(child['train_ids']), f'{parent_id}: training subsets are not nested.')
            require(set(child['train_ids']) == set(order['ordered_training_ids'][:len(child['train_ids'])]),
                    f'{parent_id}: subset differs from saved balanced ordering.')
            require(child['validation_ids'] == parent['validation_ids'] and child['test_ids'] == parent['test_ids'],
                    f'{parent_id}: validation/test set changed across sizes.')
            previous = set(child['train_ids'])
        require(previous == set(parent['train_ids']), f'{parent_id}: full subset differs from parent training set.')
    data = {key: pd.concat(frames, ignore_index=True) for key, frames in
            [('performance', metrics_all), ('targets', target_all), ('breadth', breadth_all), ('novelty', novelty_all)]}
    data['identity'] = pd.DataFrame(identity)
    data['coverage'] = pd.DataFrame(coverage)
    data['audit'] = pd.DataFrame(run_audit)
    data['profile_mse'] = pd.DataFrame(profile_mse)
    data['plan'], data['config'] = plan, config
    data['audit'].to_csv(output / 'validation_by_run.csv', index=False)
    data['identity'].to_csv(output / 'prediction_identity_audit.csv', index=False)
    report = dict(all_checks_passed=True, n_runs=len(run_audit), models=list(MODELS), conditions=list(CONDITIONS),
                  no_retraining=True, saved_model_inference_used_for_validation_only=True,
                  nested_training_subsets_verified=True, lower_rmse_is_better=True,
                  model_split_assignments_and_test_observations_identical=True,
                  duplicate_or_missing_target_condition_observations=0,
                  response_gene_count=profiles.n_vars, gene_panel_sha256=gene_hash,
                  metric='sqrt(weighted mean across target-condition profiles of mean squared error across all response genes)',
                  uncertainty='sample SD (ddof=1) across five overlapping splits; not SEM or CI and not biological replication',
                  sources={'config': sha256(results / 'config.json'), 'plan': sha256(results / 'splits/plan.json')})
    (output / 'validation_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return data


def paired(frame, index, value='rmse', effects=EFFECTS):
    """Pivot with duplicate checks: missing comparisons are errors, never imputed."""
    frame = frame[frame.model.isin(MODELS)]
    require(not frame.duplicated(index + ['model']).any(), 'Duplicate model/comparison records.')
    pivot = frame.pivot(index=index, columns='model', values=value)
    require(set(MODELS) <= set(pivot.columns) and not pivot[list(MODELS)].isna().any().any(), 'Missing paired model observations.')
    records = []
    for effect, (left, right, _, _) in effects.items():
        part = pivot.reset_index()[index].copy()
        part['effect'], part['left_model'], part['right_model'] = effect, left, right
        part['improvement'] = (pivot[left] - pivot[right]).to_numpy()
        part['metric'] = value
        records.append(part)
    return pd.concat(records, ignore_index=True)


def summarise(frame, groups, value):
    return frame.groupby(groups, observed=True)[value].agg(mean='mean', sd='std', n_splits='count').reset_index()


def derive_tables(data, output):
    performance = data['performance']
    primary = performance[performance.protocol.isin(PROTOCOLS)]
    effects = paired(primary, ['run_id', 'protocol', 'repeat', 'training_size', 'test_size'])
    breadth = data['breadth'][data['breadth'].protocol.isin(PROTOCOLS)].rename(columns={'stratum': 'category'})
    breadth_effects = paired(breadth, ['run_id', 'protocol', 'repeat', 'category', 'n_targets'])
    category_counts = data['targets'][data['targets'].protocol.isin(PROTOCOLS) & data['targets'].model.eq('A')].groupby(
        ['protocol', 'go_breadth_category'], observed=True).agg(
            n_unique_test_perturbations=('target_contrast', 'nunique'), n_target_appearances=('target_contrast', 'size')).reset_index().rename(columns={'go_breadth_category': 'category'})
    per_target_effects = paired(data['targets'][data['targets'].protocol.isin(PROTOCOLS)],
                               ['run_id', 'protocol', 'repeat', 'target_contrast', 'go_breadth_category', 'leiden_cluster'], 'mse')
    # Supplementary MSE differences are also computed directly from validated full-precision prediction inference.
    raw = data['profile_mse'][data['profile_mse'].protocol.isin(PROTOCOLS)]
    raw_target = raw.assign(weighted_mse=raw.mse * raw.weight).groupby(
        ['run_id', 'protocol', 'repeat', 'target_contrast', 'model'], observed=True).agg(
            weighted_mse=('weighted_mse', 'sum'), weight=('weight', 'sum')).reset_index()
    raw_target['mse'] = raw_target.weighted_mse / raw_target.weight
    raw_effects = paired(raw_target, ['run_id', 'protocol', 'repeat', 'target_contrast'], 'mse')
    comparison = per_target_effects.merge(raw_effects, on=['run_id', 'protocol', 'repeat', 'target_contrast', 'effect'], suffixes=('_saved', '_prediction'), validate='one_to_one')
    close(comparison.improvement_saved, comparison.improvement_prediction, 'Per-target paired MSE discrepancies.')
    distances = data['targets'][data['targets'].protocol.isin(PROTOCOLS) & data['targets'].model.isin(['C', 'D'])].merge(
        data['novelty'][['run_id', 'target_contrast', 'nearest_training_target', 'nearest_training_cosine_similarity', 'nearest_training_cosine_distance']],
        on=['run_id', 'target_contrast'], validate='many_to_one')
    tables = {
        'model_performance_by_split': performance,
        'model_performance_summary': summarise(performance, ['protocol', 'training_size', 'model'], 'rmse'),
        'paired_rmse_improvements_by_split': effects,
        'paired_rmse_improvements_summary': summarise(effects, ['protocol', 'effect'], 'improvement'),
        'go_breadth_performance_by_split': breadth,
        'go_breadth_performance_summary': summarise(breadth, ['protocol', 'category', 'model'], 'rmse'),
        'go_breadth_paired_improvements_by_split': breadth_effects,
        'go_breadth_paired_improvements_summary': summarise(breadth_effects, ['protocol', 'category', 'effect'], 'improvement'),
        'go_breadth_unique_test_counts': category_counts,
        'go_breadth_test_counts_by_split': data['coverage'][data['coverage'].protocol.isin(PROTOCOLS)],
        'paired_per_target_mse_improvements': per_target_effects,
        'paired_per_target_mse_from_predictions': raw_effects,
        'embedding_distance_per_target_error': distances,
    }
    # A single combined summary meets the performance + paired-improvement CSV deliverable.
    combined = []
    for table, estimate in [('model_performance_summary', 'rmse'), ('paired_rmse_improvements_summary', 'paired_rmse_improvement'),
                            ('go_breadth_performance_summary', 'rmse_by_go_breadth'), ('go_breadth_paired_improvements_summary', 'paired_rmse_improvement_by_go_breadth')]:
        combined.append(tables[table].assign(estimate=estimate, uncertainty='descriptive_split_SD'))
    tables['performance_and_improvements_summary'] = pd.concat(combined, ignore_index=True)
    for name, frame in tables.items():
        frame.to_csv(output / f'{name}.csv', index=False)
    data.update(tables)
    return data


def finish(fig, path, caption):
    fig.savefig(path.with_suffix('.png'), dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    CAPTIONS[path.stem] = caption


def clean(ax, absolute=False):
    sns.despine(ax=ax)
    ax.grid(axis='y', color='#E5E5E5', linewidth=.6)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if absolute:
        ax.set_ylim(bottom=0)


def uncertainty_note(fig, text='Points: saved splits · Diamond/line: mean · Error bars/bands: ±1 split SD (descriptive)'):
    fig.text(.5, -.02, text, ha='center', va='top', fontsize=9, color='#444444')


def range_text(values):
    values = sorted(set(int(x) for x in values))
    return str(values[0]) if len(values) == 1 else f'{values[0]}–{values[-1]}'


def excluded_clusters_text(data):
    excluded = data['plan']['metadata']['oversized_clusters_excluded_from_cluster_test']
    return ', '.join(f'{label} ({size} targets)' for label, size in excluded.items()) or 'none'


def paired_figures(data, output):
    effects = data['paired_rmse_improvements_by_split']
    for protocol in PROTOCOLS:
        fig, ax = plt.subplots(figsize=(7.4, 4.5), layout='constrained')
        subset = effects[effects.protocol == protocol]
        for x, (effect, (_, _, label, color_model)) in enumerate(EFFECTS.items()):
            values = subset.loc[subset.effect == effect].sort_values('repeat').improvement.to_numpy()
            ax.scatter(x + np.linspace(-.13, .13, len(values)), values, s=34, alpha=.72, color=COLORS[color_model], linewidth=.4, edgecolor='white', zorder=3)
            ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt='D', ms=6, color='black', capsize=4, lw=1.2, zorder=4)
            ax.text(x, .96, f'{values.mean():+.5f}', ha='center', va='top', transform=ax.get_xaxis_transform(), fontsize=9)
        ax.axhline(0, color='#555555', lw=1, linestyle='--')
        ax.set(xticks=range(4), xticklabels=[v[2] for v in EFFECTS.values()], ylabel='Paired test RMSE improvement',
               title=PROTOCOL_LABELS[protocol], xlim=(-.5, 3.5))
        ax.set_ylim(min(-.002, subset.improvement.min() * 1.15), max(.002, subset.improvement.max() * 1.22))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        clean(ax)
        uncertainty_note(fig, 'Positive: improvement · Points: five splits · Diamond/error bar: mean ±1 split SD')
        vals = subset.groupby('effect').improvement.mean()
        n_test = range_text(data['audit'].loc[data['audit'].protocol.eq(protocol), 'test_size'])
        caption = (f'{PROTOCOL_LABELS[protocol]}. Each paired RMSE difference uses exactly the same {n_test} test targets, '
                   f'{len(CONDITIONS)} conditions and {data["config"]["n_response_genes"]:,} genes within a split. Mean A−C={vals.context_direct:.5f}; '
                   f'B−D={vals.context_low_rank:.5f}; A−B={vals.low_rank_shared:.5f}; C−D={vals.low_rank_context:.5f}. '
                   'Positive values favor the second model. All four differences are displayed on the same scale. '
                   'Points are five saved splits; diamonds/error bars show mean ± sample SD, not biological uncertainty or confidence intervals. '
                   'Splits overlap; no significance test is implied. Small effects remain on the same unbroken axis as context effects.')
        finish(fig, output / f'01_paired_improvement_{protocol}', caption)


def category_labels(data, protocol):
    counts = data['go_breadth_unique_test_counts'].query('protocol == @protocol').set_index('category')
    return [f'{category.title()}\n{int(counts.loc[category, "n_unique_test_perturbations"])} unique targets' for category in CATEGORIES]


def breadth_figures(data, output):
    frame = data['go_breadth_performance_by_split']
    for improvement in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout='constrained', sharey=True)
        for ax, protocol in zip(axes, PROTOCOLS):
            for j, name in enumerate(('C', 'D')):
                x = np.arange(3) + (j - .5) * .22
                category_means = []
                for k, category in enumerate(CATEGORIES):
                    if improvement:
                        effect = 'context_direct' if name == 'C' else 'context_low_rank'
                        rows = data['go_breadth_paired_improvements_by_split']
                        values = rows[(rows.protocol == protocol) & (rows.category == category) & (rows.effect == effect)].sort_values('repeat').improvement.to_numpy()
                    else:
                        values = frame[(frame.protocol == protocol) & (frame.category == category) & (frame.model == name)].sort_values('repeat').rmse.to_numpy()
                    require(len(values) > 0, f'No observed values for {protocol}/{category}/{name}.')
                    category_means.append(values.mean())
                    ax.scatter(x[k] + np.linspace(-.045, .045, len(values)), values, color=COLORS[name], s=18, alpha=.45, linewidth=0, zorder=3)
                    ax.errorbar(x[k], values.mean(), yerr=values.std(ddof=1), fmt='D', ms=5, color=COLORS[name],
                                mec='black', mew=.4, capsize=3, lw=1.2, zorder=4)
                ax.plot(x, category_means, color=COLORS[name], lw=.8, alpha=.7)
            ax.set(xticks=range(3), xticklabels=category_labels(data, protocol), title=PROTOCOL_LABELS[protocol])
            ax.set_xlim(-.45, 2.45)
            clean(ax, absolute=not improvement)
            if improvement:
                ax.axhline(0, color='#555555', lw=1, linestyle='--')
        axes[0].set_ylabel('Paired test RMSE improvement' if improvement else 'Test RMSE')
        labels = ['A − C: context, direct', 'B − D: context, low rank'] if improvement else ['C: condition direct', 'D: condition low rank']
        handles = [Line2D([0], [0], marker='D', color=COLORS[m], lw=1, label=label) for m, label in zip(('C', 'D'), labels)]
        fig.legend(handles=handles, loc='outside upper center', ncol=2, frameon=False)
        uncertainty_note(fig, 'Points: observed split/category values · Diamonds: mean ±1 split SD · Counts: unique targets across five splits')
        stem = '02_go_breadth_context_improvement' if improvement else '02_go_breadth_prediction_error'
        if improvement:
            estimates = data['go_breadth_paired_improvements_summary']
            estimates = estimates[estimates.effect.isin(['context_direct', 'context_low_rank'])]['mean']
            observable = f'Mean paired context improvements range from {estimates.min():+.5f} to {estimates.max():+.5f} across the displayed protocol/categories. These are observational annotations, not causal effects of breadth.'
        else:
            estimates = data['go_breadth_performance_summary']
            estimates = estimates[estimates.model.isin(['C', 'D'])]['mean']
            observable = f'Mean C/D category RMSE ranges from {estimates.min():.5f} to {estimates.max():.5f}. Breadth-associated differences are descriptive and can reflect target composition.'
        finish(fig, output / stem, 'All conditions pooled; categories are the saved low (1–2), medium (3), high (≥4) GO Slim BP counts. '
               'Each category RMSE is computed within each split before averaging across splits; targets are not pooled across repeated appearances. '
               'Paired effects use identical target-condition rows in each category and split. ' + observable +
               ' Counts beneath labels are unique test perturbations over all five splits within each protocol, not the sum of repeated appearances. '
               'Diamonds/error bars show mean ± sample SD across the available splits (five here), not SEM or confidence intervals. No missing category is imputed.')


def generalization_figure(data, output):
    frame = data['performance'][data['performance'].protocol.isin(PROTOCOLS)]
    fig, ax = plt.subplots(figsize=(7.4, 4.8), layout='constrained')
    for i, name in enumerate(MODELS):
        for j, protocol in enumerate(PROTOCOLS):
            values = frame[(frame.model == name) & (frame.protocol == protocol)].sort_values('repeat').rmse.to_numpy()
            x = i + (j - .5) * .28
            marker = 'o' if j == 0 else 's'
            face = COLORS[name] if j == 0 else 'white'
            ax.scatter(x + np.linspace(-.045, .045, len(values)), values, s=27, marker=marker,
                       facecolor=face, edgecolor=COLORS[name], lw=1, alpha=.55, zorder=3)
            ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt=marker, color=COLORS[name],
                        mfc=face, mec='black', mew=.5, ms=7, capsize=4, lw=1.4, zorder=4)
    ax.set(xticks=range(4), xticklabels=['A\nShared direct', 'B\nShared low rank', 'C\nCondition direct', 'D\nCondition low rank'],
           ylabel='Test RMSE', title='Generalization across holdout designs')
    clean(ax, absolute=True)
    ax.set_ylim(top=frame.loc[frame.model.isin(MODELS), 'rmse'].max() * 1.15)
    handles = [Line2D([0], [0], marker=m, color='#555555', markerfacecolor=f, linestyle='', label=PROTOCOL_LABELS[p])
               for m, f, p in [('o', '#555555', 'random_holdout'), ('s', 'white', 'cluster_holdout')]]
    ax.legend(handles=handles, frameon=False, loc='upper center')
    n_test = range_text(data['audit'].loc[data['audit'].protocol.isin(PROTOCOLS), 'test_size'])
    n_profiles = range_text(data['audit'].loc[data['audit'].protocol.isin(PROTOCOLS), 'test_target_condition_count'])
    uncertainty_note(fig, f'Each split: {n_test} targets × {len(CONDITIONS)} conditions · Mean ±1 split SD · Test compositions differ between protocols')
    finish(fig, output / '03_random_vs_cluster_holdout',
           'Pooled-condition test RMSE for Models A–D under five random and five whole-cluster holdouts. '
           f'Actual partition sizes are recorded per run; tests have {n_test} targets and {n_profiles} target-condition profiles. '
           'Small points show individual splits; larger points/error bars show mean ± sample split SD. '
           f'Target compositions differ. Oversized clusters excluded from cluster tests: {excluded_clusters_text(data)}. '
           'Thus differences between protocols are not a matched estimate of distribution shift. '
           'The RMSE axis begins at zero; no inference of statistical significance is made.')


def learning_figure(data, output):
    frame = data['performance'][data['performance'].protocol.eq('training_size')]
    fig, ax = plt.subplots(figsize=(7.4, 4.8), layout='constrained')
    styles = dict(A=('o', '-'), B=('s', '--'), C=('^', '-'), D=('D', '--'))
    for name in MODELS:
        summary = frame[frame.model.eq(name)].groupby('training_size').rmse.agg(['mean', 'std'])
        marker, style = styles[name]
        ax.plot(summary.index, summary['mean'], marker=marker, ls=style, color=COLORS[name], lw=1.5,
                ms=5, markerfacecolor='white' if name in ('B', 'D') else COLORS[name], label=f'Model {name}')
        ax.fill_between(summary.index, summary['mean'] - summary['std'], summary['mean'] + summary['std'], color=COLORS[name], alpha=.10)
    ax.set(xticks=sorted(frame.training_size.unique()), xlabel='Training perturbation targets', ylabel='Test RMSE',
           title='Data scarcity: verified nested training subsets')
    ax.legend(frameon=False, loc='upper right', ncol=2)
    ax.set_ylim(top=frame.loc[frame.model.isin(MODELS), 'rmse'].max() * 1.15)
    clean(ax, absolute=True)
    uncertainty_note(fig, 'Mean ±1 split SD over five parents · Validation/test targets fixed within each parent')
    sizes = sorted(frame.training_size.unique())
    c_means = frame[frame.model.eq('C')].groupby('training_size').rmse.mean()
    finish(fig, output / '04_nested_learning_curves',
           f'Pooled-condition test RMSE at {", ".join(str(x) for x in sizes)} training targets. '
           'Saved target IDs and balanced-order prefixes were checked: subsets are nested and validation/test IDs are identical within each parent. '
           'Lines/bands show mean ± sample SD across five parent splits, which share some test targets and are not independent biological replicates. '
           f'Model C mean RMSE is {c_means.iloc[0]:.5f} at n={sizes[0]} and {c_means.iloc[-1]:.5f} at n={sizes[-1]}. '
           'PCA is fitted on training targets only: 24 components at n=25, 32 otherwise, so this curve includes that preprocessing change. '
           'Models were selected using validation data in the original runs; no new training was performed. The RMSE axis starts at zero.')


def distance_figure(data, output):
    frame = data['embedding_distance_per_target_error']
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout='constrained', sharex=True, sharey=True)
    for ax, name in zip(axes, ('C', 'D')):
        sns.scatterplot(data=frame[frame.model.eq(name)], x='nearest_training_cosine_distance', y='rmse',
                        hue='model', style='protocol', style_order=list(PROTOCOLS),
                        palette=COLORS, markers={'random_holdout': 'o', 'cluster_holdout': 's'},
                        alpha=.48, s=26, linewidth=.2, edgecolor='white', ax=ax, legend=False)
        ax.set(title=f'Model {name}', xlabel='Cosine distance to nearest training target', ylabel='Per-perturbation RMSE')
        ax.title.set_color(COLORS[name])
        ax.set_xlim(left=0)
        clean(ax, absolute=True)
    handles = [Line2D([0], [0], marker=marker, color='#555555', linestyle='', label=PROTOCOL_LABELS[p])
               for p, marker in zip(PROTOCOLS, ('o', 's'))]
    fig.legend(handles=handles, loc='outside upper center', ncol=2, frameon=False)
    uncertainty_note(fig, 'One point per held-out target appearance · Repeated targets across splits are retained and are not independent')
    finish(fig, output / '05_embedding_distance',
           'For Models C and D, each point is one test target in one saved random or cluster split. '
           'Cosine distance = 1 − maximum cosine similarity to that run’s training targets, recomputed in the original pretrained embedding space '
           f'and checked against saved nearest-neighbor identities and scores. Per-target RMSE pools all {len(CONDITIONS)} conditions and {data["config"]["n_response_genes"]:,} genes. '
           'Repeated appearances of a target across splits are retained; this descriptive scatter is not an independent-sample correlation test. '
           'The two protocols evaluate different target compositions. No fitted trend, significance claim, or causal interpretation is added.')


def mse_supplement(data, output):
    frame = data['paired_per_target_mse_from_predictions']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained', sharey=True)
    rng = np.random.default_rng(20261202)
    for ax, protocol in zip(axes, PROTOCOLS):
        for x, (effect, (_, _, label, color_model)) in enumerate(EFFECTS.items()):
            subset = frame[(frame.protocol == protocol) & (frame.effect == effect)]
            ax.scatter(x + rng.uniform(-.17, .17, len(subset)), subset.improvement,
                       color=COLORS[color_model], s=9, alpha=.22, lw=0, rasterized=False)
            split_means = subset.groupby('run_id').improvement.mean()
            ax.errorbar(x, split_means.mean(), yerr=split_means.std(ddof=1), fmt='D', ms=5,
                        color='black', capsize=3, lw=1, zorder=4)
        ax.set(xticks=range(4), xticklabels=[v[2] for v in EFFECTS.values()], title=PROTOCOL_LABELS[protocol])
        ax.tick_params(axis='x', labelsize=9)
        ax.axhline(0, color='#555555', ls='--', lw=1)
        clean(ax)
    axes[0].set_ylabel('Paired per-perturbation MSE improvement')
    uncertainty_note(fig, 'Faint points: target appearances · Diamonds/error bars: mean ±1 SD of the five split means')
    finish(fig, output / 'S01_paired_per_target_mse',
           'Supplementary paired per-target MSE differences for the same four factorial comparisons. '
           'Full-precision predictions are reproduced from saved checkpoints and saved PCA solely for validation/inference, without fitting; '
           'these reproduce the original per-target MSE tables and the float32 saved prediction layers within storage precision. '
           'MSE averages squared residuals over genes and the three conditions within each target; it is not a difference of RMSEs. '
           'Faint points show individual target appearances; black diamonds/error bars show the mean ± sample SD of five split-level mean MSE improvements. '
           'Targets recurring across splits are not independent biological replicates. Individual targets can worsen despite a positive average context improvement.')


def write_summary(data, results, output):
    """Write summaries from observed values; support any saved pool size."""
    perf = data['model_performance_summary']
    effects = data['paired_rmse_improvements_summary']
    n_runs = len(data['audit'])
    config = data['config']
    count = config['n_targets']
    genes = config['n_response_genes']
    lines = ['# Models A–D: figure summary', '',
             f'**No retraining during figure generation.** Eight figures summarize {n_runs} completed evaluations of {count:,} targets. '
             'Primary metrics pool all three stimulation conditions.', '',
             '## Model performance', '',
             '| Holdout | A RMSE | B RMSE | C RMSE | D RMSE | Condition-mean baseline |',
             '|---|---:|---:|---:|---:|---:|']
    for protocol in PROTOCOLS:
        rows = perf[perf.protocol.eq(protocol)].set_index('model')
        cells = [f'{rows.loc[m, "mean"]:.5f} ± {rows.loc[m, "sd"]:.5f}' for m in (*MODELS, 'training_condition_mean')]
        lines.append('| ' + PROTOCOL_LABELS[protocol] + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Values are mean ± **sample split SD**, not SEM or confidence intervals. Lower RMSE is better.', '',
              '## Paired improvements', '', '| Difference | Random holdout | Cluster holdout |', '|---|---:|---:|']
    for effect, (left, right, _, _) in EFFECTS.items():
        cells = []
        for protocol in PROTOCOLS:
            row = effects[(effects.protocol == protocol) & (effects.effect == effect)].iloc[0]
            cells.append(f'{row["mean"]:+.6f} ± {row["sd"]:.6f}')
        lines.append(f'| {left} − {right} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Positive values favor the second model. These comparisons use identical target-condition observations within each saved split. '
              'The condition-mean baseline in the table shows whether target embeddings add predictive benefit beyond condition-specific mean LFCs.', '',
              '## Sampling and coverage', '',
              '| Holdout | Test targets per split | Unique test targets across repeats |', '|---|---:|---:|']
    for protocol in PROTOCOLS:
        audits = data['audit'][data['audit'].protocol.eq(protocol)]
        targets = data['targets'][(data['targets'].protocol == protocol) & (data['targets'].model == 'A')]
        lines.append(f'| {PROTOCOL_LABELS[protocol]} | {range_text(audits.test_size)} | {targets.target_contrast.nunique()} |')
    sizes = data['plan']['metadata']['learning_sizes']
    lines += ['', f'Verified nested training sizes: **{", ".join(map(str, sizes))}**. Validation/test IDs stay fixed within each of the five parent splits. '
              'GO Slim category counts are reported in `go_breadth_unique_test_counts.csv` and beneath plot labels.', '',
              '## Validation and interpretation', '',
              f'All {n_runs} runs passed checks for shared A–D assignments and test observations, common {genes:,}-gene panels, '
              'saved predictions/metrics, and missing/duplicated target-condition rows (none found). '
              'Overall RMSE is the square root of the weighted average squared residual over genes and target-condition profiles; '
              'per-target RMSEs are not averaged to form overall RMSE. Targets and their three conditions contribute equally.', '',
              'The baseline is the weighted **mean training perturbation LFC per condition**, not NTC expression. '
              'The observed LFCs are donor-balanced differences from matched run/donor/condition NTCs.', '',
              '## Limitations', '',
              '- Error bars/bands are descriptive SD over overlapping splits; they are not independent biological replicates or confidence intervals. No significance claims are made.',
              f'- Whole-cluster tests exclude oversized clusters: {excluded_clusters_text(data)}. Protocol comparisons differ in target composition and are not matched distribution-shift estimates.',
              '- The response panel was selected before the repeated splits; results are conditional on that panel. PCA and model fitting/selection are training/validation only within each run.',
              '- PCA has 24 components at n=25 and 32 otherwise. GO breadth and nearest-target embedding distance are descriptive annotations.', '',
              '## Files', '', '- [Figure captions and full PNG/PDF paths](CAPTIONS.md)',
              '- [Performance and paired-improvement summary](performance_and_improvements_summary.csv)',
              '- [Methods and prediction-identity audit](METHODS_AND_VALIDATION.md)',
              '- [Validation report](validation_report.json)', '- [All output paths and hashes](output_manifest.csv)', '',
              'Regenerate with `python scripts/plot_presentation_summary.py --results YOUR_RESULTS --output YOUR_FIGURES`. '
              'All figures are 300-dpi PNG and vector PDF.']
    (output / 'SUMMARY.md').write_text('\n'.join(lines).replace('\\n', '\n') + '\n')
    # These files retain detailed counts and numerical checks without crowding the summary.
    methods = ['# Methods and validation', '',
               f'Source: `{results.resolve()}`. Pool: {count:,} targets; panel: {genes:,} response genes.', '',
               '## Metric and preprocessing', '',
               '**RMSE = sqrt(Σᵢ wᵢ mean_g[(yᵢg − ŷᵢg)²] / Σᵢ wᵢ)**. Weights are renormalized within each category. '
               'Per-target MSE pools conditions before its square root. Paired MSE differences are supplied separately from RMSE differences.', '',
               'Responses: log2(target CPM + 1) − log2(matched pooled-control CPM + 1), using full-library totals. '
               'Guide responses are cell-weighted within donor and donors are equally averaged. No donor-specific prediction claim is made.', '',
               'The saved condition-mean baseline is reproduced from training perturbation responses only. Other saved baselines are the global training LFC mean and zero LFC.', '',
               '## Source layout and access policy', '', config['test_policy'], '', config['fixed_panel_caveat'], '',
               '## Actual partitions', '', '| Run | Train | Validation | Test |', '|---|---:|---:|---:|']
    for part in data['plan']['partitions']:
        methods.append(f'| {part["run_id"]} | {len(part["train_ids"])} | {len(part["validation_ids"])} | {len(part["test_ids"])} |')
    methods += ['', '## GO Slim coverage', '', '| Holdout | Category | Unique targets | Target appearances |', '|---|---|---:|---:|']
    for row in data['go_breadth_unique_test_counts'].itertuples():
        methods.append(f'| {PROTOCOL_LABELS[row.protocol]} | {row.category} | {row.n_unique_test_perturbations} | {row.n_target_appearances} |')
    methods += ['', 'Categories are the existing low/medium/high labels; no bins are refitted for plotting. '
                'Per-split sizes and category metrics are retained in separate CSVs; no missing category is imputed.', '',
                '## Prediction identity audit', '']
    identities = data['identity']
    for pair in ('A/B', 'C/D'):
        rows = identities[identities.comparison.eq(pair)]
        methods.append(f'- {pair}: exact equality {int(rows.exact_equal_predictions.sum())}/{len(rows)} runs; '
                       f'numerical equivalence {int(rows.numerically_equal_predictions.sum())}/{len(rows)} runs '
                       '(atol=1e-12, rtol=1e-10). '
                       f'Prediction RMS differences: {rows.prediction_rms_difference.min():.3g}–{rows.prediction_rms_difference.max():.3g}. '
                       f'Absolute overall RMSE differences: {rows.rmse_difference.abs().min():.3g}–{rows.rmse_difference.abs().max():.3g}.')
    for row in identities[identities.numerically_equal_predictions].itertuples():
        message = (f'- `{row.run_id}` {row.comparison}: n={row.training_size}, input dimension={row.pca_components}, '
                   f'low-rank dimension={row.right_rank}, ridge strengths={row.left_ridge:g}/{row.right_ridge:g}.')
        if row.comparison == 'A/B' and row.pca_components == row.right_rank and row.left_ridge == row.right_ridge:
            message += ' The rank constraint is inactive, so numerical equivalence is expected.'
        methods.append(message)
    methods += ['', 'Near-overlapping RMSE does not mean identical predictions. Strong regularization can shrink embedding contributions toward average responses. '
                'Checkpoints retain distinct direct/reduced-rank parameterizations. Full-precision saved checkpoint inference is checked against float32 prediction layers '
                'and the original full-precision metric CSVs; no fitting occurs in this audit.']
    (output / 'METHODS_AND_VALIDATION.md').write_text('\n'.join(methods).replace('\\n', '\n') + '\n')
    caption_lines = ['# Figure captions and output paths', '']
    for stem, caption in CAPTIONS.items():
        caption_lines += [f'## {stem}', '', caption, '', f'- PNG: `{(output / (stem + ".png")).resolve()}`',
                          f'- PDF: `{(output / (stem + ".pdf")).resolve()}`', '']
    (output / 'CAPTIONS.md').write_text('\n'.join(caption_lines).replace('\\n', '\n') + '\n')
    (output / 'captions.json').write_text(json.dumps(CAPTIONS, indent=2) + '\n')
    files = sorted(p for p in output.iterdir() if p.is_file() and p.name != 'output_manifest.csv')
    pd.DataFrame([dict(path=str(p.resolve()), filename=p.name, bytes=p.stat().st_size, sha256=sha256(p)) for p in files]).to_csv(output / 'output_manifest.csv', index=False)


def configure_style():
    sns.set_theme(style='ticks', context='paper', font='DejaVu Sans', font_scale=1.25,
                  rc={'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8,
                      'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300,
                      'axes.titlesize': 12, 'axes.labelsize': 11, 'xtick.labelsize': 10,
                      'ytick.labelsize': 10, 'legend.fontsize': 10})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/perturbseq_protocols_pca32')
    parser.add_argument('--output', type=Path, default=ROOT / 'figures/presentation_summary')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_style()
    data = derive_tables(audit(args.results.resolve(), output), output)
    paired_figures(data, output)
    breadth_figures(data, output)
    generalization_figure(data, output)
    learning_figure(data, output)
    distance_figure(data, output)
    mse_supplement(data, output)
    write_summary(data, args.results, output)
    print(f'Saved {len(CAPTIONS)} figure pairs and audited tables under {output}', flush=True)


if __name__ == '__main__':
    main()
