#!/usr/bin/env python
"""Prepare fixed response data, then run one saved target partition per job."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import anndata as ad
import numpy as np
import pandas as pd

from perturbseq_models import (CONDITIONS, MODEL_NAMES, EmbeddingPCA, aggregate_profiles,
                              dense, load_embeddings, prepare_pseudobulk, regression_metrics)
from perturbseq_splits import (TargetPartition, build_protocol_plan, go_breadth_categories,
                              save_protocol_plan)
from perturbseq_experiments import select_models

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'results/perturbseq_protocols_pca32'


def write_json(path, record):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def prepare(args):
    output = args.output.resolve()
    if (output / 'splits/plan.json').exists():
        raise ValueError('Plan already exists. Use a new output directory to preserve completed experiments.')
    pool = output / 'pool'
    pool.mkdir(parents=True, exist_ok=True)
    data = args.data.resolve()
    embeddings = load_embeddings(data / 'gene_embeddings.h5ad', data / 'splits.csv')
    source_target_count = embeddings.n_obs
    source_split_counts = embeddings.obs['split'].astype(str).value_counts().to_dict()
    allowed_splits = ('train', 'validation', 'test') if args.include_source_test else ('train', 'validation')
    replicates = prepare_pseudobulk(data / 'GWCD4i.pseudobulk_benchmark_subset.h5ad', embeddings,
                                   allowed_splits=allowed_splits)
    ids = set(replicates.obs.target_contrast)
    embeddings = embeddings[embeddings.obs_names.isin(ids)].copy()
    if len(ids) != args.expected_targets:
        raise ValueError(f'Expected {args.expected_targets} eligible targets; found {len(ids)}.')
    embeddings.obs['original_split'] = embeddings.obs['split'].astype(str)
    embeddings.obs['leiden_cluster'] = embeddings.obs['leiden_cluster'].astype(str)
    embeddings.obs['go_breadth_category'] = go_breadth_categories(
        embeddings.obs['go_bp_slim_term_count'], args.go_low_max, args.go_medium_max)
    profiles = aggregate_profiles(replicates, embeddings)
    if not profiles.obs.groupby('target_contrast', observed=True).culture_condition.nunique().eq(3).all():
        raise ValueError('Every eligible target must have all three stimulation conditions.')
    profiles.obs['original_split'] = profiles.obs['split'].astype(str)
    embeddings.write_h5ad(pool / 'gene_embeddings.h5ad', compression='gzip')
    profiles.write_h5ad(pool / 'target_condition_lfc.h5ad', compression='gzip')
    replicates.write_h5ad(pool / 'replicate_lfc.h5ad', compression='gzip')
    targets = embeddings.obs.reset_index(drop=True)
    targets.to_csv(pool / 'targets.csv', index=False)
    plan, metadata = build_protocol_plan(targets, base_seed=args.seed, learning_sizes=tuple(args.learning_sizes))
    metadata['go_categories'] = {'unannotated': 'missing or zero', 'low': f'1–{args.go_low_max}',
                                 'medium': f'{args.go_low_max + 1}–{args.go_medium_max}',
                                 'high': f'>{args.go_medium_max}'}
    save_protocol_plan(plan, targets, output / 'splits', metadata)
    sources = ['gene_embeddings.h5ad', 'splits.csv', 'GWCD4i.pseudobulk_benchmark_subset.h5ad']
    excluded_source_targets = source_target_count - len(ids)
    config = dict(source_directory=str(data), source_sha256={name: digest(data / name) for name in sources},
                  source_target_count=source_target_count, source_split_counts=source_split_counts,
                  source_test_partition_included=args.include_source_test,
                  source_targets_excluded_from_resampling=excluded_source_targets,
                  n_targets=len(ids), n_response_genes=profiles.n_vars,
                  response_gene_panel_sha256=hashlib.sha256('\n'.join(profiles.var_names).encode()).hexdigest(),
                  pca_components_requested=32, pca_components_rule='min(32, n_train_targets - 1, embedding_width - 1)',
                  pca_whiten=False, embedding_scaling='training centering only; no variance scaling',
                  ridge_strengths=[0.0001, 0.001, 0.01, 0.1, 1, 10, 100], ranks=[4, 8, 16, 32],
                  response_preprocessing=json.loads(replicates.uns['preprocessing_json']),
                  aggregation=profiles.uns['aggregation'], selection='validation macro target-condition MSE; no refit on validation',
                  test_policy=f'No current-run test responses used for PCA, fitting, selection, or sampling. {excluded_source_targets} source targets are outside the resampling pool. Source labels are reassigned by saved experiment plans.',
                  fixed_panel_caveat=f'The existing {profiles.n_vars}-gene panel was selected before these resplits using the source training partition. Results are conditional on that fixed panel, not an end-to-end independent feature-selection evaluation.',
                  strata_policy='Leiden labels are fixed unsupervised source labels; GO cutoffs are fixed external-annotation counts.',
                  n_runs=len(plan), seed=args.seed)
    write_json(output / 'config.json', config)
    print(json.dumps(metadata, indent=2), flush=True)
    print(f'Prepared {len(plan)} runs under {output}', flush=True)


def nearest_training(embeddings, partition):
    """Cosine novelty in original pretrained embedding space, without learned transforms."""
    train = dense(embeddings[list(partition.train_ids)].X)
    test = dense(embeddings[list(partition.test_ids)].X)
    train_norm, test_norm = np.linalg.norm(train, axis=1), np.linalg.norm(test, axis=1)
    if np.any(train_norm == 0) or np.any(test_norm == 0):
        raise ValueError('Cosine similarity undefined for zero-norm embeddings.')
    similarities = (test / test_norm[:, None]) @ (train / train_norm[:, None]).T
    closest = similarities.argmax(axis=1)
    frame = embeddings[list(partition.test_ids)].obs.copy().reset_index(drop=True)
    frame['nearest_training_target'] = np.array(partition.train_ids)[closest]
    frame['nearest_training_cosine_similarity'] = similarities[np.arange(len(closest)), closest]
    return frame


def run(args):
    started = time.time()
    output = args.output.resolve()
    plan = json.loads((output / 'splits/plan.json').read_text())
    partition = TargetPartition.from_dict(plan['partitions'][args.index])
    destination = output / 'runs' / partition.run_id
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'complete.json').exists():
        completed = json.loads((destination / 'complete.json').read_text())
        if completed['pool_config_sha256'] != digest(output / 'config.json'):
            raise ValueError('Completed results use a different configuration; use a fresh output directory.')
        print(f'{partition.run_id} already complete; preserving results.', flush=True)
        return
    config = json.loads((output / 'config.json').read_text())
    embeddings = ad.read_h5ad(output / 'pool/gene_embeddings.h5ad')
    profiles = ad.read_h5ad(output / 'pool/target_condition_lfc.h5ad')
    targets = embeddings.obs.reset_index(drop=True)
    assignments = partition.assignments(targets)
    assignments.to_csv(destination / 'assignments.csv', index=False)
    split_by_id = assignments.set_index('target_contrast')['split']
    embeddings.obs['split'] = embeddings.obs['target_contrast'].map(split_by_id).to_numpy()
    profiles.obs['split'] = profiles.obs['target_contrast'].map(split_by_id).to_numpy()
    n_components = min(config['pca_components_requested'], len(partition.train_ids) - 1, embeddings.n_vars - 1)
    pca = EmbeddingPCA.fit(embeddings, n_components)
    pca.save(destination / 'embedding_pca.npz')
    positions = embeddings.obs_names.get_indexer(profiles.obs.target_contrast)
    if (positions < 0).any():
        raise ValueError('Profile embedding alignment failed.')
    x = pca.transform(embeddings.X)[positions]
    y = dense(profiles.X)
    conditions = profiles.obs.culture_condition.astype(str).to_numpy()
    weights = profiles.obs.profile_weight.to_numpy(float)
    masks = {split: profiles.obs.split.eq(split).to_numpy() for split in ('train', 'validation', 'test')}
    train, val = masks['train'], masks['validation']
    ranks = sorted(set(min(rank, n_components) for rank in config['ranks']))
    print(f'{partition.run_id}: {len(partition.train_ids)}/{len(partition.validation_ids)}/{len(partition.test_ids)} targets; {n_components} PCs', flush=True)
    models, trials = select_models(x[train], y[train], conditions[train], weights[train],
                                  x[val], y[val], conditions[val], weights[val], config['ridge_strengths'], ranks)
    trials.to_csv(destination / 'hyperparameter_search.csv', index=False)
    # All model choices are finalized before accessing test responses for evaluation.
    selected = {name: dict(description=MODEL_NAMES[name], ridge_strength=model.ridge_strength,
                           effective_penalty=model.effective_penalty, rank=model.rank,
                           parameter_count=model.parameter_count) for name, model in models.items()}
    write_json(destination / 'selected_models.json', selected)
    model_dir = destination / 'models'
    model_dir.mkdir(exist_ok=True)
    predictions = {}
    for name, model in models.items():
        model.save(model_dir / f'{name}.npz')
        predictions[name] = model.predict(x, conditions)
    mean = np.average(y[train], axis=0, weights=weights[train])
    condition_means = {condition: np.average(y[train & (conditions == condition)], axis=0,
                                            weights=weights[train & (conditions == condition)]) for condition in CONDITIONS}
    predictions['training_mean'] = np.broadcast_to(mean, y.shape)
    predictions['training_condition_mean'] = np.stack([condition_means[c] for c in conditions])
    predictions['zero_response'] = np.zeros_like(y)
    common = dict(run_id=partition.run_id, protocol=partition.protocol, repeat=partition.repeat,
                  seed=partition.seed, parent_run_id=partition.parent_run_id, training_size=len(partition.train_ids),
                  validation_size=len(partition.validation_ids), test_size=len(partition.test_ids), pca_components=n_components)
    metrics, per_target, strata = [], [], []
    for name, predicted in predictions.items():
        for split, mask in masks.items():
            for condition in ('All', *CONDITIONS):
                subset = mask if condition == 'All' else mask & (conditions == condition)
                metrics.append(common | dict(model=name, split=split, condition=condition,
                               **regression_metrics(y[subset], predicted[subset], weights[subset])))
            obs = profiles.obs.loc[mask].copy()
            row_mse = np.mean((y[mask] - predicted[mask]) ** 2, axis=1)
            row_mae = np.mean(np.abs(y[mask] - predicted[mask]), axis=1)
            obs['mse'], obs['mae'] = row_mse, row_mae
            columns = ['target_contrast', 'leiden_cluster', 'go_breadth_category', 'go_bp_slim_term_count', 'go_bp_slim_term_count_bin']
            for _, row in obs.iterrows():
                per_target.append(common | {key: row[key] for key in columns} |
                                  dict(model=name, split=split, condition=str(row.culture_condition),
                                       mse=float(row.mse), rmse=float(np.sqrt(row.mse)), mae=float(row.mae)))
            for target, rows in obs.groupby('target_contrast', observed=True):
                mse = float(np.average(rows.mse, weights=rows.profile_weight))
                per_target.append(common | {key: rows.iloc[0][key] for key in columns} |
                                  dict(model=name, split=split, condition='All', mse=mse, rmse=float(np.sqrt(mse)),
                                       mae=float(np.average(rows.mae, weights=rows.profile_weight))))
        if name in MODEL_NAMES:
            for split in ('validation', 'test'):
                for group in ('leiden_cluster', 'go_breadth_category', 'go_bp_slim_term_count_bin'):
                    for label in sorted(profiles.obs.loc[masks[split], group].astype(str).unique()):
                        for condition in ('All', *CONDITIONS):
                            subset = masks[split] & profiles.obs[group].astype(str).eq(label).to_numpy()
                            if condition != 'All':
                                subset &= conditions == condition
                            strata.append(common | dict(model=name, split=split, condition=condition,
                                          stratum_column=group, stratum=label,
                                          n_targets=profiles.obs.loc[subset, 'target_contrast'].nunique(),
                                          **regression_metrics(y[subset], predicted[subset], weights[subset])))
    pd.DataFrame(metrics).to_csv(destination / 'metrics.csv', index=False)
    pd.DataFrame(per_target).to_csv(destination / 'per_target_metrics.csv', index=False)
    pd.DataFrame(strata).to_csv(destination / 'stratified_metrics.csv', index=False)
    nearest_training(embeddings, partition).assign(**common).to_csv(destination / 'test_embedding_novelty.csv', index=False)
    evaluation = profiles[val | masks['test']].copy()
    for name in MODEL_NAMES:
        evaluation.layers[name] = predictions[name][val | masks['test']].astype(np.float32)
    evaluation.uns['run_id'] = partition.run_id
    evaluation.uns['prediction_layers'] = 'A/B/C/D; X contains observed donor-balanced LFC profiles'
    evaluation.write_h5ad(destination / 'evaluation_predictions.h5ad', compression='gzip')
    write_json(destination / 'complete.json', common | dict(partition=partition.to_dict(), selected_models=selected,
               effective_rank_grid=ranks, pca_explained_variance=float(pca.explained_variance_ratio.sum()),
               panel_sha256=config['response_gene_panel_sha256'], pool_config_sha256=digest(output / 'config.json'),
               elapsed_seconds=time.time() - started))
    print(f'Completed {partition.run_id} in {time.time() - started:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'run'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--data', type=Path, default=ROOT / 'notebooks/project_data')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20261202)
    parser.add_argument('--expected-targets', type=int, default=255)
    parser.add_argument('--include-source-test', action='store_true', help='Include test-labeled source rows in the resampling pool when all source targets are saved in one file.')
    parser.add_argument('--learning-sizes', type=int, nargs='+', default=[25, 50, 100, 150])
    parser.add_argument('--go-low-max', type=int, default=2)
    parser.add_argument('--go-medium-max', type=int, default=3)
    args = parser.parse_args()
    (prepare if args.stage == 'prepare' else run)(args)


if __name__ == '__main__':
    main()
