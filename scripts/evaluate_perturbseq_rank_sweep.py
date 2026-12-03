#!/usr/bin/env python
"""Evaluate predefined fixed ranks; reuse saved validation searches and PCA."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from perturbseq_models import EmbeddingPCA, LinearResponseModel, RidgeFamily, dense, regression_metrics
from run_perturbseq_benchmarks import digest, write_json

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze_plan(results, output):
    """Choose conditional ridge strengths without reading any test outcomes."""
    config = json.loads((results / 'config.json').read_text())
    require(config['n_targets'] == 1000, 'This figure request targets the 1,000-perturbation dataset.')
    source = json.loads((results / 'splits/plan.json').read_text())
    partitions = [p for p in source['partitions'] if p['protocol'] == 'random_holdout']
    require(len(partitions) == 5, 'The rank sweep requires the five saved random holdouts.')
    ranks = sorted(config['ranks'])
    choices = []
    for partition in partitions:
        folder = results / 'runs' / partition['run_id']
        pca = EmbeddingPCA.load(folder / 'embedding_pca.npz')
        require(set(pca.train_target_ids) == set(partition['train_ids']), 'PCA training IDs disagree.')
        trials = pd.read_csv(folder / 'hyperparameter_search.csv')
        for name in ('B', 'D'):
            for rank in ranks:
                require(rank <= pca.components.shape[0], 'A requested rank exceeds the saved input dimension.')
                candidates = trials[trials.model.eq(name) & trials.response_rank.eq(rank)].sort_values('ridge_strength')
                require(set(candidates.ridge_strength) == set(config['ridge_strengths']), 'Incomplete saved ridge grid.')
                require(not candidates.ridge_strength.duplicated().any(), 'Duplicate validation candidates.')
                best = None
                for row in candidates.itertuples():
                    # Match the original selection tolerance and ascending-grid tie order.
                    if best is None or row.validation_mse < best.validation_mse - 1e-12:
                        best = row
                choices.append(dict(run_id=partition['run_id'], repeat=partition['repeat'], seed=partition['seed'],
                                    model=name, rank=rank, ridge_strength=float(best.ridge_strength),
                                    saved_validation_mse=float(best.validation_mse),
                                    input_dimension=pca.components.shape[0],
                                    pca_sha256=digest(folder / 'embedding_pca.npz'),
                                    validation_search_sha256=digest(folder / 'hyperparameter_search.csv')))
    return dict(source_results=str(results), source_config_sha256=digest(results / 'config.json'),
                source_plan_sha256=digest(results / 'splits/plan.json'), n_targets=1000,
                ranks=ranks, protocol='random_holdout', partitions=partitions, choices=choices,
                selection_policy='Fixed rank grid from original config; ridge chosen per rank/model/split using saved validation MSE only. No test-based K selection.',
                original_checkpoints_preserved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/perturbseq_protocols_pca32_1000')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = args.results.resolve()
    output = (args.output or results / 'program_complexity').resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan = freeze_plan(results, output)
    plan_path = output / 'predefined_plan.json'
    if plan_path.exists():
        require(json.loads(plan_path.read_text()) == plan, 'Existing sweep plan differs. Choose a fresh output directory.')
    else:
        write_json(plan_path, plan)
    complete_path = output / 'complete.json'
    if complete_path.exists():
        completed = json.loads(complete_path.read_text())
        require(completed['plan_sha256'] == digest(plan_path), 'Completed sweep uses a different plan.')
        required = [output / name for name in ('metrics.csv', 'per_target_mse.csv', 'selection_provenance.csv')]
        for partition in plan['partitions']:
            required += [output / partition['run_id'] / name for name in ('fixed_rank_predictions.h5ad', 'partition.json')]
            required += [output / partition['run_id'] / f'{model}_K{rank:02d}.npz'
                         for model in ('B', 'D') for rank in plan['ranks']]
        if all(path.is_file() for path in required):
            print(f'Complete matching rank sweep already exists at {output}; no fitting required.', flush=True)
            return
    # All choices above are frozen before loading response matrices for evaluation.
    embeddings = ad.read_h5ad(results / 'pool/gene_embeddings.h5ad')
    profiles = ad.read_h5ad(results / 'pool/target_condition_lfc.h5ad')
    conditions = profiles.obs.culture_condition.astype(str).to_numpy()
    weights = profiles.obs.profile_weight.to_numpy(float)
    y = dense(profiles.X)
    rows, target_rows, provenance = [], [], []
    total_reused, total_fitted = 0, 0
    for partition in plan['partitions']:
        run_id = partition['run_id']
        original = results / 'runs' / run_id
        destination = output / run_id
        destination.mkdir(exist_ok=True)
        pca = EmbeddingPCA.load(original / 'embedding_pca.npz')
        x = pca.transform(embeddings.X)[embeddings.obs_names.get_indexer(profiles.obs.target_contrast)]
        masks = {split: profiles.obs.target_contrast.isin(partition[f'{split}_ids']).to_numpy()
                 for split in ('train', 'validation', 'test')}
        train, val, test = masks['train'], masks['validation'], masks['test']
        require(np.sum(train) == 3 * len(partition['train_ids']), 'Missing training conditions.')
        require(np.sum(test) == 3 * len(partition['test_ids']), 'Missing test conditions.')
        base_metrics = pd.read_csv(original / 'metrics.csv')
        validation_obs = profiles.obs.loc[val | test].copy()
        validation_obs['split'] = np.where(validation_obs.target_contrast.isin(partition['validation_ids']),
                                           'validation', 'test')
        predictions = ad.AnnData(X=y[val | test].copy(), obs=validation_obs, var=profiles.var.copy())
        for name in ('B', 'D'):
            choices = [c for c in plan['choices'] if c['run_id'] == run_id and c['model'] == name]
            original_model = LinearResponseModel.load(original / 'models' / f'{name}.npz')
            family, candidate_cache = None, {}
            for choice in choices:
                require(digest(original / 'embedding_pca.npz') == choice['pca_sha256'], 'Saved PCA changed.')
                require(digest(original / 'hyperparameter_search.csv') == choice['validation_search_sha256'], 'Validation search changed.')
                rank, strength = choice['rank'], choice['ridge_strength']
                existing = destination / f'{name}_K{rank:02d}.npz'
                if existing.exists():
                    model, origin = LinearResponseModel.load(existing), 'reused_fixed_rank_checkpoint'
                    require(model.rank == rank and model.ridge_strength == strength, 'Existing fixed-rank checkpoint differs from plan.')
                    total_reused += 1
                elif original_model.rank == rank and original_model.ridge_strength == strength:
                    model, origin = original_model, 'reused_original_selected_checkpoint'
                    total_reused += 1
                else:
                    if family is None:
                        family = RidgeFamily(x[train], y[train], conditions[train], weights[train], name == 'D')
                    if strength not in candidate_cache:
                        required_ranks = [c['rank'] for c in choices if c['ridge_strength'] == strength
                                          and not (original_model.rank == c['rank'] and original_model.ridge_strength == strength)]
                        candidate_cache[strength] = {m.rank: m for m in family.fit_candidates(strength, required_ranks) if m.name == name}
                    model, origin = candidate_cache[strength][rank], 'missing_fixed_rank_checkpoint_fitted_on_training_only'
                    total_fitted += 1
                validation_prediction = model.predict(x[val], conditions[val])
                validation_mse = regression_metrics(y[val], validation_prediction, weights[val])['mse']
                require(np.isclose(validation_mse, choice['saved_validation_mse'], atol=2e-12, rtol=2e-10),
                        f'{run_id}/{name}/K={rank}: regenerated validation score differs from the original search.')
                model.save(destination / f'{name}_K{rank:02d}.npz')
                predicted = model.predict(x[val | test], conditions[val | test])
                predictions.layers[f'{name}_K{rank:02d}'] = predicted.astype(np.float32)
                for split, split_mask in (('validation', val), ('test', test)):
                    predicted_split = model.predict(x[split_mask], conditions[split_mask])
                    metric = regression_metrics(y[split_mask], predicted_split, weights[split_mask])
                    rows.append(dict(run_id=run_id, protocol='random_holdout', repeat=partition['repeat'], seed=partition['seed'],
                                     model=name, rank=rank, ridge_strength=strength, split=split, condition='All',
                                     training_size=len(partition['train_ids']), validation_size=len(partition['validation_ids']),
                                     test_size=len(partition['test_ids']), input_dimension=pca.components.shape[0],
                                     checkpoint_origin=origin, **metric))
                    if split == 'test':
                        mse = np.mean((y[test] - predicted_split) ** 2, axis=1)
                        obs = profiles.obs.loc[test].copy()
                        obs['mse'] = mse
                        for target, group in obs.groupby('target_contrast', observed=True):
                            target_rows.append(dict(run_id=run_id, model=name, rank=rank, target_contrast=target,
                                                    mse=float(np.average(group.mse, weights=group.profile_weight))))
                provenance.append(choice | dict(checkpoint_origin=origin, reproduced_validation_mse=validation_mse))
        # A/C references use the original validation-selected checkpoints and saved test scores.
        for name in ('A', 'C'):
            model = LinearResponseModel.load(original / 'models' / f'{name}.npz')
            metric = regression_metrics(y[test], model.predict(x[test], conditions[test]), weights[test])
            saved_rmse = base_metrics.loc[base_metrics.model.eq(name) & base_metrics.split.eq('test') & base_metrics.condition.eq('All'), 'rmse'].item()
            require(np.isclose(metric['rmse'], saved_rmse, atol=2e-12, rtol=2e-10), 'Direct reference mismatch.')
            rows.append(dict(run_id=run_id, protocol='random_holdout', repeat=partition['repeat'], seed=partition['seed'],
                             model=name, rank=None, ridge_strength=model.ridge_strength, split='test', condition='All',
                             training_size=len(partition['train_ids']), validation_size=len(partition['validation_ids']),
                             test_size=len(partition['test_ids']), input_dimension=pca.components.shape[0],
                             checkpoint_origin='reused_original_direct_reference', **metric))
        predictions.uns['predefined_plan_sha256'] = digest(plan_path)
        predictions.uns['outcome_description'] = 'X: observed LFC profiles; layers: fixed-rank B/D predictions; no new PCA fit'
        predictions.write_h5ad(destination / 'fixed_rank_predictions.h5ad', compression='gzip')
        write_json(destination / 'partition.json', partition)
        print(f'Completed fixed-rank evaluation: {run_id}', flush=True)
    pd.DataFrame(rows).to_csv(output / 'metrics.csv', index=False)
    pd.DataFrame(target_rows).to_csv(output / 'per_target_mse.csv', index=False)
    pd.DataFrame(provenance).to_csv(output / 'selection_provenance.csv', index=False)
    write_json(output / 'complete.json', dict(plan_sha256=digest(plan_path), n_splits=5, ranks=plan['ranks'],
               reused_low_rank_checkpoints=total_reused, fitted_missing_low_rank_checkpoints=total_fitted,
               source_config_sha256=plan['source_config_sha256'], no_test_based_selection=True,
               all_regenerated_validation_scores_match_saved_search=True, original_results_unchanged=True))
    print(f'Rank sweep complete: {total_reused} checkpoints reused; {total_fitted} missing fixed-rank checkpoints fitted.', flush=True)


if __name__ == '__main__':
    main()
