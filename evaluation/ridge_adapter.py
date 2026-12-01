from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.data_utils import load_benchmark
from evaluation.metrics import evaluate_context_effects, evaluate_lfc, validate_prediction_ids


def pca_train_only(train: np.ndarray, other: np.ndarray, n_components: int):
    """Exact compact PCA through training-sample Gram eigendecomposition.

    Transform = training-feature z-scoring, PC projection, training-PC z-scoring.
    Identical training transform applied to held-out target embeddings.
    """
    tr = np.asarray(train, dtype=np.float64)
    ot = np.asarray(other, dtype=np.float64)
    if tr.ndim != 2 or ot.ndim != 2 or tr.shape[1] != ot.shape[1]:
        raise ValueError('Embedding dimensions do not match')
    if not (np.isfinite(tr).all() and np.isfinite(ot).all()):
        raise ValueError('Embeddings must be finite')
    n, _ = tr.shape
    if not (1 <= n_components < n):
        raise ValueError('n_components must be between 1 and n_train - 1')
    mean = tr.mean(axis=0)
    sd = tr.std(axis=0) + 1e-8  # matches Ajay's preprocessing
    z = (tr - mean) / sd
    z_other = (ot - mean) / sd
    gram = z @ z.T
    eigval, eigenvec = np.linalg.eigh(gram)
    order = np.argsort(eigval)[::-1][:n_components]
    vals = eigval[order]
    if (vals <= 1e-12).any():
        raise ValueError('Insufficient embedding rank for selected components')
    components = (eigenvec[:, order].T @ z) / np.sqrt(vals)[:, None]
    proj_tr = z @ components.T
    proj_other = z_other @ components.T
    pc_sd = proj_tr.std(axis=0)
    if np.any(pc_sd <= 1e-12):
        raise ValueError('Degenerate PC variance')
    return proj_tr / pc_sd, proj_other / pc_sd


def _weights(y_se, target_ids, gene_ids, se_floor=0.05):
    """Follow Ajay: inverse-SE weights, excluding perturbed target's own readout."""
    w = 1 / np.maximum(y_se, se_floor) ** 2
    own = np.asarray(target_ids)[:, None] == np.asarray(gene_ids)[None, :]
    w = np.where(own[:, None, :], 0.0, w)
    return w


def choose_alpha_nested(train, alphas, *, n_components=32, folds=5, seed=0):
    """Select regularization by target-level CV, refitting all PCA steps per fold."""
    from scripts.embedding_ridge import fit, predict

    p = len(train.target_ids)
    if not 2 <= folds <= p:
        raise ValueError('folds must be >=2 and <= n_train')
    if not alphas or any(not np.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError('alphas must be a nonempty list of positive finite values')
    rng = np.random.default_rng(seed)
    fold_label = np.empty(p, dtype=int)
    fold_label[rng.permutation(p)] = np.arange(p) % folds
    w = _weights(train.se, train.target_ids, train.gene_ids)
    errors = np.zeros(len(alphas), dtype=float)
    denom = 0.
    for f in range(folds):
        is_va = fold_label == f
        Etr, Eva = pca_train_only(train.target_embeddings[~is_va],
                                   train.target_embeddings[is_va], n_components)
        denom += w[is_va].sum()
        for k, alpha in enumerate(alphas):
            mu, theta = fit(Etr, train.y[~is_va], alpha)
            pred = predict(mu, theta, Eva)
            errors[k] += np.sum(w[is_va] * (train.y[is_va] - pred) ** 2)
    scores = errors / denom
    return float(alphas[int(np.argmin(scores))]), scores.tolist()


def run_ridge(train, validation, *, n_components=32, folds=5, seed=0,
              alphas=(1., 10., 100., 1000., 10000., 100000., 1000000.)):
    """Return matched validation predictions, metrics, and train-only CV diagnostics."""
    from scripts.embedding_ridge import fit, predict

    if train.split != 'train' or validation.split != 'validation':
        raise ValueError('Only train -> validation evaluation is allowed')
    if train.gene_ids != validation.gene_ids or train.conditions != validation.conditions:
        raise ValueError('Train and validation gene/condition IDs differ')
    if set(train.target_ids) & set(validation.target_ids):
        raise ValueError('Train and validation target sets overlap')
    alpha, cv_scores = choose_alpha_nested(train, list(alphas),
                          n_components=n_components, folds=folds, seed=seed)
    Etr, Eva = pca_train_only(train.target_embeddings, validation.target_embeddings, n_components)
    mu, theta = fit(Etr, train.y, alpha)
    predictions = {
        'embedding_ridge': predict(mu, theta, Eva),
        'mean_baseline': np.broadcast_to(train.y.mean(axis=0), validation.y.shape).copy(),
        'zero_baseline': np.zeros_like(validation.y),
    }
    summary=[]
    for name, yh in predictions.items():
        validate_prediction_ids(validation.target_ids, validation.conditions, validation.gene_ids, validation)
        overall = evaluate_lfc(validation.y, yh, se=validation.se)
        contrasts = evaluate_context_effects(validation.y, yh, conditions=validation.conditions)
        summary.append(dict(model=name, contrast='overall', **overall))
        for contrast, metrics in contrasts.items():
            summary.append(dict(model=name, contrast=contrast, **metrics))
    metadata = {
        'experiment': 'heldout-target validation', 'source_model': 'scripts/embedding_ridge.py',
        'preprocessing': 'exact training-only PCA, re-fitted within every inner CV fold',
        'training_targets': len(train.target_ids), 'validation_targets': len(validation.target_ids),
        'response_genes': len(train.gene_ids), 'conditions': list(train.conditions),
        'n_components': n_components, 'folds': folds, 'seed': seed,
        'alpha_grid': list(alphas), 'alpha_chosen': alpha, 'cv_weighted_mse': cv_scores,
        'selected_using': 'training targets only',
        'test_labels_accessed': False,
    }
    return predictions, pd.DataFrame(summary), metadata


def main(argv=None):
    parser=argparse.ArgumentParser(description='Evaluate Ajay embedding ridge on the frozen held-out-target validation set')
    parser.add_argument('--data-dir', type=Path, default=Path('notebooks/benchmark_selection'))
    parser.add_argument('--out-dir', type=Path, default=Path('results/evaluation/ridge'))
    parser.add_argument('--d', type=int, default=32)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    args=parser.parse_args(argv)
    tr=load_benchmark(args.data_dir,split='train')
    va=load_benchmark(args.data_dir,split='validation')
    preds, metrics, meta=run_ridge(tr,va,n_components=args.d,folds=args.folds,seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir/'validation_predictions.npz',
        **preds, target_ids=np.asarray(va.target_ids),
        gene_ids=np.asarray(va.gene_ids), conditions=np.asarray(va.conditions))
    metrics.to_csv(args.out_dir/'validation_metrics.csv',index=False)
    per_target = []
    for name, yh in preds.items():
        for i, target in enumerate(va.target_ids):
            record = {'model': name, 'target_id': target,
                      'lfc_rmse': float(np.sqrt(np.mean((va.y[i] - yh[i])**2)))}
            rest = va.conditions.index('Rest')
            for cond in ('Stim8hr', 'Stim48hr'):
                j = va.conditions.index(cond)
                true_delta = va.y[i,j] - va.y[i,rest]
                pred_delta = yh[i,j] - yh[i,rest]
                record['delta_rmse_' + cond] = float(np.sqrt(np.mean((true_delta-pred_delta)**2)))
            per_target.append(record)
    pd.DataFrame(per_target).to_csv(args.out_dir/'per_target_metrics.csv', index=False)
    (args.out_dir/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Selected alpha:',meta['alpha_chosen'])
    print(metrics[['model','contrast','rmse','weighted_rmse','delta_rmse','pearson_pooled','delta_pearson_pooled']].to_string(index=False))
    print('Saved:',args.out_dir)


if __name__ == '__main__':
    main()
