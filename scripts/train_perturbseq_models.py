#!/usr/bin/env python3
"""Train the four factorial models on donor-matched pseudobulk log-fold changes."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import anndata as ad
import numpy as np
import pandas as pd

from perturbseq_models import (
    CONDITIONS, MODEL_NAMES, EmbeddingPCA, LinearResponseModel, RidgeFamily,
    aggregate_profiles, dense, load_embeddings, prepare_pseudobulk, regression_metrics,
)


ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(Path(path).resolve()), "sha256": digest.hexdigest()}


def atomic_json(path, value):
    temporary = Path(path).with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "notebooks/project_data")
    parser.add_argument("--pseudobulk", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/pseudobulk_pca32")
    parser.add_argument("--pca-components", type=int, default=32)
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--ridge-strengths", type=float, nargs="+", default=[0.0001, 0.001, 0.01, 0.1, 1, 10, 100])
    parser.add_argument("--cpm-scale", type=float, default=1e6)
    parser.add_argument("--cpm-pseudocount", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.pca_components < 1 or any(rank < 1 or rank > args.pca_components for rank in args.ranks):
        parser.error("Response ranks must be positive and no larger than the PCA input dimension.")
    output = args.output_dir
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        parser.error(f"Output already contains files: {output}; choose a new directory or use --overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(exist_ok=True)
    pseudobulk_path = args.pseudobulk or args.data_dir / "GWCD4i.pseudobulk_benchmark_subset.h5ad"
    embeddings_path = args.embeddings or args.data_dir / "gene_embeddings.h5ad"
    splits_path = args.data_dir / "splits.csv"
    started = time.monotonic()
    manifest = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {"pseudobulk": fingerprint(pseudobulk_path), "embeddings": fingerprint(embeddings_path),
                    "splits": fingerprint(splits_path)},
        "code": {"models": fingerprint(Path(__file__).with_name("perturbseq_models.py")),
                 "training": fingerprint(__file__)},
        "input_pca_components": args.pca_components, "pca_fit_split": "train only; unique perturbation targets",
        "pca_whiten": False, "response_rank_grid": sorted(set(args.ranks)),
        "ridge_strength_grid": sorted(set(args.ridge_strengths)),
        "ridge_objective": "normalized weighted squared error + alpha * mean(diag(X_centered.T W X_centered)) * squared coefficient Frobenius norm",
        "selection": "lowest validation target-condition macro MSE separately for each of A/B/C/D",
        "refit_train_plus_validation": False,
        "heldout_test_responses_opened": False,
        "response_source": "pseudobulk raw counts; no published DE response matrices used",
        "cpm_scale": args.cpm_scale, "cpm_pseudocount": args.cpm_pseudocount,
        "factorial_models": {"A": "mu + W e", "B": "mu + V U e",
                             "C": "mu_c + W_c e", "D": "mu_c + V U_c e; V shared across all conditions"},
    }
    atomic_json(output / "run_manifest.json", manifest)
    embeddings = load_embeddings(embeddings_path, splits_path)
    pca = EmbeddingPCA.fit(embeddings, args.pca_components)
    pca.save(output / "embedding_pca.npz")
    scores = pca.transform(embeddings.X)
    embedding_positions = pd.Series(np.arange(embeddings.n_obs), index=embeddings.obs_names)
    pca_adata = ad.AnnData(X=scores, obs=embeddings.obs.copy(),
                          var=pd.DataFrame(index=[f"PC{i + 1}" for i in range(args.pca_components)]))
    pca_adata.uns["fit_split"] = "train only"
    pca_adata.uns["explained_variance_ratio"] = pca.explained_variance_ratio
    pca_adata.write_h5ad(output / f"target_embeddings_pca{args.pca_components}.h5ad", compression="gzip")
    print(f"PCA: {len(pca.train_target_ids)} training targets, {embeddings.n_vars} -> {args.pca_components} inputs; "
          f"explained variance {pca.explained_variance_ratio.sum():.3%}", flush=True)
    replicates = prepare_pseudobulk(pseudobulk_path, embeddings, cpm_scale=args.cpm_scale,
                                   cpm_pseudocount=args.cpm_pseudocount)
    profiles = aggregate_profiles(replicates, embeddings)
    for split in ("train", "validation"):
        expected_targets = set(embeddings.obs.loc[embeddings.obs["split"].eq(split), "target_contrast"])
        represented_targets = set(profiles.obs.loc[profiles.obs["split"].eq(split), "target_contrast"])
        if represented_targets != expected_targets:
            raise ValueError(f"Pseudobulk targets do not match the saved {split} partition.")
    if not profiles.obs.groupby("target_contrast")["culture_condition"].nunique().eq(len(CONDITIONS)).all():
        raise ValueError("A benchmark target is missing a stimulation condition.")
    replicates.write_h5ad(output / "replicate_lfc_train_validation.h5ad", compression="gzip")
    profiles.write_h5ad(output / "target_condition_lfc_train_validation.h5ad", compression="gzip")
    x = scores[profiles.obs["target_contrast"].map(embedding_positions).to_numpy()]
    y = dense(profiles.X)
    conditions = profiles.obs["culture_condition"].astype(str).to_numpy()
    weights = profiles.obs["profile_weight"].to_numpy(float)
    train = profiles.obs["split"].eq("train").to_numpy()
    validation = profiles.obs["split"].eq("validation").to_numpy()
    print(f"Responses: {replicates.n_obs} donor/guide replicates -> {profiles.n_obs} target-condition profiles, "
          f"{profiles.n_vars} response genes; train={train.sum()}, validation={validation.sum()}", flush=True)
    best_models, best_scores, trials = {}, {}, []
    for condition_dependent in (False, True):
        family = RidgeFamily(x[train], y[train], conditions[train], weights[train], condition_dependent)
        for strength in sorted(set(args.ridge_strengths)):
            for model in family.fit_candidates(strength, sorted(set(args.ranks))):
                predicted = model.predict(x[validation], conditions[validation])
                validation_metrics = regression_metrics(y[validation], predicted, weights[validation])
                row = {"model": model.name, "description": MODEL_NAMES[model.name],
                       "ridge_strength": model.ridge_strength, "effective_penalty": model.effective_penalty,
                       "response_rank": model.rank, "parameter_count": model.parameter_count,
                       **{f"validation_{key}": value for key, value in validation_metrics.items()}}
                trials.append(row)
                score = validation_metrics["mse"]
                replace = model.name not in best_scores or score < best_scores[model.name] - 1e-12
                if not replace and np.isclose(score, best_scores[model.name], rtol=1e-10, atol=1e-12):
                    replace = model.parameter_count < best_models[model.name].parameter_count
                if replace:
                    best_scores[model.name], best_models[model.name] = score, model
            pd.DataFrame(trials).to_csv(output / "hyperparameter_search.csv", index=False)
            print(f"Completed {'C/D' if condition_dependent else 'A/B'} ridge strength {strength:g}", flush=True)
    metrics, condition_metrics, target_metrics, donor_metrics, replicate_metrics = [], [], [], [], []
    validation_profiles = profiles[validation].copy()
    replicate_validation = replicates.obs["split"].eq("validation").to_numpy()
    validation_replicates = replicates[replicate_validation].copy()
    # These matrices store observed LFC in X; named layers contain model predictions.
    validation_replicates.layers.clear()
    all_replicate_x = scores[replicates.obs["target_contrast"].map(embedding_positions).to_numpy()]
    all_replicate_conditions = replicates.obs["culture_condition"].astype(str).to_numpy()
    selected = {}
    for name in MODEL_NAMES:
        model = best_models[name]
        model_path = output / "models" / f"{name}_{MODEL_NAMES[name]}.npz"
        model.save(model_path)
        # Verify that serialized models give the same predictions before reporting them.
        restored = LinearResponseModel.load(model_path)
        prediction = restored.predict(x, conditions)
        np.testing.assert_allclose(prediction, model.predict(x, conditions), rtol=1e-11, atol=1e-11)
        for split, mask in (("train", train), ("validation", validation)):
            metrics.append({"model": name, "split": split, "response_rank": model.rank,
                            "ridge_strength": model.ridge_strength, "parameter_count": model.parameter_count,
                            **regression_metrics(y[mask], prediction[mask], weights[mask])})
            for condition in CONDITIONS:
                subset = mask & (conditions == condition)
                condition_metrics.append({"model": name, "split": split, "condition": condition,
                                          **regression_metrics(y[subset], prediction[subset], weights[subset])})
        for target, positions in profiles.obs.loc[validation].groupby("target_contrast", observed=True).indices.items():
            truth = y[validation][positions]
            target_metrics.append({"model": name, "target_contrast": target,
                                   **regression_metrics(truth, prediction[validation][positions])})
        replicate_prediction = restored.predict(all_replicate_x, all_replicate_conditions)
        for split in ("train", "validation"):
            mask = replicates.obs["split"].eq(split).to_numpy()
            replicate_metrics.append({"model": name, "split": split,
                                      **regression_metrics(replicates.X[mask], replicate_prediction[mask],
                                                           replicates.obs.loc[mask, "replicate_weight"].to_numpy())})
            for donor in sorted(replicates.obs["donor_id"].unique()):
                subset = mask & replicates.obs["donor_id"].eq(donor).to_numpy()
                if subset.any():
                    donor_metrics.append({"model": name, "split": split, "donor_id": str(donor),
                                          **regression_metrics(replicates.X[subset], replicate_prediction[subset],
                                                               replicates.obs.loc[subset, "replicate_weight"].to_numpy())})
        validation_profiles.layers[name] = prediction[validation].astype(np.float32)
        validation_replicates.layers[name] = replicate_prediction[replicate_validation].astype(np.float32)
        selected[name] = {"description": MODEL_NAMES[name], "ridge_strength": model.ridge_strength,
                          "effective_penalty": model.effective_penalty, "response_rank": model.rank,
                          "parameter_count": model.parameter_count, "validation_mse": best_scores[name],
                          "file": str(model_path.relative_to(output))}
        print(f"Selected {name}: ridge={model.ridge_strength:g}, response rank={model.rank}, "
              f"validation RMSE={np.sqrt(best_scores[name]):.6f}", flush=True)
    training_mean = np.average(y[train], axis=0, weights=weights[train])
    mean_by_condition = {condition: np.average(y[train & (conditions == condition)], axis=0,
                                              weights=weights[train & (conditions == condition)]) for condition in CONDITIONS}
    for split, mask in (("train", train), ("validation", validation)):
        baseline_predictions = {
            "zero_response": np.zeros_like(y[mask]),
            "training_mean": np.broadcast_to(training_mean, y[mask].shape),
            "training_condition_mean": np.stack([mean_by_condition[condition] for condition in conditions[mask]]),
        }
        for name, prediction in baseline_predictions.items():
            metrics.append({"model": name, "split": split,
                            **regression_metrics(y[mask], prediction, weights[mask])})
    validation_profiles.uns["matrix_semantics"] = "X = donor-balanced observed LFC; layers A/B/C/D = predictions"
    validation_replicates.uns["matrix_semantics"] = "X = observed replicate LFC; layers A/B/C/D = predictions"
    validation_profiles.write_h5ad(output / "validation_profile_predictions.h5ad", compression="gzip")
    validation_replicates.write_h5ad(output / "validation_replicate_predictions.h5ad", compression="gzip")
    for filename, rows in (("metrics.csv", metrics), ("condition_metrics.csv", condition_metrics),
                           ("validation_target_metrics.csv", target_metrics), ("donor_metrics.csv", donor_metrics),
                           ("replicate_metrics.csv", replicate_metrics)):
        pd.DataFrame(rows).to_csv(output / filename, index=False)
    manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=time.monotonic() - started, selected_models=selected,
                    target_counts=profiles.obs.groupby("split", observed=True)["target_contrast"].nunique().astype(int).to_dict(),
                    replicate_counts=replicates.obs["split"].value_counts().astype(int).to_dict(),
                    input_dimension=args.pca_components, response_gene_count=profiles.n_vars,
                    conditions=list(CONDITIONS), donors=sorted(replicates.obs["donor_id"].unique().tolist()),
                    pca_explained_variance_ratio_sum=float(pca.explained_variance_ratio.sum()))
    atomic_json(output / "run_manifest.json", manifest)
    if {"leiden_cluster", "go_bp_slim_term_count_bin"}.issubset(profiles.obs.columns):
        from evaluate_perturbseq_strata import generate_stratified_reports
        generate_stratified_reports(output, args.data_dir)
    print("\nValidation metrics (used for hyperparameter selection, not final held-out test scores):", flush=True)
    print(pd.DataFrame(metrics).query("split == 'validation'")[["model", "rmse", "mae", "mean_profile_pearson"]].to_string(index=False), flush=True)
    print(f"\nSaved models, PCA, responses, and validation predictions to {output}", flush=True)


if __name__ == "__main__":
    main()
