#!/usr/bin/env python3
"""Stratify saved model performance without fitting models or opening test responses."""

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from perturbseq_models import LinearResponseModel, dense, stratified_regression_metrics


ROOT = Path(__file__).resolve().parents[1]
STRATIFICATIONS = {
    "leiden_cluster": ["leiden_cluster"],
    "go_bp_slim_term_count_bin": ["go_bp_slim_term_count_bin"],
    "leiden_cluster_and_go_bp_slim_term_count_bin": ["leiden_cluster", "go_bp_slim_term_count_bin"],
}


def generate_stratified_reports(results_dir, data_dir=None):
    results_dir = Path(results_dir)
    manifest = json.loads((results_dir / "run_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("The fitted model run must be complete before computing stratified metrics.")
    data_dir = Path(data_dir) if data_dir is not None else Path(manifest["sources"]["pseudobulk"]["path"]).parent
    dimensions = manifest["input_dimension"]
    pca_inputs = ad.read_h5ad(results_dir / f"target_embeddings_pca{dimensions}.h5ad")
    profiles = ad.read_h5ad(results_dir / "target_condition_lfc_train_validation.h5ad")
    replicates = ad.read_h5ad(results_dir / "replicate_lfc_train_validation.h5ad")
    if set(profiles.obs["split"].astype(str)) - {"train", "validation"} or set(replicates.obs["split"].astype(str)) - {"train", "validation"}:
        raise ValueError("This evaluator accepts only training and validation response files.")
    cluster_source = data_dir / "all_gene_leiden_clusters.csv"
    if cluster_source.exists():
        cluster_labels = pd.read_csv(cluster_source, dtype={"leiden_cluster": str})["leiden_cluster"].dropna().unique()
    else:
        cluster_labels = pca_inputs.obs["leiden_cluster"].astype(str).unique()
    cluster_labels = sorted(set(cluster_labels) | set(profiles.obs["leiden_cluster"].astype(str)),
                            key=lambda value: (0, int(value)) if value.isdigit() else (1, value))
    bin_labels = sorted(set(pca_inputs.obs["go_bp_slim_term_count_bin"].astype("string").fillna("<missing>")))
    domains = {"leiden_cluster": cluster_labels, "go_bp_slim_term_count_bin": bin_labels}
    for column in domains:
        if profiles.obs[column].isna().any() or replicates.obs[column].isna().any():
            if "<missing>" not in domains[column]:
                domains[column].append("<missing>")
    positions_by_id = pd.Series(np.arange(pca_inputs.n_obs), index=pca_inputs.obs["target_contrast"].astype(str))
    training_profiles = profiles.obs["split"].eq("train").to_numpy()
    training_weights = profiles.obs.loc[training_profiles, "profile_weight"].to_numpy(float)
    training_response = dense(profiles.X)[training_profiles]
    training_mean = np.average(training_response, axis=0, weights=training_weights)
    training_conditions = profiles.obs.loc[training_profiles, "culture_condition"].astype(str).to_numpy()
    mean_by_condition = {condition: np.average(training_response[training_conditions == condition], axis=0,
                                              weights=training_weights[training_conditions == condition])
                         for condition in sorted(set(training_conditions))}
    all_rows = []
    for level, data, weight_column in (("profile", profiles, "profile_weight"), ("replicate", replicates, "replicate_weight")):
        inputs = dense(pca_inputs.X)[data.obs["target_contrast"].astype(str).map(positions_by_id).to_numpy()]
        conditions = data.obs["culture_condition"].astype(str).to_numpy()
        observed = dense(data.X)
        weights = data.obs[weight_column].to_numpy(float)
        names = list(manifest["selected_models"]) + ["zero_response", "training_mean", "training_condition_mean"]
        for name in names:
            if name in manifest["selected_models"]:
                model = LinearResponseModel.load(results_dir / manifest["selected_models"][name]["file"])
                predicted = model.predict(inputs, conditions)
            elif name == "zero_response":
                predicted = np.zeros_like(observed)
            elif name == "training_mean":
                predicted = np.broadcast_to(training_mean, observed.shape)
            else:
                predicted = np.stack([mean_by_condition[condition] for condition in conditions])
            for split in ("train", "validation"):
                mask = data.obs["split"].eq(split).to_numpy()
                for stratification, columns in STRATIFICATIONS.items():
                    result = stratified_regression_metrics(observed[mask], predicted[mask], data.obs.loc[mask],
                                                           columns, weights[mask], domains)
                    result["model"], result["split"], result["level"] = name, split, level
                    result["stratification"] = stratification
                    all_rows.append(result)
            print(f"Stratified {name}: {level} responses", flush=True)
    table = pd.concat(all_rows, ignore_index=True)
    group_keys = ["split", "level", "stratification", "leiden_cluster", "go_bp_slim_term_count_bin"]
    baseline = table[table["model"].eq("training_condition_mean")][group_keys + ["mse"]].rename(columns={"mse": "condition_mean_baseline_mse"})
    table = table.merge(baseline, on=group_keys, how="left", validate="many_to_one")
    denominator = table["condition_mean_baseline_mse"]
    table["mse_skill_vs_condition_mean"] = np.where(denominator.gt(0), 1 - table["mse"] / denominator, np.nan)
    table.to_csv(results_dir / "stratified_metrics.csv", index=False)
    for name in STRATIFICATIONS:
        table[table["stratification"].eq(name)].to_csv(results_dir / f"metrics_by_{name}.csv", index=False)
    coverage_columns = group_keys + ["n_targets", "n_observations", "n_target_conditions", "n_replicates", "weight_sum", "small_stratum"]
    coverage = table.loc[table["model"].eq("A"), coverage_columns].copy()
    coverage.to_csv(results_dir / "stratum_coverage.csv", index=False)
    metadata = {
        "models_refitted": False, "pca_refitted": False, "test_responses_opened": False,
        "splits": ["train", "validation"], "levels": ["profile", "replicate"],
        "stratifications": STRATIFICATIONS, "domains": domains,
        "bins": "reuse existing go_bp_slim_term_count_bin labels; no new boundaries are fitted",
        "weights": "existing profile/replicate weights normalized within each stratum; equal target weights retained",
        "empty_strata": "zero counts and undefined (NaN) metrics, never fabricated zero error",
        "small_stratum": "fewer than five unique targets; target counts are reported for interpretation",
        "baselines": "zero response; training-only global mean; training-only condition means",
        "skill": "1 - stratum MSE / training-condition-mean baseline stratum MSE",
        "independent_sample_unit": "perturbation target; gene entries and donor/guide replicates are not independent held-out targets",
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_module_sha256": hashlib.sha256(Path(__file__).with_name("perturbseq_models.py").read_bytes()).hexdigest(),
    }
    (results_dir / "stratified_metrics_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {len(table)} metric rows to {results_dir / 'stratified_metrics.csv'}", flush=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/pseudobulk_pca32")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    generate_stratified_reports(args.results_dir, args.data_dir)


if __name__ == "__main__":
    main()
