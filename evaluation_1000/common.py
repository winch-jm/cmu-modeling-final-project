"""Data loading and checks for the saved 1,000-target Perturb-seq runs."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ("Rest", "Stim8hr", "Stim48hr")
MODELS = ("A", "B", "C", "D")
BASELINE = "training_condition_mean"


def weighted_mse(truth, prediction, weights):
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if truth.ndim != 2 or prediction.shape != truth.shape or weights.shape != (len(truth),):
        raise ValueError("Incompatible truth, prediction, or weight shapes")
    if len(weights) == 0 or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Weights must be finite and positive")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Non-finite response or prediction")
    return float(np.average(np.mean((truth - prediction) ** 2, axis=1), weights=weights))


def skill(truth, prediction, weights):
    """MSE skill relative to predicting zero in these centered coordinates."""
    base = weighted_mse(truth, np.zeros_like(truth), weights)
    model = weighted_mse(truth, prediction, weights)
    return (float(1 - model / base) if base > 0 else float("nan"), base, model)


def interaction_indices(targets, conditions, stim):
    mapping = {}
    for i, (target, condition) in enumerate(zip(targets, conditions)):
        if (target, condition) in mapping:
            raise ValueError(f"Repeated target/condition: {(target, condition)}")
        mapping[(target, condition)] = i
    unique_targets = sorted(set(targets))
    if len(mapping) != len(unique_targets) * len(CONDITIONS):
        raise ValueError("Every test target must have exactly three conditions")
    if any((t, c) not in mapping for t in unique_targets for c in CONDITIONS):
        raise ValueError("Missing target/condition combination")
    return (np.array([mapping[(t, stim)] for t in unique_targets]),
            np.array([mapping[(t, "Rest")] for t in unique_targets]))


def train_condition_means(train_y, train_obs):
    train_y = np.asarray(train_y, dtype=np.float64)
    conditions = train_obs["culture_condition"].astype(str).to_numpy()
    weights = train_obs["profile_weight"].to_numpy(float)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Bad training weights")
    means = {}
    counts = []
    for condition in CONDITIONS:
        selected = conditions == condition
        counts.append(int(selected.sum()))
        if not selected.any():
            raise ValueError("Missing training condition: " + condition)
        means[condition] = np.average(train_y[selected], axis=0, weights=weights[selected])
    if len(set(counts)) != 1:
        raise ValueError("Uneven training condition counts")
    return means


@dataclass
class RunData:
    run_id: str
    protocol: str
    training_size: int
    parent_run_id: str | None
    target: np.ndarray
    condition: np.ndarray
    weights: np.ndarray
    observed: np.ndarray
    means: np.ndarray
    predictions: dict
    reported_metrics: pd.DataFrame
    selected_models: dict
    training_ids: set
    test_ids: set
    response_genes: list


def load_run(root: Path, run_id: str, pool):
    folder = root / "runs" / run_id
    with (folder / "complete.json").open() as f:
        meta = json.load(f)
    if meta["run_id"] != run_id:
        raise ValueError("Run ID does not match complete.json")
    part = meta["partition"]
    partitions = {s: list(part[k]) for s, k in (("train", "train_ids"),
                  ("validation", "validation_ids"), ("test", "test_ids"))}
    for name, ids in partitions.items():
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate {name} target IDs")
    for a, b in (("train", "test"), ("train", "validation"), ("validation", "test")):
        if set(partitions[a]) & set(partitions[b]):
            raise ValueError(f"Overlapping {a}/{b} target IDs")
    if any(len(partitions[s]) != meta[f"{s if s != 'train' else 'training'}_size"]
           for s in ("train", "validation", "test")):
        raise ValueError("Split size mismatch")

    pool_ids = pool.obs["target_contrast"].astype(str)
    train_mask = pool_ids.isin(partitions["train"]).to_numpy()
    if train_mask.sum() != len(partitions["train"]) * len(CONDITIONS):
        raise ValueError("Training profiles missing from pool")
    train_obs = pool.obs.iloc[np.flatnonzero(train_mask)]
    train_y = np.asarray(pool.X[train_mask, :], dtype=np.float64)
    if len(set(zip(train_obs["target_contrast"], train_obs["culture_condition"]))) != len(train_obs):
        raise ValueError("Duplicate training target-condition")
    means = train_condition_means(train_y, train_obs)

    import anndata as ad
    ev = ad.read_h5ad(folder / "evaluation_predictions.h5ad", backed="r")
    try:
        if not pool.var_names.equals(ev.var_names):
            raise ValueError("Response gene order differs between pool and predictions")
        if not pool.obs_names.is_unique or not ev.obs_names.is_unique or not pool.var_names.is_unique:
            raise ValueError("Duplicate observation or gene IDs")
        test_mask = ev.obs["split"].astype(str).to_numpy() == "test"
        obs = ev.obs.iloc[np.flatnonzero(test_mask)]
        target = obs["target_contrast"].astype(str).to_numpy()
        condition = obs["culture_condition"].astype(str).to_numpy()
        weights = obs["profile_weight"].to_numpy(float)
        if len(obs) != len(partitions["test"]) * len(CONDITIONS) or set(target) != set(partitions["test"]):
            raise ValueError("Test targets differ from complete.json")
        interaction_indices(target, condition, "Stim8hr")
        index = pool.obs_names.get_indexer(obs.index)
        if (index < 0).any():
            raise ValueError("Test rows are not present in the pool")
        observed = np.asarray(ev.X[test_mask, :], dtype=np.float64)
        if not np.allclose(np.asarray(pool.X[index, :]), observed, rtol=1e-5, atol=1e-6):
            raise ValueError("Observed response mismatch between pool and predictions")
        pool_weights = pool.obs.iloc[index]["profile_weight"].to_numpy(float)
        if not np.allclose(pool_weights, weights, rtol=1e-8, atol=1e-10):
            raise ValueError("Test profile weights differ from pool")
        if not np.isfinite(observed).all() or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Invalid test observations or weights")
        predictions = {}
        for model in MODELS:
            if model not in ev.layers:
                raise ValueError("Missing prediction layer " + model)
            predictions[model] = np.asarray(ev.layers[model][test_mask, :], dtype=np.float64)
            if not np.isfinite(predictions[model]).all():
                raise ValueError("Invalid prediction values: " + model)
        mu = np.stack([means[c] for c in condition])
    finally:
        ev.file.close()

    with (folder / "selected_models.json").open() as f:
        selected = json.load(f)
    if set(MODELS) - set(selected):
        raise ValueError("Missing model selection metadata")
    return RunData(run_id, meta["protocol"], len(partitions["train"]),
                   meta.get("parent_run_id"), target, condition, weights, observed,
                   mu, predictions, pd.read_csv(folder / "metrics.csv"), selected,
                   set(partitions["train"]), set(partitions["test"]), list(pool.var_names))


def run_names(root, choice):
    if choice == "primary":
        prefixes = ("random_", "cluster_")
    elif choice == "learning":
        prefixes = ("learning_",)
    elif choice == "all":
        prefixes = ("random_", "cluster_", "learning_")
    else:
        return [choice]
    return sorted(p.name for p in (root / "runs").iterdir()
                  if p.is_dir() and p.name.startswith(prefixes)
                  and (p / "complete.json").is_file())
