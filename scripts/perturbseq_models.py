"""Linear embedding-to-response models and matched-control pseudobulk responses.

A: mu + W e; B: mu + V U e; C: mu_c + W_c e; D: mu_c + V U_c e.
Input arrays use row-vector notation, so stored coefficient matrices are transposed
relative to those equations. Reduced-rank fits solve the joint ridge objective,
including a shared response basis across conditions in D.
"""

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import linalg, sparse
from sklearn.decomposition import PCA


CONDITIONS = ("Rest", "Stim8hr", "Stim48hr")
MODEL_NAMES = {
    "A": "shared_direct", "B": "shared_low_rank",
    "C": "condition_direct", "D": "condition_low_rank",
}


def dense(matrix):
    return np.asarray(matrix.toarray() if sparse.issparse(matrix) else matrix, dtype=np.float64)


def normalize_ids(values):
    return values.astype(str).str.strip().str.replace(r"\.\d+$", "", regex=True)


def load_embeddings(path, splits_path):
    embeddings = ad.read_h5ad(path)
    column = next((key for key in ("target_contrast", "ensembl_gene_id") if key in embeddings.obs), None)
    ids = normalize_ids(embeddings.obs[column] if column else pd.Series(embeddings.obs_names))
    if ids.duplicated().any() or ids.isin(["", "nan", "None"]).any():
        raise ValueError("Embedding target IDs must be unique and nonmissing.")
    embeddings.obs["target_contrast"] = ids.to_numpy()
    assignments = pd.read_csv(splits_path, usecols=["target_contrast", "split"])
    assignments["target_contrast"] = normalize_ids(assignments["target_contrast"])
    if assignments["target_contrast"].duplicated().any():
        raise ValueError("splits.csv has duplicate target assignments.")
    split_by_id = assignments.set_index("target_contrast")["split"]
    split = ids.map(split_by_id)
    if split.isna().any():
        raise ValueError("Some embedding targets have no saved split.")
    if "split" in embeddings.obs and not np.array_equal(embeddings.obs["split"].astype(str), split):
        raise ValueError("Embedding and CSV split assignments disagree.")
    embeddings.obs["split"] = split.to_numpy()
    embeddings.obs_names = ids.astype(str).to_numpy()
    if not np.isfinite(dense(embeddings.X)).all():
        raise ValueError("Embedding values must be finite.")
    return embeddings


@dataclass
class EmbeddingPCA:
    mean: np.ndarray
    components: np.ndarray
    explained_variance_ratio: np.ndarray
    train_target_ids: np.ndarray

    @classmethod
    def fit(cls, embeddings, n_components=32):
        train_mask = embeddings.obs["split"].eq("train").to_numpy()
        values = dense(embeddings.X)[train_mask]
        if n_components >= min(values.shape):
            raise ValueError("PCA dimension must be smaller than both the training target count and embedding width.")
        estimator = PCA(n_components=n_components, svd_solver="full", whiten=False)
        estimator.fit(values)
        return cls(estimator.mean_, estimator.components_, estimator.explained_variance_ratio_,
                   embeddings.obs_names.to_numpy()[train_mask])

    def transform(self, values):
        return (dense(values) - self.mean) @ self.components.T

    def save(self, path):
        np.savez_compressed(path, mean=self.mean, components=self.components,
                            explained_variance_ratio=self.explained_variance_ratio,
                            train_target_ids=self.train_target_ids.astype(str))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            return cls(*(saved[key].copy() for key in
                         ("mean", "components", "explained_variance_ratio", "train_target_ids")))


def replicate_weights(obs):
    """Equal targets, then conditions, then donors; cell-weight guides within donors."""
    keys = ["target_contrast", "culture_condition", "donor_id"]
    cells = pd.to_numeric(obs["n_cells"], errors="raise").astype(float)
    if not np.isfinite(cells).all() or cells.le(0).any():
        raise ValueError("Every retained replicate must have a positive finite n_cells.")
    donor_cells = obs.assign(_cells=cells).groupby(keys, observed=True)["_cells"].transform("sum")
    donors = obs.groupby(keys[:2], observed=True)["donor_id"].transform("nunique")
    conditions = obs.groupby("target_contrast", observed=True)["culture_condition"].transform("nunique")
    return (cells / donor_cells / donors / conditions).to_numpy(dtype=float)


def prepare_pseudobulk(path, embeddings, allowed_splits=("train", "validation"),
                       cpm_scale=1e6, cpm_pseudocount=1.0):
    """Keep every replicate; compute log2 CPM ratios using full-library sizes.

    Pool controls within run/donor/condition. Full-library totals in .obs are
    essential because .X contains only the selected response-gene panel.
    """
    source = ad.read_h5ad(path)
    obs = source.obs.copy()
    required = {"10xrun_id", "donor_id", "culture_condition", "perturbed_gene_id",
                "benchmark_split", "is_non_targeting_control", "n_cells", "total_counts", "guide_id"}
    if not required.issubset(obs):
        raise ValueError(f"Pseudobulk metadata missing: {sorted(required - set(obs))}")
    if cpm_scale <= 0 or cpm_pseudocount <= 0:
        raise ValueError("CPM scale and pseudocount must be positive.")
    if not pd.api.types.is_bool_dtype(obs["is_non_targeting_control"]):
        raise ValueError("is_non_targeting_control must be a boolean column.")
    is_control = obs["is_non_targeting_control"].to_numpy()
    unexpected = set(obs.loc[~is_control, "benchmark_split"].astype(str)) - set(allowed_splits)
    if unexpected:
        raise ValueError(f"Unexpected non-control splits in training input: {sorted(unexpected)}")
    if not is_control.any() or is_control.all():
        raise ValueError("The file must contain both targeting rows and non-targeting controls.")
    if not obs["culture_condition"].astype(str).isin(CONDITIONS).all():
        raise ValueError("Unexpected stimulation condition.")
    library_sizes = pd.to_numeric(obs["total_counts"], errors="raise").to_numpy(float)
    if not np.isfinite(library_sizes).all() or np.any(library_sizes <= 0):
        raise ValueError("Full-library total_counts must be positive and finite.")
    count_values = source.X.data if sparse.issparse(source.X) else np.asarray(source.X)
    if not np.isfinite(count_values).all() or np.any(count_values < 0) or not np.allclose(count_values, np.rint(count_values)):
        raise ValueError("Pseudobulk .X must contain unnormalized nonnegative counts.")
    panel_totals = np.asarray(source.X.sum(axis=1)).ravel()
    if np.any(panel_totals > library_sizes * (1 + 1e-6)):
        raise ValueError("Selected-gene counts exceed full-library totals; check source normalization.")
    group_columns = ["10xrun_id", "donor_id", "culture_condition"]
    for column in group_columns:
        if obs[column].isna().any():
            raise ValueError(f"Missing matched-control key: {column}")
        obs[column] = obs[column].astype(str)
    control_obs = obs.loc[is_control]
    control_positions = np.flatnonzero(is_control)
    control_cpm, control_rows = {}, []
    for group, positions in control_obs.groupby(group_columns, observed=True, sort=True).indices.items():
        indices = control_positions[positions]
        pooled_counts = np.asarray(source.X[indices].sum(axis=0)).ravel()
        total = float(library_sizes[indices].sum())
        control_cpm[group] = pooled_counts / total * cpm_scale
        control_rows.append(dict(zip(group_columns, group)) |
                            {"control_rows": len(indices), "total_counts": total})
    positions = np.flatnonzero(~is_control)
    target_obs = obs.iloc[positions].copy()
    target_obs["target_contrast"] = normalize_ids(target_obs["perturbed_gene_id"])
    target_obs["split"] = target_obs["benchmark_split"].astype(str)
    split_by_id = embeddings.obs.set_index("target_contrast")["split"]
    embedding_splits = target_obs["target_contrast"].map(split_by_id)
    if embedding_splits.isna().any() or not np.array_equal(embedding_splits.astype(str), target_obs["split"]):
        raise ValueError("Pseudobulk target identities/splits do not match the embeddings.")
    if target_obs.groupby("target_contrast")["split"].nunique().gt(1).any():
        raise ValueError("A perturbation target occurs in multiple splits.")
    counts = source.X[positions].copy()
    lfc = np.log2(dense(counts) / library_sizes[positions, None] * cpm_scale + cpm_pseudocount)
    matched_keys = []
    for group, group_positions in target_obs.groupby(group_columns, observed=True, sort=True).indices.items():
        if group not in control_cpm:
            raise ValueError(f"No matched controls for {group}")
        lfc[group_positions] -= np.log2(control_cpm[group] + cpm_pseudocount)
    for row in target_obs[group_columns].itertuples(index=False, name=None):
        matched_keys.append("|".join(row))
    target_obs["matched_control_group"] = matched_keys
    target_obs["replicate_weight"] = replicate_weights(target_obs)
    result = ad.AnnData(X=lfc, obs=target_obs, var=source.var.copy())
    result.layers["raw_counts"] = counts
    result.uns["preprocessing_json"] = json.dumps({
        "source": str(Path(path).resolve()), "response": "log2(target CPM + pseudocount) - log2(matched pooled-control CPM + pseudocount)",
        "normalization_library_size": "source obs.total_counts, from the full gene library",
        "control_matching": group_columns, "cpm_scale": cpm_scale, "cpm_pseudocount": cpm_pseudocount,
        "replicates": "all targeting rows retained; no additional keep_for_DE filter",
        "weighting": "equal targets, equal conditions, equal donors; n_cells weights guides/runs within each donor",
        "published_DE_estimates_used": False,
    })
    result.uns["matched_control_pools"] = pd.DataFrame(control_rows)
    return result


def aggregate_profiles(replicates, embeddings):
    rows, values = [], []
    target_metadata = embeddings.obs.set_index("target_contrast")
    for (target, condition), positions in replicates.obs.groupby(
        ["target_contrast", "culture_condition"], observed=True, sort=True,
    ).indices.items():
        observations = replicates.obs.iloc[positions]
        weights = observations["replicate_weight"].to_numpy(float)
        values.append(np.average(replicates.X[positions], axis=0, weights=weights))
        row = target_metadata.loc[target].to_dict()
        row.update(target_contrast=target, culture_condition=condition, split=str(observations["split"].iloc[0]),
                   n_replicates=len(positions), n_donors=observations["donor_id"].nunique(),
                   n_guides=observations["guide_id"].nunique(), n_cells=float(observations["n_cells"].sum()),
                   profile_weight=float(weights.sum()))
        rows.append(row)
    obs = pd.DataFrame(rows)
    obs.index = pd.Index(obs["target_contrast"] + "_" + obs["culture_condition"], name="target_condition")
    result = ad.AnnData(X=np.asarray(values), obs=obs, var=replicates.var.copy())
    result.uns["aggregation"] = "n_cells-weighted guide LFCs within donors, then equal donor means; all raw replicate rows are saved separately"
    return result


@dataclass
class LinearResponseModel:
    name: str
    conditions: tuple
    coefficients: np.ndarray
    intercepts: np.ndarray
    ridge_strength: float
    effective_penalty: float
    rank: int | None = None
    encoders: np.ndarray | None = None
    decoder: np.ndarray | None = None

    @property
    def condition_dependent(self):
        return self.name in {"C", "D"}

    @property
    def parameter_count(self):
        if self.rank is None:
            return int(self.coefficients.size + self.intercepts.size)
        return int(self.encoders.size + self.decoder.size + self.intercepts.size)

    def predict(self, values, conditions):
        values = np.asarray(values, dtype=float)
        conditions = np.asarray(conditions).astype(str)
        if len(values) != len(conditions) or not set(conditions).issubset(self.conditions):
            raise ValueError("Prediction conditions are missing or unknown.")
        predictions = np.empty((len(values), self.intercepts.shape[1]), dtype=float)
        for index, condition in enumerate(self.conditions if self.condition_dependent else (None,)):
            mask = conditions == condition if self.condition_dependent else np.ones(len(values), dtype=bool)
            if self.rank is None:
                predictions[mask] = values[mask] @ self.coefficients[index] + self.intercepts[index]
            else:
                predictions[mask] = (values[mask] @ self.encoders[index]) @ self.decoder.T + self.intercepts[index]
        return predictions

    def save(self, path):
        metadata = {"name": self.name, "conditions": list(self.conditions), "ridge_strength": self.ridge_strength,
                    "effective_penalty": self.effective_penalty, "rank": self.rank}
        np.savez_compressed(path, metadata_json=json.dumps(metadata), coefficients=self.coefficients,
                            intercepts=self.intercepts,
                            encoders=self.encoders if self.encoders is not None else np.empty(0),
                            decoder=self.decoder if self.decoder is not None else np.empty(0))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"]))
            metadata["conditions"] = tuple(metadata["conditions"])
            return cls(**metadata, coefficients=saved["coefficients"].copy(), intercepts=saved["intercepts"].copy(),
                       encoders=saved["encoders"].copy() if metadata["rank"] is not None else None,
                       decoder=saved["decoder"].copy() if metadata["rank"] is not None else None)


class RidgeFamily:
    """Cache sufficient statistics for full/reduced-rank fits of one design.

    With G = X'WX and C = X'WY, the optimal rank-K ridge coefficient is
    B_full Q_K Q_K', where Q_K are the right singular vectors of L^-1 C
    and LL' = G + lambda I. Jointly fitting the condition-block design
    gives model D one response decoder V, shared by every condition.
    """

    def __init__(self, values, responses, conditions, sample_weight, condition_dependent):
        values, responses = np.asarray(values, float), np.asarray(responses, float)
        conditions = np.asarray(conditions).astype(str)
        weights = np.asarray(sample_weight, float)
        if not np.isfinite(values).all() or not np.isfinite(responses).all():
            raise ValueError("Training matrices must be finite.")
        if np.any(weights <= 0) or not np.isfinite(weights).all():
            raise ValueError("Training weights must be positive and finite.")
        if not set(conditions).issubset(CONDITIONS):
            raise ValueError("Unknown training conditions.")
        self.condition_dependent = condition_dependent
        self.input_dim, self.output_dim = values.shape[1], responses.shape[1]
        groups = CONDITIONS if condition_dependent else (None,)
        if condition_dependent and set(conditions) != set(CONDITIONS):
            raise ValueError("Every condition must have training observations.")
        self.x_means = np.zeros((len(groups), self.input_dim))
        self.y_means = np.zeros((len(groups), self.output_dim))
        design = np.zeros((len(values), len(groups) * self.input_dim))
        centered_responses = np.zeros_like(responses)
        for index, condition in enumerate(groups):
            mask = conditions == condition if condition_dependent else np.ones(len(values), dtype=bool)
            self.x_means[index] = np.average(values[mask], axis=0, weights=weights[mask])
            self.y_means[index] = np.average(responses[mask], axis=0, weights=weights[mask])
            design[mask, index * self.input_dim:(index + 1) * self.input_dim] = values[mask] - self.x_means[index]
            centered_responses[mask] = responses[mask] - self.y_means[index]
        weights = weights / weights.sum()
        self.gram = design.T @ (weights[:, None] * design)
        self.cross = design.T @ (weights[:, None] * centered_responses)
        self.penalty_scale = max(float(np.trace(self.gram) / len(self.gram)), 1e-12)

    def fit_candidates(self, ridge_strength, ranks):
        if ridge_strength <= 0 or not np.isfinite(ridge_strength):
            raise ValueError("ridge_strength must be positive and finite.")
        penalty = float(ridge_strength * self.penalty_scale)
        chol = linalg.cholesky(self.gram + penalty * np.eye(len(self.gram)), lower=True)
        full_coefficients = linalg.cho_solve((chol, True), self.cross)
        whitened_cross = linalg.solve_triangular(chol, self.cross, lower=True)
        _, _, right_vectors = linalg.svd(whitened_cross, full_matrices=False, check_finite=False)
        direct_name, low_rank_name = ("C", "D") if self.condition_dependent else ("A", "B")

        def build(name, matrix, rank=None, decoder=None, encoder=None):
            coefficients = matrix.reshape(-1, self.input_dim, self.output_dim)
            intercepts = self.y_means - np.einsum("cd,cdg->cg", self.x_means, coefficients)
            encoders = encoder.reshape(-1, self.input_dim, rank) if rank is not None else None
            return LinearResponseModel(name, CONDITIONS, coefficients, intercepts, float(ridge_strength), penalty,
                                       rank, encoders, decoder)

        yield build(direct_name, full_coefficients)
        for rank in ranks:
            if rank < 1 or rank > min(whitened_cross.shape):
                raise ValueError(f"Invalid response rank {rank} for design shape {whitened_cross.shape}")
            decoder = right_vectors[:rank].T.copy()
            encoder = full_coefficients @ decoder
            yield build(low_rank_name, encoder @ decoder.T, rank, decoder, encoder)


def regression_metrics(observed, predicted, weights=None):
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    if observed.ndim != 2 or predicted.shape != observed.shape or len(observed) == 0:
        raise ValueError("Metrics require nonempty, aligned two-dimensional response arrays.")
    weights = np.ones(len(observed)) if weights is None else np.asarray(weights, float)
    if weights.shape != (len(observed),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Metric weights must be positive, finite, and aligned with observations.")
    weights = weights / weights.sum()
    error = predicted - observed
    mse = float(weights @ np.mean(error ** 2, axis=1))
    observed_centered = observed - observed.mean(axis=1, keepdims=True)
    predicted_centered = predicted - predicted.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(observed_centered, axis=1) * np.linalg.norm(predicted_centered, axis=1)
    valid = denominator > 1e-12
    correlations = np.full(len(observed), np.nan)
    correlations[valid] = np.sum(observed_centered[valid] * predicted_centered[valid], axis=1) / denominator[valid]
    variance = float(weights @ np.mean((observed - np.average(observed, axis=0, weights=weights)) ** 2, axis=1))
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(weights @ np.mean(np.abs(error), axis=1)),
            "mean_profile_pearson": float(np.average(correlations[valid], weights=weights[valid])) if valid.any() else np.nan,
            "r2_variance_weighted": 1 - mse / variance if variance > 0 else np.nan,
            "n_profiles": len(observed)}


def stratified_regression_metrics(observed, predicted, obs, group_columns, weights=None, group_domains=None):
    """Evaluate fixed predictions in target-defined strata, retaining empty groups.

    Existing weights are normalized within each group; no bin boundaries or model
    parameters are refitted. group_domains optionally declares the full reporting
    population, including cluster/bin combinations with no evaluated observations.
    """
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    if observed.ndim != 2 or predicted.shape != observed.shape or len(obs) != len(observed):
        raise ValueError("Stratified metrics require aligned observations and response matrices.")
    if not group_columns or not set(group_columns + ["target_contrast"]).issubset(obs.columns):
        raise ValueError("Stratification requires target IDs and all requested metadata columns.")
    weights = np.ones(len(obs)) if weights is None else np.asarray(weights, float)
    if weights.shape != (len(obs),) or np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("Stratified metric weights must be positive, finite, and aligned.")
    labels = obs[group_columns].copy()
    for column in group_columns:
        labels[column] = labels[column].astype("string").fillna("<missing>").astype(str)
        per_target = labels.assign(_target=obs["target_contrast"].to_numpy()).groupby("_target")[column].nunique()
        if per_target.gt(1).any():
            raise ValueError(f"{column} changes within a perturbation target.")
    observed_groups = labels.groupby(group_columns, observed=True, sort=False).indices
    groups = {(key if isinstance(key, tuple) else (key,)): positions for key, positions in observed_groups.items()}
    keys = list(groups) if group_domains is None else list(product(*(group_domains[column] for column in group_columns)))
    if set(groups) - set(keys):
        raise ValueError("The requested group domains omit observed strata.")
    rows = []
    for key in keys:
        positions = groups.get(key, np.empty(0, dtype=int))
        observations = obs.iloc[positions]
        result = dict(zip(group_columns, key))
        if len(positions):
            result.update(regression_metrics(observed[positions], predicted[positions], weights[positions]))
        else:
            result.update({name: np.nan for name in
                           ("mse", "rmse", "mae", "mean_profile_pearson", "r2_variance_weighted")})
            result["n_profiles"] = 0
        result["n_observations"] = len(positions)
        result["n_targets"] = observations["target_contrast"].nunique()
        result["n_target_conditions"] = len(observations[["target_contrast", "culture_condition"]].drop_duplicates()) if "culture_condition" in observations else np.nan
        result["n_replicates"] = int(observations["n_replicates"].sum()) if "n_replicates" in observations else len(positions)
        result["weight_sum"] = float(weights[positions].sum())
        result["small_stratum"] = result["n_targets"] < 5
        rows.append(result)
    return pd.DataFrame(rows)
