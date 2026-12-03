"""Compare low-rank response reconstruction with held-out prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from .common import CONDITIONS, load_run, train_condition_means, weighted_mse
from .e1_context import evaluate

RANKS = (4, 8, 16, 32)
PRIMARY = tuple(f"{kind}_{i:02d}" for kind in ("random", "cluster") for i in range(5))


def response_basis(train_residual, weights, max_rank):
    """Use the profile weights when finding the shared response directions."""
    y = np.asarray(train_residual, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if y.ndim != 2 or w.shape != (len(y),):
        raise ValueError("Training shapes do not match")
    if not np.isfinite(y).all() or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Non-finite inputs or nonpositive weights")
    if not 0 < max_rank < min(y.shape):
        raise ValueError("Requested rank must be smaller than both matrix dimensions")
    weighted_y = np.sqrt(w / w.sum())[:, None] * y
    # The left singular vectors are not needed; the right vectors span the programs.
    _, singular_values, vt = svds(weighted_y, k=max_rank, which="LM", tol=1e-8, solver="arpack")
    order = np.argsort(singular_values)[::-1]
    singular_values = singular_values[order]
    basis = vt[order].T
    if not np.allclose(basis.T @ basis, np.eye(max_rank), atol=1e-6):
        raise ValueError("Response basis is not orthonormal")
    return basis, singular_values


def project_residual(residual, basis):
    return (residual @ basis) @ basis.T


def compute_curves(y_train, mu_train, w_train, y_test, mu_test, w_test,
                   c_prediction, d_prediction, ranks=RANKS):
    if y_train.shape != mu_train.shape or y_test.shape != mu_test.shape:
        raise ValueError("Mean matrices must align with response matrices")
    if y_train.shape[1] != y_test.shape[1]:
        raise ValueError("Training and test response genes differ")
    if c_prediction.shape != y_test.shape or d_prediction.shape != y_test.shape:
        raise ValueError("Saved predictions must align with held-out responses")
    ranks = tuple(sorted(set(ranks)))
    if not ranks or ranks[0] <= 0:
        raise ValueError("At least one positive rank is required")
    basis, singular_values = response_basis(y_train - mu_train, w_train, max(ranks))
    train_total = weighted_mse(y_train, mu_train, w_train)
    test_total = weighted_mse(y_test, mu_test, w_test)
    if train_total <= 0 or test_total <= 0:
        raise ValueError("Zero response variation relative to training means")
    results = []
    for rank in ranks:
        v = basis[:, :rank]
        oracle = mu_test + project_residual(y_test - mu_test, v)
        # Projection of a ridge prediction is equivalent to ridge fitting of
        # its projected response coefficients when the basis is fixed.
        projected_c = mu_test + project_residual(c_prediction - mu_test, v)
        train_recon = mu_train + project_residual(y_train - mu_train, v)
        oracle_mse = weighted_mse(y_test, oracle, w_test)
        pred_mse = weighted_mse(y_test, projected_c, w_test)
        train_mse = weighted_mse(y_train, train_recon, w_train)
        results.append(dict(rank=rank,
                            train_explained_fraction=1 - train_mse / train_total,
                            test_oracle_explained_fraction=1 - oracle_mse / test_total,
                            test_projected_c_skill=1 - pred_mse / test_total,
                            train_reconstruction_rmse=np.sqrt(train_mse),
                            test_oracle_rmse=np.sqrt(oracle_mse),
                            test_projected_c_rmse=np.sqrt(pred_mse),
                            test_mean_rmse=np.sqrt(test_total),
                            test_c_rmse=np.sqrt(weighted_mse(y_test, c_prediction, w_test)),
                            test_d_rmse=np.sqrt(weighted_mse(y_test, d_prediction, w_test))))
    return pd.DataFrame(results), singular_values


def extract_train(pool, train_ids, means):
    ids = pool.obs["target_contrast"].astype(str)
    mask = ids.isin(train_ids).to_numpy()
    obs = pool.obs.iloc[np.flatnonzero(mask)]
    if len(obs) != len(train_ids) * len(CONDITIONS):
        raise ValueError("Training target-condition profiles missing")
    if len(set(zip(obs.target_contrast.astype(str), obs.culture_condition.astype(str)))) != len(obs):
        raise ValueError("Duplicate training profile")
    y = np.asarray(pool.X[mask, :], dtype=np.float64)
    w = obs.profile_weight.to_numpy(float)
    m = np.stack([means[c] for c in obs.culture_condition.astype(str)])
    independently_computed = train_condition_means(y, obs)
    for cond in CONDITIONS:
        if not np.allclose(independently_computed[cond], means[cond], atol=1e-10):
            raise ValueError("Training means changed during E4")
    return y, m, w


def build(root, output, run_ids=PRIMARY):
    run_ids = tuple(run_ids)
    required = ("complete.json", "evaluation_predictions.h5ad", "metrics.csv", "selected_models.json")
    missing = [(name, filename) for name in run_ids for filename in required
               if not (root / "runs" / name / filename).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing input files (first five): {missing[:5]}")
    pool_path = root / "pool/target_condition_lfc.h5ad"
    if not pool_path.is_file():
        raise FileNotFoundError(pool_path)
    import anndata as ad
    pool = ad.read_h5ad(pool_path, backed="r")
    curves, selections, audits = [], [], []
    try:
        for run_id in run_ids:
            run = load_run(root, run_id, pool)
            *_, audit = evaluate(run)
            means = {cond: run.means[np.flatnonzero(run.condition == cond)[0]] for cond in CONDITIONS}
            y_train, mu_train, w_train = extract_train(pool, run.training_ids, means)
            curve, singular_values = compute_curves(
                y_train, mu_train, w_train, run.observed, run.means,
                run.weights, run.predictions["C"], run.predictions["D"])
            curve.insert(0, "run_id", run_id)
            curve.insert(1, "protocol", run.protocol)
            curves.append(curve)
            chosen_b = int(run.selected_models["B"]["rank"])
            chosen_d = int(run.selected_models["D"]["rank"])
            # B's coefficient rank cannot exceed the input PCA dimension.
            input_dim = int(json.loads((root / "runs" / run_id / "complete.json").read_text())["pca_components"])
            selections.append(dict(run_id=run_id, protocol=run.protocol,
                                   b_selected_rank=chosen_b, d_selected_rank=chosen_d,
                                   input_pca_dimensions=input_dim,
                                   b_rank_constraint_active=chosen_b < input_dim,
                                   c_ridge_strength=run.selected_models["C"]["ridge_strength"],
                                   d_ridge_strength=run.selected_models["D"]["ridge_strength"],
                                   b_ridge_strength=run.selected_models["B"]["ridge_strength"]))
            audits.append(dict(**audit, e4_training_only_basis=True,
                               e4_basis="weighted condition-centered training response SVD",
                               e4_test_projection_is_oracle=True,
                               e4_rank_sweep_is_posthoc_diagnostic=True,
                               leading_singular_values=singular_values.tolist()))
            print(f"PASS {run_id}: RMSE audit {audit['max_saved_rmse_discrepancy']:.2e}; "
                  f"B K={chosen_b}, D K={chosen_d}", flush=True)
    finally:
        pool.file.close()
    output.mkdir(parents=True, exist_ok=True)
    curves_df = pd.concat(curves, ignore_index=True)
    selection_df = pd.DataFrame(selections)
    curves_df.to_csv(output / "e4_rank_curves_by_run.csv", index=False)
    selection_df.to_csv(output / "e4_selected_ranks.csv", index=False)
    summary_columns = [c for c in curves_df if c not in ("run_id", "protocol", "rank")]
    summary = curves_df.groupby(["protocol", "rank"])[summary_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(output / "e4_rank_curves_summary.csv", index=False)
    (output / "e4_audit.json").write_text(json.dumps({"n_runs": len(run_ids),
          "test_rank_sweep_not_used_to_select_model": True,
          "projection_on_test_observations_is_oracle_not_prediction": True,
          "note": "Projected C uses validation-selected full-rank C and a train-only SVD basis.",
          "runs": audits}, indent=2) + "\n")
    print(f"\nFinished {len(run_ids)} E4 runs. Output: {output}")
    cols = ["protocol", "rank", "train_explained_fraction", "test_oracle_explained_fraction", "test_projected_c_skill"]
    print(curves_df[cols].groupby(["protocol", "rank"]).mean().to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation_1000/output/e4"))
    parser.add_argument("--runs", nargs="+", default=None,
                        help="Optional run IDs; default is all 10 primary runs")
    args = parser.parse_args()
    build(args.root.expanduser(), args.output, args.runs or PRIMARY)


if __name__ == "__main__":
    main()
