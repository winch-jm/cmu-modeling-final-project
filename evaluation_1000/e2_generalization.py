"""Evaluate baseline-relative prediction across target groups and embedding novelty."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .common import BASELINE, CONDITIONS, MODELS, load_run, weighted_mse
from .e1_context import evaluate

PRIMARY = tuple(f"{kind}_{i:02d}" for kind in ("random", "cluster") for i in range(5))
GO_CATEGORIES = ("low", "medium", "high", "unannotated")


def target_annotation(pool, target_ids):
    """Use the pool's target metadata; never infer groups from response size."""
    obs = pool.obs
    key = obs["target_contrast"].astype(str)
    rows = obs.loc[key.isin(target_ids), ["target_contrast", "go_breadth_category", "go_bp_slim_term_count", "leiden_cluster"]].copy()
    rows["target_contrast"] = rows["target_contrast"].astype(str)
    for target, group in rows.groupby("target_contrast", sort=False):
        if len(group) != len(CONDITIONS):
            raise ValueError(f"Target metadata is incomplete: {target}")
        for col in ("go_breadth_category", "go_bp_slim_term_count", "leiden_cluster"):
            if group[col].dropna().astype(str).nunique() > 1:
                raise ValueError(f"Inconsistent {col} across conditions for {target}")
    rows = rows.drop_duplicates("target_contrast").set_index("target_contrast")
    if set(rows.index) != set(target_ids):
        raise ValueError("Missing target annotations")
    cats = rows["go_breadth_category"].astype("string").str.strip().str.lower()
    cats = cats.where(cats.isin(("low", "medium", "high")), "unannotated")
    rows["go_category"] = cats.astype(str)
    return rows


def load_novelty(file, expected_targets):
    """Check that novelty was computed for exactly the run's test targets."""
    frame = pd.read_csv(file)
    if "target_contrast" not in frame:
        raise ValueError(f"Missing target_contrast in {file}")
    if "nearest_training_cosine_similarity" in frame:
        distance = 1 - pd.to_numeric(frame["nearest_training_cosine_similarity"], errors="coerce")
    elif "nearest_training_cosine_distance" in frame:
        distance = pd.to_numeric(frame["nearest_training_cosine_distance"], errors="coerce")
    else:
        raise ValueError(f"Missing cosine similarity or distance in {file}")
    frame = frame.assign(nearest_training_cosine_distance=distance)
    if "split" in frame.columns:
        frame = frame.loc[frame["split"].astype(str) == "test"]
    if "condition" in frame.columns:
        frame = frame.loc[frame["condition"].astype(str).isin(("All", "all"))]
    if "model" in frame.columns:
        frame = frame.loc[frame["model"].astype(str) == "C"]
    frame = frame.copy()
    frame["target_contrast"] = frame["target_contrast"].astype(str)
    # Some exports store one novelty value for each response condition or model.
    if frame["target_contrast"].duplicated().any():
        grouped = frame.groupby("target_contrast")["nearest_training_cosine_distance"].agg(["min", "max"])
        if not np.allclose(grouped["min"], grouped["max"], atol=1e-10, rtol=1e-10):
            raise ValueError("Novelty distance changes across duplicate target rows")
        frame = frame.drop_duplicates("target_contrast")
    if set(frame.target_contrast) != set(expected_targets):
        raise ValueError(f"Novelty targets do not match test partition in {file}")
    frame = frame.set_index("target_contrast")
    distances = pd.to_numeric(frame["nearest_training_cosine_distance"], errors="coerce")
    if not np.isfinite(distances).all() or (distances < -1e-9).any() or (distances > 2 + 1e-9).any():
        raise ValueError("Invalid cosine distances")
    return distances


def per_target_errors(run, annotations, novelty=None):
    """One row per test target and condition, with weighted squared errors."""
    rows = []
    for target in sorted(run.test_ids):
        if target not in annotations.index:
            raise ValueError(f"Missing target: {target}")
        for cond in ("All", *CONDITIONS):
            mask = (run.target == target)
            if cond != "All":
                mask &= run.condition == cond
            if mask.sum() != (len(CONDITIONS) if cond == "All" else 1):
                raise ValueError(f"Wrong number of profiles for {target}/{cond}")
            y, mu, weights = run.observed[mask], run.means[mask], run.weights[mask]
            baseline = weighted_mse(y, mu, weights)
            original_magnitude = weighted_mse(y, np.zeros_like(y), weights)
            row = dict(run_id=run.run_id, protocol=run.protocol, target_contrast=target,
                       condition=cond, go_category=annotations.loc[target, "go_category"],
                       go_bp_slim_term_count=annotations.loc[target, "go_bp_slim_term_count"],
                       leiden_cluster=annotations.loc[target, "leiden_cluster"],
                       n_profiles=int(mask.sum()), total_profile_weight=float(weights.sum()),
                       mean_baseline_mse=baseline, observed_mse_vs_zero=original_magnitude,
                       nearest_training_cosine_distance=float(novelty.loc[target]) if novelty is not None else np.nan)
            for model in MODELS:
                model_mse = weighted_mse(y, run.predictions[model][mask], weights)
                row[f"mse_{model}"] = model_mse
                row[f"mse_gain_{model}"] = baseline - model_mse
            rows.append(row)
    return pd.DataFrame(rows)


def pooled_groups(per_target, group_field):
    """Pool squared errors before computing RMSE or baseline-relative skill."""
    rows = []
    keys = ["run_id", "protocol", "condition", group_field]
    for key, frame in per_target.groupby(keys, dropna=False, sort=True):
        if not len(frame):
            continue
        # For 'All', per-target MSE is already weighted across the three profiles.
        w = frame["total_profile_weight"].to_numpy(float)
        base = float(np.average(frame["mean_baseline_mse"], weights=w))
        signal = float(np.average(frame["observed_mse_vs_zero"], weights=w))
        row = dict(zip(keys, key))
        row.update(n_targets=len(frame), n_profiles=int(frame.n_profiles.sum()),
                   baseline_rmse=float(np.sqrt(base)), baseline_mse=base,
                   observed_rms_vs_zero=float(np.sqrt(signal)))
        for model in MODELS:
            mse = float(np.average(frame[f"mse_{model}"], weights=w))
            row[f"rmse_{model}"] = float(np.sqrt(mse))
            row[f"skill_{model}"] = float(1 - mse / base) if base > 0 else np.nan
            row[f"mse_gain_{model}"] = base - mse
        for left, right in (("A", "C"), ("B", "D"), ("A", "B"), ("C", "D")):
            row[f"rmse_improvement_{left}_{right}"] = row[f"rmse_{left}"] - row[f"rmse_{right}"]
        rows.append(row)
    return pd.DataFrame(rows)


def novelty_quartiles(per_target):
    """Quartiles are defined within each run to avoid conflating run-level shifts."""
    copy = per_target.copy()
    for run_id, frame in copy.groupby("run_id"):
        positions = frame.loc[frame.condition == "All", ["target_contrast", "nearest_training_cosine_distance"]]
        if positions.nearest_training_cosine_distance.isna().any() or len(positions) < 8:
            raise ValueError(f"Missing novelty values: {run_id}")
        ranks = positions.nearest_training_cosine_distance.rank(method="first")
        bins = pd.qcut(ranks, 4, labels=("Q1_nearest", "Q2", "Q3", "Q4_farthest"))
        lookup = dict(zip(positions.target_contrast, bins.astype(str)))
        copy.loc[frame.index, "novelty_quartile"] = frame.target_contrast.map(lookup)
    return copy


def novelty_associations(per_target):
    """Run-wise Spearman correlations; descriptive, not replicate-level inference."""
    subset = per_target.loc[per_target.condition == "All"]
    rows = []
    for (run_id, protocol), frame in subset.groupby(["run_id", "protocol"]):
        x = frame.nearest_training_cosine_distance.to_numpy(float)
        for model in MODELS:
            outcome = frame[f"mse_gain_{model}"].to_numpy(float)
            stat = spearmanr(x, outcome)
            rows.append(dict(run_id=run_id, protocol=protocol, model=model,
                             n_targets=len(frame), spearman_distance_vs_mse_gain=float(stat.statistic)))
    return pd.DataFrame(rows)


def summarize_groups(groups, group_field):
    keys = ["protocol", "condition", group_field]
    measures = ("baseline_rmse", "skill_A", "skill_B", "skill_C", "skill_D",
                "rmse_improvement_A_C", "rmse_improvement_B_D",
                "rmse_improvement_A_B", "rmse_improvement_C_D")
    named = {f"mean_{k}": (k, "mean") for k in measures}
    named.update({f"sd_{k}": (k, "std") for k in measures})
    return groups.groupby(keys, as_index=False, dropna=False).agg(
        runs=("run_id", "nunique"), mean_targets=("n_targets", "mean"), **named)


def build(root, output, skip_novelty=False):
    expected = list(PRIMARY)
    needed = ("complete.json", "evaluation_predictions.h5ad", "metrics.csv", "selected_models.json")
    missing = [(run, name) for run in expected for name in needed
               if not (root / "runs" / run / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing primary run input(s): {missing[:5]}")
    if not skip_novelty:
        novelty_missing = [run for run in expected if not (root / "runs" / run / "test_embedding_novelty.csv").is_file()]
        if novelty_missing:
            raise FileNotFoundError(f"Missing test_embedding_novelty.csv for {novelty_missing}. "
                                    "Extract these from the archive, or pass --skip-novelty.")

    import anndata as ad
    all_targets = []
    audits = []
    pool = ad.read_h5ad(root / "pool" / "target_condition_lfc.h5ad", backed="r")
    try:
        for run_id in expected:
            run = load_run(root, run_id, pool)
            overall, _, _, _, audit = evaluate(run)
            annotation = target_annotation(pool, run.test_ids)
            novelty = (load_novelty(root / "runs" / run_id / "test_embedding_novelty.csv", run.test_ids)
                       if not skip_novelty else None)
            per_target = per_target_errors(run, annotation, novelty)
            overall_rows = overall.loc[overall.condition == "All"].set_index("model")
            pt_all = per_target.loc[per_target.condition == "All"]
            target_weights = pt_all.total_profile_weight.to_numpy(float)
            for model in (BASELINE, *MODELS):
                mse_col = "mean_baseline_mse" if model == BASELINE else f"mse_{model}"
                pooled_mse = float(np.average(pt_all[mse_col], weights=target_weights))
                expected_mse = float(overall_rows.loc[model, "mse"])
                if not np.isclose(pooled_mse, expected_mse, atol=1e-10, rtol=1e-10):
                    raise ValueError(f"Target aggregation differs from full benchmark: {run_id}/{model}")
            all_targets.append(per_target)
            audit["annotation_target_counts"] = per_target.loc[per_target.condition == "All", "go_category"].value_counts().to_dict()
            audit["novelty_loaded"] = not skip_novelty
            audits.append(audit)
            print(f"PASS {run_id}: RMSE delta {audit['max_saved_rmse_discrepancy']:.2e}; targets {len(run.test_ids)}")
    finally:
        pool.file.close()

    targets = pd.concat(all_targets, ignore_index=True)
    go = pooled_groups(targets, "go_category")
    unique = targets.loc[targets.condition == "All"].groupby(["protocol", "go_category"])["target_contrast"].nunique().rename("unique_targets").reset_index()
    output.mkdir(parents=True, exist_ok=True)
    targets.to_csv(output / "e2_per_target_errors.csv", index=False)
    go.to_csv(output / "e2_go_by_run.csv", index=False)
    summarize_groups(go, "go_category").to_csv(output / "e2_go_summary.csv", index=False)
    unique.to_csv(output / "e2_go_unique_test_targets.csv", index=False)

    if not skip_novelty:
        novelty_targets = novelty_quartiles(targets)
        novelty_groups = pooled_groups(novelty_targets, "novelty_quartile")
        novelty_groups.to_csv(output / "e2_novelty_quartiles_by_run.csv", index=False)
        summarize_groups(novelty_groups, "novelty_quartile").to_csv(output / "e2_novelty_quartiles_summary.csv", index=False)
        novelty_associations(targets).to_csv(output / "e2_novelty_spearman_by_run.csv", index=False)
    (output / "e2_audit.json").write_text(json.dumps({
        "runs_checked": len(audits), "primary_runs_expected": len(expected),
        "metric_audits": audits, "go_definition": "pool.obs['go_breadth_category']",
        "embedding_novelty": "nearest_training_cosine_distance in run test_embedding_novelty.csv" if not skip_novelty else "not evaluated",
        "statistics": "per-run descriptive, overlapping targets across runs",
    }, indent=2) + "\n")
    print(f"\nFinished {len(audits)} E2 primary runs. Output: {output}")
    print("\nGO breadth, overall (mean of per-run baseline-relative MSE skill):")
    summary = summarize_groups(go, "go_category")
    print(summary.loc[summary.condition == "All", ["protocol", "go_category", "runs", "mean_targets", "mean_skill_C", "mean_skill_D"]].to_string(index=False))
    if not skip_novelty:
        summary_n = summarize_groups(novelty_groups, "novelty_quartile")
        print("\nEmbedding novelty quartiles, overall:")
        print(summary_n.loc[summary_n.condition == "All", ["protocol", "novelty_quartile", "mean_skill_C", "mean_skill_D"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation_1000/output/e2_primary"))
    parser.add_argument("--skip-novelty", action="store_true", help="Only evaluate GO breadth")
    args = parser.parse_args()
    build(args.root.expanduser(), args.output, skip_novelty=args.skip_novelty)


if __name__ == "__main__":
    main()
