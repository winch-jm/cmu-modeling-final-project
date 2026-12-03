"""Evaluate saved A-D predictions against training-condition means."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .common import (BASELINE, CONDITIONS, MODELS, load_run, run_names,
                         skill, weighted_mse, interaction_indices)
except ImportError:
    from common import (BASELINE, CONDITIONS, MODELS, load_run, run_names,
                        skill, weighted_mse, interaction_indices)


def evaluate(run, tolerance=1e-5):
    y, mu, weights = run.observed, run.means, run.weights
    all_predictions = {BASELINE: mu, **run.predictions}
    overall, residual, interactions = [], [], []

    for model, prediction in all_predictions.items():
        for cond in ("All", *CONDITIONS):
            selected = np.ones(len(y), bool) if cond == "All" else run.condition == cond
            mse = weighted_mse(y[selected], prediction[selected], weights[selected])
            overall.append(dict(run_id=run.run_id, protocol=run.protocol,
                                training_size=run.training_size, model=model,
                                split="test", condition=cond,
                                n_targets=len(set(run.target[selected])),
                                mse=mse, rmse=float(np.sqrt(mse))))
            if model == BASELINE:
                continue
            truth = y[selected] - mu[selected]
            predicted = prediction[selected] - mu[selected]
            val, base, model_mse = skill(truth, predicted, weights[selected])
            residual.append(dict(run_id=run.run_id, protocol=run.protocol,
                                 training_size=run.training_size, model=model,
                                 condition=cond, n_targets=len(set(run.target[selected])),
                                 observed_rms=float(np.sqrt(base)),
                                 baseline_mse=base, model_mse=model_mse,
                                 model_rmse=float(np.sqrt(model_mse)),
                                 skill_vs_mean=val))

    # Compare against every saved condition-level benchmark value, not just the overall RMSE.
    max_delta = 0.0
    for item in overall:
        found = run.reported_metrics.loc[
            (run.reported_metrics["model"] == item["model"])
            & (run.reported_metrics["split"] == "test")
            & (run.reported_metrics["condition"] == item["condition"])
        ]
        if len(found) != 1:
            raise ValueError(f"Missing or duplicate saved metric: {item['model']}, {item['condition']}")
        delta = abs(item["rmse"] - float(found.iloc[0]["rmse"]))
        max_delta = max(delta, max_delta)
        if delta > tolerance:
            raise ValueError(f"Benchmark RMSE mismatch ({run.run_id}, {item['model']}, {item['condition']}): {delta}")

    for cond in ("Stim8hr", "Stim48hr"):
        stim_idx, rest_idx = interaction_indices(run.target, run.condition, cond)
        # Each paired contrast gets the average of its two profile weights.
        pair_weights = (weights[stim_idx] + weights[rest_idx]) / 2
        truth = ((y[stim_idx] - y[rest_idx]) -
                 (mu[stim_idx] - mu[rest_idx]))
        for model in MODELS:
            pred = run.predictions[model]
            centered_pred = ((pred[stim_idx] - pred[rest_idx]) -
                             (mu[stim_idx] - mu[rest_idx]))
            value, base, model_mse = skill(truth, centered_pred, pair_weights)
            interactions.append(dict(run_id=run.run_id, protocol=run.protocol,
                                     training_size=run.training_size, model=model,
                                     condition=f"{cond}-Rest", n_targets=len(stim_idx),
                                     observed_rms=float(np.sqrt(base)),
                                     baseline_mse=base, model_mse=model_mse,
                                     model_rmse=float(np.sqrt(model_mse)),
                                     skill_vs_mean=value))

    selection = [dict(run_id=run.run_id, protocol=run.protocol,
                      training_size=run.training_size, model=model,
                      **run.selected_models[model]) for model in MODELS]
    audit = dict(run_id=run.run_id, protocol=run.protocol,
                 training_size=run.training_size, test_targets=len(run.test_ids),
                 n_response_genes=len(run.response_genes),
                 max_saved_rmse_discrepancy=max_delta,
                 train_test_disjoint=not bool(run.training_ids & run.test_ids),
                 test_only=True, no_model_refit=True,
                 condition_mean="train-only, weighted by profile_weight",
                 interaction_pair_weight="(stim_profile_weight + rest_profile_weight)/2")
    return (pd.DataFrame(overall), pd.DataFrame(residual),
            pd.DataFrame(interactions), pd.DataFrame(selection), audit)


def summarize(table, grouping):
    keys = grouping + ["model", "condition"]
    result = table.groupby(keys, dropna=False).agg(
        runs=("run_id", "nunique"),
        mean_skill=("skill_vs_mean", "mean"),
        sd_skill=("skill_vs_mean", "std"),
        mean_observed_rms=("observed_rms", "mean"),
    ).reset_index()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path,
                        help="Directory with pool/, runs/, and splits/")
    parser.add_argument("--runs", default="primary",
                        help="primary, learning, all, or a single run ID")
    parser.add_argument("--output", type=Path, default=Path("evaluation_1000/output"))
    args = parser.parse_args()
    run_ids = run_names(args.root, args.runs)
    if not run_ids:
        parser.error("No runs found. Check --root and --runs")
    if args.runs in ("primary", "learning", "all"):
        primary = {f"{kind}_{i:02d}" for kind in ("random", "cluster") for i in range(5)}
        learning = {f"learning_{i:02d}_n{n:03d}" for i in range(5)
                    for n in (25, 50, 100, 150, 700)}
        expected = {"primary": primary, "learning": learning,
                    "all": primary | learning}[args.runs]
        if set(run_ids) != expected:
            missing = sorted(expected - set(run_ids))
            extra = sorted(set(run_ids) - expected)
            parser.error(f"Incomplete run selection: missing={missing[:8]}, extra={extra[:8]}")
    args.output.mkdir(parents=True, exist_ok=True)

    tables = [[], [], [], []]
    audits = []
    import anndata as ad
    pool = ad.read_h5ad(args.root / "pool" / "target_condition_lfc.h5ad", backed="r")
    try:
        for run_id in run_ids:
            run = load_run(args.root, run_id, pool)
            results = evaluate(run)
            for target, value in zip(tables, results[:4]):
                target.append(value)
            audits.append(results[4])
            print(f"PASS {run_id}: RMSE audit max delta {results[4]['max_saved_rmse_discrepancy']:.2e}")
    finally:
        pool.file.close()

    filenames = ("benchmark_rmse.csv", "residual_skill.csv",
                 "interaction_skill.csv", "selected_hyperparameters.csv")
    for frames, name in zip(tables, filenames):
        pd.concat(frames, ignore_index=True).to_csv(args.output / name, index=False)
    residual = pd.concat(tables[1], ignore_index=True)
    interaction = pd.concat(tables[2], ignore_index=True)
    for frame, name in ((residual, "residual_summary.csv"),
                        (interaction, "interaction_summary.csv")):
        for grouping in (["protocol"], ["protocol", "training_size"]):
            suffix = "by_protocol" if len(grouping) == 1 else "by_training_size"
            summarize(frame, grouping).to_csv(args.output / name.replace(".csv", f"_{suffix}.csv"), index=False)
    (args.output / "audit.json").write_text(json.dumps(audits, indent=2) + "\n")
    print(f"\nFinished {len(audits)} runs. Output: {args.output}")
    for name, frame in (("Residual", residual), ("Interaction", interaction)):
        print(f"\n{name} mean skill by protocol (descriptive; no independence assumption):")
        print(summarize(frame, ["protocol"]).to_string(index=False))


if __name__ == "__main__":
    main()
