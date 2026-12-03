"""Summarize training-size experiments from the saved benchmark predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import BASELINE, MODELS, load_run
from .e1_context import evaluate

SIZES = (25, 50, 100, 150, 700)
PARENTS = range(5)


def expected_runs():
    return [f"learning_{parent:02d}_n{size:03d}" for parent in PARENTS for size in SIZES]


def check_family_run(run, families):
    """Check that each parent uses nested training subsets and fixed test data."""
    parent = run.run_id.split("_n")[0]
    if run.protocol != "training_size":
        raise ValueError(f"Unexpected protocol for {run.run_id}: {run.protocol}")
    if run.training_size not in SIZES:
        raise ValueError(f"Unexpected training size for {run.run_id}")
    profiles = list(zip(run.target, run.condition))
    if len(profiles) != len(set(profiles)):
        raise ValueError(f"Repeated test profile for {run.run_id}")
    current = families.get(parent)
    if current is None:
        if run.training_size != SIZES[0]:
            raise ValueError(f"First run in {parent} must use n={SIZES[0]}")
        families[parent] = dict(training_ids=run.training_ids, test_ids=run.test_ids,
                                profile_order=profiles, genes=run.response_genes,
                                observed=run.observed.copy(), weights=run.weights.copy(),
                                sizes=[run.training_size])
        return
    if run.training_size != SIZES[len(current["sizes"])]:
        raise ValueError(f"Missing or out-of-order training size for {parent}")
    if not current["training_ids"].issubset(run.training_ids):
        raise ValueError(f"Training targets are not nested for {parent}")
    if run.test_ids != current["test_ids"]:
        raise ValueError(f"Test targets changed for {parent}")
    if run.response_genes != current["genes"]:
        raise ValueError(f"Response genes changed for {parent}")
    if set(profiles) != set(current["profile_order"]):
        raise ValueError(f"Test profiles changed for {parent}")
    index = {key: i for i, key in enumerate(current["profile_order"])}
    order = [index[key] for key in profiles]
    if not np.array_equal(run.observed, current["observed"][order]):
        raise ValueError(f"Observed test responses changed for {parent}")
    if not np.array_equal(run.weights, current["weights"][order]):
        raise ValueError(f"Test weights changed for {parent}")
    current["training_ids"] = run.training_ids
    current["sizes"].append(run.training_size)


def summarize(table, metric):
    return (table.groupby(["training_size", "model", "condition"], as_index=False)
            .agg(parents=("parent", "nunique"), mean=(metric, "mean"),
                 sd=(metric, "std")))


def paired_model_differences(overall):
    """A-C and B-D test RMSE reductions, plus the rank comparisons."""
    pivot = overall.pivot(index=["parent", "training_size", "condition"],
                          columns="model", values="rmse")
    rows = []
    for (parent, size, cond), scores in pivot.iterrows():
        for first, second in (("A", "C"), ("B", "D"), ("A", "B"), ("C", "D")):
            rows.append({"parent": parent, "training_size": size,
                         "condition": cond, "comparison": f"{first}-{second}",
                         "rmse_improvement": scores[first] - scores[second]})
    return pd.DataFrame(rows)


def build(root, output):
    wanted = expected_runs()
    missing = [run for run in wanted if not all((root / "runs" / run / f).is_file()
               for f in ("complete.json", "evaluation_predictions.h5ad", "metrics.csv", "selected_models.json"))]
    if missing:
        raise FileNotFoundError(f"Missing inputs for {len(missing)} learning runs. First missing: {missing[:5]}")
    pool_file = root / "pool" / "target_condition_lfc.h5ad"
    if not pool_file.is_file():
        raise FileNotFoundError(pool_file)
    families = {}
    metrics = [[], [], [], []]
    audits = []
    import anndata as ad
    pool = ad.read_h5ad(pool_file, backed="r")
    try:
        for run_id in wanted:
            run = load_run(root, run_id, pool)
            check_family_run(run, families)
            reports = evaluate(run)
            parent = run_id.split("_n")[0]
            for frame_list, frame in zip(metrics, reports[:4]):
                frame = frame.copy()
                frame["parent"] = parent
                frame_list.append(frame)
            audits.append(reports[4])
            print(f"PASS {run_id}: RMSE max delta {reports[4]['max_saved_rmse_discrepancy']:.2e}")
    finally:
        pool.file.close()
    if len(families) != len(PARENTS) or any(f["sizes"] != list(SIZES) for f in families.values()):
        raise ValueError("Incomplete learning-curve families")
    output.mkdir(parents=True, exist_ok=True)
    overall, residual, interaction, selection = [pd.concat(group, ignore_index=True) for group in metrics]
    for frame, name in ((overall, "e3_rmse_by_run.csv"),
                        (residual, "e3_residual_by_run.csv"),
                        (interaction, "e3_interaction_by_run.csv"),
                        (selection, "e3_selected_hyperparameters.csv")):
        frame.to_csv(output / name, index=False)
    for frame, metric, name in ((overall, "rmse", "e3_rmse_summary.csv"),
                                (residual, "skill_vs_mean", "e3_residual_summary.csv"),
                                (interaction, "skill_vs_mean", "e3_interaction_summary.csv")):
        summary = summarize(frame, metric)
        if (summary.parents != 5).any():
            raise ValueError(f"Incomplete parent coverage in {name}")
        summary.to_csv(output / name, index=False)
    paired = paired_model_differences(overall)
    paired.to_csv(output / "e3_paired_rmse_by_run.csv", index=False)
    paired.groupby(["training_size", "condition", "comparison"], as_index=False).agg(
        parents=("parent", "nunique"), mean_improvement=("rmse_improvement", "mean"),
        sd_improvement=("rmse_improvement", "std")
    ).to_csv(output / "e3_paired_rmse_summary.csv", index=False)
    (output / "e3_audit.json").write_text(json.dumps({
        "runs_checked": len(audits), "families_checked": len(PARENTS),
        "training_sizes": list(SIZES), "all_training_sets_nested": True,
        "heldout_targets_and_observations_fixed_within_family": True,
        "metric_audits": audits,
    }, indent=2) + "\n")
    print(f"\nFinished {len(audits)} learning runs (5 families). Output: {output}")
    print("\nOverall residual skill by training size:")
    print(summarize(residual[residual.condition == "All"], "skill_vs_mean").to_string(index=False))
    print("\nCentered interaction skill by training size:")
    print(summarize(interaction, "skill_vs_mean").to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation_1000/output/learning"))
    args = parser.parse_args()
    build(args.root.expanduser(), args.output)


if __name__ == "__main__":
    main()
