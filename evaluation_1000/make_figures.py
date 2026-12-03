"""Check saved E1-E4 CSV outputs and generate presentation figures."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ("training_condition_mean", "A", "B", "C", "D")
PRIMARY = {f"{kind}_{i:02d}" for kind in ("random", "cluster") for i in range(5)}
LEARNING = {f"learning_{i:02d}_n{n:03d}" for i in range(5)
            for n in (25, 50, 100, 150, 700)}
PROTOCOLS = ("random_holdout", "cluster_holdout")
CONTRASTS = ("Stim8hr-Rest", "Stim48hr-Rest")
MODEL_LABELS = {"training_condition_mean": "Mean", "A": "A", "B": "B", "C": "C", "D": "D"}
COLORS = {"training_condition_mean": "#5c6470", "A": "#b25d5b", "B": "#df9c63",
          "C": "#39849a", "D": "#5b69af"}


def read_csv(path, columns):
    if not path.is_file():
        raise FileNotFoundError(f"Required input missing: {path}")
    frame = pd.read_csv(path)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {sorted(missing)}")
    return frame


def check_rows(frame, runs, models, conditions, label):
    """Fail on incomplete runs, repeated rows, or unexpected categories."""
    expected = {(r, m, c) for r in runs for m in models for c in conditions}
    actual = list(zip(frame.run_id.astype(str), frame.model.astype(str), frame.condition.astype(str)))
    if len(actual) != len(set(actual)):
        raise ValueError(f"Duplicate {label} rows")
    if set(actual) != expected:
        missing = sorted(expected - set(actual))
        extra = sorted(set(actual) - expected)
        raise ValueError(f"{label} row mismatch: missing={missing[:3]} extra={extra[:3]}")
    if any(not np.isfinite(frame[col]).all() for col in ("rmse",) if col in frame):
        raise ValueError(f"Non-finite RMSE in {label}")


def mean_sd(frame, group, field):
    grouped = frame.groupby(group, dropna=False)[field].agg(["mean", "std", "count"])
    return grouped


def load_inputs(base):
    e1 = base / "primary"
    e2 = base / "e2_primary"
    e3 = base / "learning"
    e4 = base / "e4_primary"
    files = {
        "rmse": (e1 / "benchmark_rmse.csv", ("run_id", "protocol", "model", "condition", "rmse")),
        "residual": (e1 / "residual_skill.csv", ("run_id", "protocol", "model", "condition", "skill_vs_mean")),
        "interaction": (e1 / "interaction_skill.csv", ("run_id", "protocol", "model", "condition", "skill_vs_mean", "observed_rms")),
        "e3_rmse": (e3 / "e3_rmse_by_run.csv", ("run_id", "parent", "training_size", "model", "condition", "rmse")),
        "e3_residual": (e3 / "e3_residual_by_run.csv", ("run_id", "parent", "training_size", "model", "condition", "skill_vs_mean")),
        "e3_interaction": (e3 / "e3_interaction_by_run.csv", ("run_id", "parent", "training_size", "model", "condition", "skill_vs_mean")),
        "e4": (e4 / "e4_rank_curves_by_run.csv", ("run_id", "protocol", "rank", "train_explained_fraction", "test_oracle_explained_fraction", "test_projected_c_skill")),
        "e4_selection": (e4 / "e4_selected_ranks.csv", ("run_id", "protocol", "b_selected_rank", "d_selected_rank")),
        "e1_selection": (e1 / "selected_hyperparameters.csv", ("run_id", "protocol", "model", "ridge_strength", "rank")),
        "e3_selection": (e3 / "e3_selected_hyperparameters.csv", ("run_id", "parent", "training_size", "model", "ridge_strength", "rank")),
        "go": (e2 / "e2_go_by_run.csv", ("run_id", "protocol", "condition", "go_category", "n_targets", "skill_C", "skill_D")),
        "novelty": (e2 / "e2_novelty_quartiles_by_run.csv", ("run_id", "protocol", "condition", "novelty_quartile", "n_targets", "skill_C", "skill_D")),
    }
    return {key: read_csv(*args) for key, args in files.items()}


def audit(inputs):
    rmse, residual, interaction = (inputs[k] for k in ("rmse", "residual", "interaction"))
    all_conditions = ("All", "Rest", "Stim8hr", "Stim48hr")
    check_rows(rmse, PRIMARY, MODELS, all_conditions, "E1 RMSE")
    check_rows(residual, PRIMARY, ("A", "B", "C", "D"), all_conditions, "E1 residual")
    check_rows(interaction, PRIMARY, ("A", "B", "C", "D"), CONTRASTS, "E1 interaction")
    for key in ("e3_rmse", "e3_residual", "e3_interaction"):
        subset = inputs[key]
        check_rows(subset, LEARNING, MODELS if key == "e3_rmse" else ("A", "B", "C", "D"),
                   CONTRASTS if key == "e3_interaction" else all_conditions, key)
        for run_id in LEARNING:
            rows = subset[subset.run_id == run_id]
            n = int(run_id.split("_n")[1]); parent = run_id.split("_n")[0]
            if not ((rows.training_size == n) & (rows.parent == parent)).all():
                raise ValueError(f"Incorrect parent or training size in {key}/{run_id}")
    # The n=700 learning runs are the same random parent splits as E1.
    a = rmse[(rmse.protocol == "random_holdout")].copy()
    b = inputs["e3_rmse"][inputs["e3_rmse"].training_size == 700].copy()
    a["parent"] = a.run_id.str.replace("random_", "learning_", regex=False)
    a["parent"] = a["parent"].str.replace(r"^(learning_\d\d)$", r"\1", regex=True)
    joined = a.merge(b, on=["parent", "model", "condition"], validate="one_to_one", suffixes=("_e1", "_e3"))
    if len(joined) != 5 * len(MODELS) * len(all_conditions):
        raise ValueError("E1/E3 random n=700 cross-check is incomplete")
    max_delta = float(np.max(abs(joined.rmse_e1 - joined.rmse_e3)))
    if max_delta > 1e-9:
        raise ValueError(f"E1 and E3(n=700) RMSE differ: {max_delta}")
    for key, expected_runs in (("e1_selection", PRIMARY), ("e3_selection", LEARNING)):
        frame = inputs[key]
        rows = list(zip(frame.run_id, frame.model))
        expected = {(r, m) for r in expected_runs for m in ("A", "B", "C", "D")}
        if set(rows) != expected or len(rows) != len(expected):
            raise ValueError(f"Incomplete or duplicate selected hyperparameters: {key}")
    e4 = inputs["e4"]
    expected_e4 = {(r, k) for r in PRIMARY for k in (4, 8, 16, 32)}
    pairs_e4 = list(zip(e4.run_id, e4["rank"]))
    if len(pairs_e4) != len(set(pairs_e4)) or set(pairs_e4) != expected_e4:
        raise ValueError("E4 has incomplete or repeated rank curves")
    if set(inputs["e4_selection"].run_id) != PRIMARY or len(inputs["e4_selection"]) != 10:
        raise ValueError("E4 rank selection does not cover all ten runs")
    for key, group in (("go", "go_category"), ("novelty", "novelty_quartile")):
        frame = inputs[key]
        if set(frame.run_id) != PRIMARY:
            raise ValueError(f"Incomplete E2 {key} runs")
        check = frame[frame.condition == "All"].groupby("run_id").n_targets.sum()
        if set(check.index) != PRIMARY or not np.all(check.to_numpy() == 150):
            raise ValueError(f"E2 {key} groups do not cover 150 test targets per run")
        if frame.duplicated(["run_id", "condition", group]).any():
            raise ValueError(f"Duplicate E2 {key} group rows")
    for key, frame in inputs.items():
        numeric = frame.select_dtypes(include="number")
        # Not all columns must be finite (e.g. metadata may have missing values).
        metrics = [c for c in numeric if c.startswith(("skill_", "test_", "train_")) or c == "rmse"]
        if metrics and not np.isfinite(numeric[metrics].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite metric in {key}")
    return {"primary_runs": 10, "learning_runs": 25, "e4_runs": 10,
            "e2_runs": 10, "max_e1_vs_e3_n700_rmse_difference": max_delta,
            "source": "Existing E1–E4 output CSVs, no model fitting"}


def finish(fig, name, output):
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def set_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 11, "figure.dpi": 120})


def paired_rmse_improvements(rmse):
    """Positive values mean that the second model has lower RMSE on the same split."""
    overall = rmse[rmse.condition == "All"]
    wide = overall.pivot(index=["run_id", "protocol"], columns="model", values="rmse")
    return pd.DataFrame({
        "A to C": wide["A"] - wide["C"],
        "B to D": wide["B"] - wide["D"],
        "Mean to C": wide["training_condition_mean"] - wide["C"],
        "Mean to D": wide["training_condition_mean"] - wide["D"],
    }, index=wide.index).reset_index()


def plot_context(inputs, output):
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5), gridspec_kw={"width_ratios": [1.25, 1, 1.15]})
    gains = paired_rmse_improvements(inputs["rmse"])
    comparisons = ("A to C", "B to D", "Mean to C", "Mean to D")
    labels = ("A − C", "B − D", "Mean − C", "Mean − D")
    for protocol, offset, marker, color in (
        ("random_holdout", -0.11, "o", "#256f83"),
        ("cluster_holdout", 0.11, "s", "#ba7854"),
    ):
        rows = gains[gains.protocol == protocol]
        values = [rows[c].mean() for c in comparisons]
        errors = [rows[c].std(ddof=1) for c in comparisons]
        axes[0].errorbar(np.arange(4) + offset, values, yerr=errors, fmt=marker,
                         color=color, capsize=3, markersize=6,
                         label="Random" if protocol == "random_holdout" else "Cluster")
    axes[0].axhline(0, color="#555555", linewidth=0.9)
    axes[0].set_xticks(np.arange(4), labels)
    axes[0].set_ylabel("Paired RMSE reduction")
    axes[0].set_title("A  |  Paired accuracy improvement")
    axes[0].legend(frameon=False, fontsize=9)

    residual = inputs["residual"]
    residual = residual[residual.condition == "All"]
    interaction = inputs["interaction"]
    for ax, frame, conditions, title in (
        (axes[1], residual, ("All",), "B  |  Residual skill"),
        (axes[2], interaction, CONTRASTS, "C  |  Interaction skill"),
    ):
        for protocol, shift, marker in (
            ("random_holdout", -0.11, "o"),
            ("cluster_holdout", 0.11, "s"),
        ):
            for j, condition in enumerate(conditions):
                for m, model in enumerate(("C", "D")):
                    values = frame[(frame.protocol == protocol) &
                                   (frame.condition == condition) &
                                   (frame.model == model)].skill_vs_mean
                    x = j * 2.6 + m + shift
                    ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt=marker,
                                color=COLORS[model], capsize=2, markersize=6)
        ax.axhline(0, color="#555555", linewidth=0.9)
        ax.set_title(title)
        ax.set_ylabel("1 − MSE(model) / MSE(mean)")
        if len(conditions) == 1:
            ax.set_xticks([0, 1], ["C", "D"])
        else:
            ax.set_xticks([0.5, 3.1], ["Stim8h − Rest", "Stim48h − Rest"])
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
    fig.suptitle("Context-specific mean gains vs. perturbation-specific prediction", fontsize=12)
    fig.text(0.5, 0.015,
             "Paired within split (n=5 per protocol). Points show split means ± SD, not confidence intervals. "
             "Positive RMSE reduction favors the second model.",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.085, 1, 0.93), w_pad=2.6)
    finish(fig, "figure1_context", output)


def plot_learning(inputs, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    tables = ((inputs["e3_rmse"], "rmse", "Overall held-out RMSE", "A  ·  Absolute accuracy"),
              (inputs["e3_residual"], "skill_vs_mean", "Skill vs train-condition mean", "B  ·  Perturbation-specific skill"))
    for ax, (frame, metric, ylabel, title) in zip(axes, tables):
        frame = frame[frame.condition == "All"]
        models = MODELS if metric == "rmse" else ("C", "D")
        for model in models:
            selected = frame[frame.model == model]
            stats = mean_sd(selected, "training_size", metric).sort_index()
            ax.errorbar(stats.index.to_numpy(), stats["mean"].to_numpy(),
                        yerr=stats["std"].to_numpy(), marker="o", markersize=4,
                        capsize=2, color=COLORS[model], label=MODEL_LABELS[model])
        if metric != "rmse":
            ax.axhline(0, lw=0.8, color="#444444")
        ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xlabel("Number of training targets")
        ax.set_xscale("log")
        ax.set_xlim(22, 830)
        ax.set_xticks([25, 50, 100, 150, 700])
        ax.set_xticklabels(["25", "50", "100", "150", "700"])
        ax.minorticks_off()
        ax.legend(frameon=False, ncol=3, fontsize=9)
    fig.suptitle("Training-size analysis · same held-out targets within each parent split", fontsize=12)
    fig.text(0.5, -0.01, "Five nested parent splits; bars show split SD, not CI. Mean baseline changes with training size; x-axis is logarithmic.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    finish(fig, "figure2_learning", output)


def plot_low_rank(inputs, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    frame = inputs["e4"]
    for protocol, line in (("random_holdout", "-"), ("cluster_holdout", "--")):
        subset = frame[frame.protocol == protocol]
        for col, label, color in (("train_explained_fraction", "Train reconstruction", COLORS["C"]),
                                  ("test_oracle_explained_fraction", "Test oracle projection", COLORS["D"])):
            stat = mean_sd(subset, "rank", col).sort_index()
            axes[0].errorbar(stat.index.to_numpy(), stat["mean"].to_numpy(),
                             yerr=stat["std"].to_numpy(), linestyle=line, color=color,
                             marker="o", capsize=2, label=f"{label} ({'random' if line == '-' else 'cluster'})")
        stat = mean_sd(subset, "rank", "test_projected_c_skill").sort_index()
        axes[1].errorbar(stat.index.to_numpy(), stat["mean"].to_numpy(),
                         yerr=stat["std"].to_numpy(), linestyle=line, color=COLORS["C"],
                         marker="o", capsize=2, label="Random" if line == "-" else "Cluster")
    axes[0].set_title("A  |  Reconstruction (uses observed responses)")
    axes[0].set_ylabel("Weighted residual variance explained")
    axes[1].set_title("B  |  Prediction (uses saved model C)")
    axes[1].set_ylabel("1 − MSE(projected C) / MSE(mean)")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
    axes[1].axhline(0, color="#444444", lw=0.8)
    for ax in axes:
        ax.set_xlabel("Response basis rank K")
        ax.set_xticks([4, 8, 16, 32]); ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Response reconstruction is not held-out prediction", fontsize=12)
    fig.text(0.5, -0.01, "Left: test oracle projects observed responses (not prediction). Right: saved C predictions projected onto the train-only SVD basis. Split SD, not CI.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    finish(fig, "figure3_low_rank", output)


def plot_subgroups(inputs, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, key, category, order, title in (
        (axes[0], "go", "go_category", ("low", "medium", "high"), "A  ·  GO Slim annotation breadth"),
        (axes[1], "novelty", "novelty_quartile", ("Q1_nearest", "Q2", "Q3", "Q4_farthest"), "B  ·  Embedding novelty")):
        frame = inputs[key]
        frame = frame[(frame.condition == "All") & frame[category].isin(order)]
        xs = np.arange(len(order))
        for model, offset in (("C", -0.18), ("D", 0.18)):
            for protocol, marker, shift in (("random_holdout", "o", -0.07), ("cluster_holdout", "s", 0.07)):
                chosen = frame[frame.protocol == protocol]
                means, sds = [], []
                for cat in order:
                    values = chosen[chosen[category] == cat][f"skill_{model}"]
                    means.append(values.mean()); sds.append(values.std(ddof=1))
                ax.errorbar(xs + offset + shift, means, yerr=sds, fmt=marker,
                            color=COLORS[model], capsize=2, markersize=5,
                            label=f"{model} {protocol.split('_')[0]}")
        ax.axhline(0, color="#444444", lw=0.8)
        ax.set_title(title); ax.set_ylabel("MSE skill vs mean baseline")
        ax.set_xticks(xs, [s.replace("_", " ") for s in order]); ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("Exploratory target subgroups · baseline-relative prediction skill", fontsize=12)
    fig.text(0.5, -0.01, "Quartiles are run-relative; GO counts vary by subgroup. Error bars show split SD, not CI.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    finish(fig, "supplement_e2_subgroups", output)


def write_report(inputs, checks, output):
    rmse = inputs["rmse"].query("condition == 'All'")
    inter = inputs["interaction"]
    for key, expected_runs in (("e1_selection", PRIMARY), ("e3_selection", LEARNING)):
        frame = inputs[key]
        rows = list(zip(frame.run_id, frame.model))
        expected = {(r, m) for r in expected_runs for m in ("A", "B", "C", "D")}
        if set(rows) != expected or len(rows) != len(expected):
            raise ValueError(f"Incomplete or duplicate selected hyperparameters: {key}")
    e4 = inputs["e4"]
    go = inputs["go"].query("condition == 'All'")
    lines = ["# Evaluation figure audit", "", "Generated directly from local E1–E4 CSV outputs. No models were fitted.", "",
             "## Integrity checks", "", f"- E1 primary runs: {checks['primary_runs']}",
             f"- E3 learning runs: {checks['learning_runs']}",
             f"- E4 runs: {checks['e4_runs']}",
             f"- E2 runs: {checks['e2_runs']}",
             f"- E1 vs E3 n=700 maximum RMSE difference: {checks['max_e1_vs_e3_n700_rmse_difference']:.3e}", "",
             "## Overall RMSE, mean ± split SD", "", "| Holdout | Model | Mean | Split SD |", "|---|---|---:|---:|"]
    for protocol in PROTOCOLS:
        for model in MODELS:
            z = rmse[(rmse.protocol == protocol) & (rmse.model == model)].rmse
            lines.append(f"| {protocol} | {model} | {z.mean():.6f} | {z.std(ddof=1):.6f} |")
    gains = paired_rmse_improvements(inputs["rmse"])
    lines += ["", "## Paired overall RMSE reduction (first minus second model)", "",
              "Positive values mean improvement. The difference is computed within each held-out split.", "",
              "| Holdout | Comparison | Mean reduction | Split SD |",
              "|---|---|---:|---:|"]
    for protocol in PROTOCOLS:
        rows = gains[gains.protocol == protocol]
        for comparison in ("A to C", "B to D", "Mean to C", "Mean to D"):
            z = rows[comparison]
            lines.append(f"| {protocol} | {comparison} | {z.mean():.6f} | {z.std(ddof=1):.6f} |")
    lines += ["", "## Centered interaction skill, mean ± split SD", "", "| Holdout | Contrast | Model | Mean | Split SD |", "|---|---|---|---:|---:|"]
    for protocol in PROTOCOLS:
        for cond in CONTRASTS:
            for model in ("C", "D"):
                z = inter[(inter.protocol == protocol) & (inter.condition == cond) & (inter.model == model)].skill_vs_mean
                lines.append(f"| {protocol} | {cond} | {model} | {z.mean():.6f} | {z.std(ddof=1):.6f} |")
    lines += ["", "## E4 rank 32", "", "| Holdout | Train explained | Test oracle explained | Projected-C skill |", "|---|---:|---:|---:|"]
    for protocol in PROTOCOLS:
        z = e4[(e4.protocol == protocol) & (e4["rank"] == 32)]
        lines.append(f"| {protocol} | {z.train_explained_fraction.mean():.6f} | {z.test_oracle_explained_fraction.mean():.6f} | {z.test_projected_c_skill.mean():.6f} |")
    lines += ["", "## E2 subgroup target counts (mean per run)", "", "| Holdout | GO breadth | Mean test targets |", "|---|---|---:|"]
    for protocol in PROTOCOLS:
        for category in sorted(go.go_category.dropna().unique()):
            z = go[(go.protocol == protocol) & (go.go_category == category)]
            lines.append(f"| {protocol} | {category} | {z.n_targets.mean():.1f} |")
    lines += ["", "## Validation-selected regularization (E1)", "",
              "| Holdout | Model | Ridge strength | Runs selecting strength |",
              "|---|---|---:|---:|"]
    hp = inputs["e1_selection"]
    strengths = hp.groupby(["protocol", "model", "ridge_strength"]).size().rename("runs")
    for (protocol, model, strength), count in strengths.items():
        lines.append(f"| {protocol} | {model} | {strength:g} | {count} |")
    lines += ["", "## Validation-selected ranks (E4 benchmark models)", "",
              "| Holdout | Model | K | Runs selecting K |", "|---|---|---:|---:|"]
    selection = inputs["e4_selection"]
    for protocol in PROTOCOLS:
        for model, key in (("B", "b_selected_rank"), ("D", "d_selected_rank")):
            for k, count in selection[selection.protocol == protocol][key].value_counts().sort_index().items():
                lines.append(f"| {protocol} | {model} | {k} | {count} |")
    lines += ["", "## Interpretation safeguards", "",
              "- Split SD is descriptive; test targets overlap across runs.",
              "- The baseline averages training perturbation LFC within each condition; it is not NTC.",
              "- Centered interaction evaluation uses paired condition contrasts, not the overall RMSE weighting unit.",
              "- Oracle reconstruction uses observed held-out responses and is not a deployable predictor.",
              "- Projected-C is a projection of existing saved predictions, not a separately selected model.",
              "- Ranks shown are post-hoc diagnostics; test performance was not used for K selection.",
              "- GO Slim breadth is annotation breadth, not biological complexity.",
              "- Cluster and random holdouts have different test compositions.",
              "- No biological noise floor or independent replicate CI is estimated.", ""]
    (output / "figure_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("evaluation_1000/output"),
                        help="Directory containing primary/, learning/, e2_primary/, e4_primary/")
    parser.add_argument("--output", type=Path, default=Path("evaluation_1000/output/figures"))
    args = parser.parse_args()
    inputs = load_inputs(args.inputs.expanduser())
    checks = audit(inputs)
    args.output.mkdir(parents=True, exist_ok=True)
    set_style()
    plot_context(inputs, args.output)
    plot_learning(inputs, args.output)
    plot_low_rank(inputs, args.output)
    plot_subgroups(inputs, args.output)
    write_report(inputs, checks, args.output)
    (args.output / "figure_audit.json").write_text(json.dumps(checks, indent=2) + "\n")
    print("PASS: E1–E4 inputs and cross-evaluation checks")
    print(f"Saved 4 PNGs, 4 PDFs, figure_audit.md and figure_audit.json to {args.output}")


if __name__ == "__main__":
    main()
