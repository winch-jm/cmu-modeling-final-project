# Evaluation of the 1,000-target Perturb-seq benchmark

This directory is independent of the older `evaluation/` code. It reads the
saved A-D predictions and benchmark metadata; **it does not retrain any models**.

## Scope

E1 evaluates the five random and five cluster holdouts, including model RMSE,
residual prediction and centered condition interactions. E3 evaluates the 25
nested learning runs (five parent splits, five training sizes each). E3 also
checks that held-out targets, observations and weights are identical within
each parent and that training subsets are nested.

E2 target-group analysis and E4 response reconstruction are also included. E2
uses saved test predictions, target annotations, and original-embedding novelty
metadata; it does not refit models.

## Files expected

The `--root` directory is typically
`results/perturbseq_protocols_pca32_1000` and must contain:

- `pool/target_condition_lfc.h5ad`
- `runs/<run_id>/complete.json`
- `runs/<run_id>/selected_models.json`
- `runs/<run_id>/metrics.csv`
- `runs/<run_id>/evaluation_predictions.h5ad`

Do not commit the benchmark archive or `.h5ad` files. The input `complete.json`
is the source of the **run-specific** target partition. The `pool.obs['split']`
and `original_split` fields are not substitutes for the run partition.

## Local setup (Mac)

From the repository root:

```bash
conda create -n perturb-eval python=3.11 -y
conda activate perturb-eval
python -m pip install -r evaluation_1000/requirements.txt
python -m unittest discover -s evaluation_1000/tests -v
```

To evaluate one run first:

```bash
python -m evaluation_1000.e1_context \
  --root ~/Downloads/results/perturbseq_protocols_pca32_1000 \
  --runs cluster_00 \
  --output evaluation_1000/output/cluster_00
```

After this passes, evaluate the primary random/cluster holdouts:

```bash
python -m evaluation_1000.e1_context \
  --root ~/Downloads/results/perturbseq_protocols_pca32_1000 \
  --runs primary \
  --output evaluation_1000/output/primary
```

For the nested learning runs, use `--runs learning`. Use `--runs all` to
process all 35 runs, if the archive has been fully extracted. The path passed
to `--root` can be anywhere; there is no need to move data into the repository.

## Checks before writing output

Each run must pass these checks:

1. Disjoint train, validation and test target IDs from `complete.json`.
2. Three observed conditions per test target, with a unique row for each pair.
3. Matching response-gene order and observed LFC rows in the pool and predictions.
4. Valid positive profile weights and finite predictions.
5. Recomputed saved benchmark test RMSE within `1e-5` for A-D and the
   training-condition mean baseline, overall and per condition.

The program stops on a failed check; it does not silently skip a bad run.

## Metrics

**Overall RMSE:** square root of the `profile_weight`-weighted mean of
per-profile, across-gene MSE. The arithmetic mean of per-target RMSEs is
*not* this metric.

**Residuals:** the training-only condition-by-response-gene mean is removed
from truth and predictions. For any model, residual skill is
`1 - model_MSE / condition_mean_baseline_MSE` on exactly the same observations
and weights. It is the benchmark baseline-relative MSE skill expressed in
centered coordinates, not an independent performance statistic.

**Centered interactions:** for each target and Stim8hr/Stim48hr contrast,
subtract the Rest response and then subtract the train-only condition mean
shift. Pair weights are the arithmetic mean of the two profile weights, as
in the verified single-run prototype. Rest itself is **not** inserted as a
zero-valued third contrast. A/B predict a constant response across conditions;
in centered interaction coordinates their prediction is `-mean_shift`, not
zero. C/D are allowed to predict interactions.

A skill of zero matches the training-condition mean baseline; negative skill
is worse. Observed RMS is also reported so that a near-zero denominator is
not silently interpreted as strong evidence. Neither replicate noise nor
uncertainty in the biological signal is estimated in this analysis.

## Output

`benchmark_rmse.csv`, `residual_skill.csv`, `interaction_skill.csv`,
`selected_hyperparameters.csv`, summary CSVs, and `audit.json` are written
under the chosen output directory. Output summaries use the sample SD across
runs, not a biological-replicate CI. Because test targets recur across splits,
these run summaries are descriptive, not independent significance tests.

The summary files generated for learning runs are descriptive across the
nested runs. Compare training sizes within the same parent split before
making sample-efficiency claims.

## Limitations

The 1,500-gene response panel was selected before benchmark resplitting,
so results are conditional on that panel. Cluster holdouts exclude oversized
clusters and should not be treated as a pure causal estimate of OOD difficulty.
A low centered-interaction skill does not establish that biological
interactions are absent: guide/donor replicate noise is not separated here.

## Status

The project team successfully audited all ten E1 primary runs, all 25 E3
learning runs, and all ten E4 primary runs against saved benchmark RMSE values.
E2 has passed unit tests but still needs to run against the local benchmark.

## E3: training-data scarcity

After extracting the learning-run inputs, run from the repository root:

```bash
python -m evaluation_1000.e3_data_scarcity \
  --root ~/Downloads/results/perturbseq_protocols_pca32_1000 \
  --output evaluation_1000/output/learning
```

E3 **requires all 25 learning runs** and stops if any required input is
missing. It does not retrain or tune models. It reuses the E1 RMSE audit and
residual/interaction metrics, then summarizes learning curves across the five
parent splits. Differences between A/C, B/D, A/B and C/D are computed within
the same parent split and training size. Each training size has a different
train-only condition-mean baseline; compare absolute RMSE alongside residual
skill, not residual skill alone.

Outputs include:

- `e3_rmse_by_run.csv` and `e3_rmse_summary.csv`
- `e3_residual_by_run.csv` and `e3_residual_summary.csv`
- `e3_interaction_by_run.csv` and `e3_interaction_summary.csv`
- `e3_paired_rmse_by_run.csv` and `e3_paired_rmse_summary.csv`
- `e3_selected_hyperparameters.csv` and `e3_audit.json`

The five parent splits are not independent biological replicates. Their
sample SD is a descriptive measure of variation across resamplings. The
response panel remains fixed, and increasing training size cannot isolate
whether limitations stem from embedding information, model specification,
or noisy experimental response measurements.

## E4 — Low-rank representation and held-out prediction

The E4 analysis is separate from the low-rank basis used to fit benchmark models B/D. The benchmark uses an SVD of a regularized regression cross-product; E4 uses an SVD of **condition-mean-centered training responses**. These are different objects.

For each primary run, E4 computes a shared response basis using only that run's 700 training targets. The SVD incorporates the saved `profile_weight` values. We compare ranks 4, 8, 16, and 32:

- **Train reconstruction:** Fraction of weighted training residual MSE captured by the basis.
- **Test oracle reconstruction:** Project the *observed test responses* onto the fixed training basis. This is a representation diagnostic, **not a usable test prediction**.
- **Test embedding-based prediction:** Project the existing validation-selected model C predictions onto the training basis. Because ridge regression is linear in its response matrix, this is equivalent to fitting model C's ridge mapping to coefficients in that fixed basis with the same regularization and intercept treatment. It does **not** fit or select new model parameters from test observations.
- **Existing C/D:** Saved predictions are included as reference curves; their basis comes from the benchmark regression objective, not the E4 response SVD.

All rank curves are **post hoc diagnostic plots**. Do not pick a new best rank using test performance or present the oracle curve as genuine prediction. The original B/D ranks were selected on validation data and are reported separately. A strong oracle reconstruction combined with weak projected-C prediction suggests a possible embedding-to-activity bottleneck, but does not establish the cause: measurement error and linear-model assumptions remain alternatives.

Use the repository at `~/cmu-modeling-final-project`, **not** `~/Downloads/cmu-modeling-final-project`. The benchmark data stay outside the repository in `~/Downloads/results/perturbseq_protocols_pca32_1000`.

From the repository root:

```bash
conda activate perturb-eval
python -m unittest discover -s evaluation_1000/tests -v

# First inspect one existing cluster run.
python -m evaluation_1000.e4_low_rank \
  --root ~/Downloads/results/perturbseq_protocols_pca32_1000 \
  --runs cluster_00 \
  --output evaluation_1000/output/e4_cluster_00

# When the single-run outputs are validated, run all ten primary runs.
python -m evaluation_1000.e4_low_rank \
  --root ~/Downloads/results/perturbseq_protocols_pca32_1000 \
  --output evaluation_1000/output/e4_primary
```

Outputs: `e4_rank_curves_by_run.csv`, `e4_rank_curves_summary.csv`, `e4_selected_ranks.csv`, and `e4_audit.json`. Do not commit the local `output/` folder before reviewing its contents and deciding which small results belong in the repository.


## E2 — GO breadth and embedding-space novelty

E2 reuses the saved A–D predictions and train-only condition means. It evaluates
variation in **baseline-relative predictive performance**, not just raw RMSE.
The response panel, weights, and predictions are unchanged. No retraining or
new hyperparameter selection occurs.

The GO categories use `pool.obs["go_breadth_category"]`. GO Slim term count is
annotation breadth, **not** an estimate of biological complexity or pathway
out-of-distribution generalization. Unrecognized or missing categories remain
separate as `unannotated`.

Embedding novelty is the cosine distance to the nearest training target in the
**original pretrained embedding space**. The saved run files contain
`nearest_training_cosine_similarity`, so E2 computes distance as `1 - similarity`.
It checks that exactly the run's test targets are represented. Novelty quartiles
are defined *within each run*; they are descriptive and cannot isolate the
causal effect of distribution shift. Spearman correlations are also calculated
within runs; do not interpret them as independent biological-replicate tests.

For every target and condition, E2 first computes model and mean-baseline MSE
on the exact saved observations. Subgroup RMSE and MSE skill are then obtained
by pooling weighted squared errors, **not** by averaging target RMSE or
individual target skill ratios. A run-level check confirms that target-level
pooled errors reproduce the full benchmark error.

From the repository root, `~/cmu-modeling-final-project`:

```bash
cd ~/cmu-modeling-final-project
conda activate perturb-eval
python -m unittest discover -s evaluation_1000/tests -v

python -m evaluation_1000.e2_generalization \
  --root ~/Downloads/results/perturbseq_protocols_pca32_1000 \
  --output evaluation_1000/output/e2_primary
```

E2 requires all 10 primary runs, their `test_embedding_novelty.csv` files, and
the same pool file used for E1. If the novelty files are unavailable, `--skip-novelty`
computes GO analysis only, without changing the primary benchmark.

Outputs include `e2_per_target_errors.csv`, `e2_go_by_run.csv`,
`e2_go_summary.csv`, `e2_go_unique_test_targets.csv`,
`e2_novelty_quartiles_by_run.csv`, `e2_novelty_quartiles_summary.csv`,
`e2_novelty_spearman_by_run.csv`, and `e2_audit.json`.

**Interpretation:** compare subgroup MSE skill and paired RMSE improvement on the
same test targets. Raw RMSE may vary because some groups have larger response
magnitudes. Random and cluster holdouts have different test compositions;
no observed difference is a pure estimate of out-of-distribution difficulty.
Some targets reappear across runs, so split means and SDs are descriptive.

## Figures and final CSV checks

`make_figures.py` uses **only the saved E1–E4 CSV outputs**. It does not read
H5AD matrices or fit a model. Run it from the repository root:

```bash
cd ~/cmu-modeling-final-project
conda activate perturb-eval
python -m pip install -r evaluation_1000/requirements.txt
python -m unittest discover -s evaluation_1000/tests -v

python -m evaluation_1000.make_figures \
  --inputs evaluation_1000/output \
  --output evaluation_1000/output/figures
```

The input directory must already contain the outputs at exactly these paths:

```text
evaluation_1000/output/
  primary/       # E1 primary (10 runs)
  learning/      # E3 (25 runs)
  e4_primary/    # E4 (10 runs)
  e2_primary/    # E2 (10 runs)
```

The script verifies that every expected run/model/condition is present once,
E2 subgroups cover all 150 test targets per run, and E3's n=700 held-out RMSE
agrees with the equivalent E1 random split. It also audits hyperparameter
selection tables. Missing or inconsistent results raise an error instead of
producing partial figures.

Generated files:

- `figure1_context.png/pdf` — primary overall RMSE, C/D residual skill, centered interactions.
- `figure2_learning.png/pdf` — absolute RMSE and C/D skill by training-set size.
- `figure3_low_rank.png/pdf` — train reconstruction, test oracle reconstruction, projected-C skill (separate units).
- `supplement_e2_subgroups.png/pdf` — GO annotation breadth and embedding novelty.
- `figure_audit.md` — automatically populated source-backed numeric tables,
  selected ridge strength and rank distributions, and interpretation caveats.
- `figure_audit.json` — file and cross-evaluation validation record.

Points show **means across five splits**; error bars show split SD and must
not be presented as confidence intervals. The figures are diagnostics for a
fixed 1,500-gene response panel, not a claim about biological noise or
mechanisms. Test oracle reconstruction is not deployable prediction, and the
rank sweep is not used for model selection.

E1 now requires exactly 10 primary run directories when called with
`--runs primary` (and all 25 learning runs for `--runs learning`), rather than
silently accepting a partial set.

## Presentation figure revision (December 2026)

From the repository root, with the original evaluation CSVs preserved:

```bash
python -m evaluation_1000.make_figures \
  --inputs evaluation_1000/output \
  --output evaluation_1000/output/figures
```

The generator writes four PNG/PDF pairs and `figure_audit.md`/`.json`.
It does not recompute predictions or refit models. Existing figure files
with the same names in `--output` are overwritten.

- Figure 1: paired within-split RMSE reductions `A − C`, `B − D`,
  `mean − C` and `mean − D`, plus residual and centered-interaction skill.
  A positive reduction favors the model after the minus sign.
- Figure 2: training-size learning curves on a logarithmic x-axis;
  test targets are fixed within each parent family.
- Figure 3: observed-response SVD test oracle reconstruction and
  projected saved-model-C prediction are distinct diagnostic tasks.
- Supplement: GO breadth and embedding novelty, unchanged.

All error bars are descriptive standard deviations across five splits,
not independent-replicate confidence intervals. For reproducibility,
archive the original `output/` CSVs separately; do not commit `.h5ad` data.
