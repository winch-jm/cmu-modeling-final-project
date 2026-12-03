# Four embedding-to-response models

Run from the repository root using the `rctd` environment:

```bash
sbatch scripts/train_perturbseq_models.sbatch
# Or, in an allocated session:
python scripts/train_perturbseq_models.py --pca-components 32
```

Inputs are `notebooks/project_data/GWCD4i.pseudobulk_benchmark_subset.h5ad`,
`gene_embeddings.h5ad`, and `splits.csv`. Results go to
`results/pseudobulk_pca32`. The training script refuses to replace an existing
result directory unless `--overwrite` is supplied. Pass `--output-dir` to
create another run. `TrainPerturbSEQModels.ipynb` loads results for plotting.

## Responses and replicates

The pseudobulk `.X` contains raw counts. Each targeting row is normalized to CPM
using its original `.obs['total_counts']`, which includes the full library even
though this saved matrix contains only 1,500 response genes. Controls are pooled
by `10xrun_id`, `donor_id`, and `culture_condition`, summing both their gene
counts and full-library totals. Responses are

```
log2(target_CPM + 1) - log2(matched_control_CPM + 1).
```

These count-derived log ratios differ from the published DE estimates. Changing
the CPM pseudocount changes the response definition; it is fixed before training.
All available target replicates are retained, including their original row QC
flags. Within a target, conditions receive equal weight; within each condition,
donors receive equal weight. Within a donor, guide/run rows are weighted by
`n_cells` as a measurement-precision proxy. Thus a donor with more guides does
not receive more total weight. The objective is also balanced across targets.
The models have no donor covariate: they predict the response shared across
donors, and donor-specific errors are reported separately.

Training on the weighted target-condition mean responses is mathematically
equivalent to fitting the corresponding weighted replicate squared loss, since
the model prediction is identical within each target-condition group. Raw
replicate LFCs, counts, donor names, guide identities, and annotation metadata
are saved in `replicate_lfc_train_validation.h5ad`.

## Inputs and model equations

PCA is fitted on the original embeddings of the **210 unique training targets**,
using 32 components without whitening. Validation and test embeddings do not
influence the PCA mean or components. All models use the same transformed inputs.
The PCA input dimension (32) and reduced response rank K are different settings.

| Model | Equation | Restriction |
|---|---|---|
| A | mu + W e | Shared mapping and intercept across conditions |
| B | mu + V U e | Shared mapping; response rank K |
| C | mu_c + W_c e | Separate mapping and intercept for each condition |
| D | mu_c + V U_c e | Condition-specific U_c; **one shared response basis V** |

All fits use ridge regularization, with unpenalized intercepts. The input design
is centered globally for A/B and within conditions for C/D. The loss is the
normalized weighted sum of squared response errors. The ridge penalty equals
`alpha * mean(diag(X.T W X)) * ||B||_F^2`, where W sums to one; this gives the
dimensionless alpha grid a consistent scale across the two designs.

The reduced-rank ridge solution is computed from the right singular vectors of
`L^-1 X.T W Y`, where `L L.T = X.T W X + lambda I`. Projecting the unrestricted
ridge coefficient onto the first K right singular vectors solves the joint
rank-constrained ridge problem. For D, the stacked condition-block design is
reduced jointly, preserving the shared V. Stored factors use row-vector
notation: `encoders[c]` is U_c.T and `decoder` is V.

## Selection and outputs

The default alpha grid is `[0.0001, 0.001, 0.01, 0.1, 1, 10, 100]`, and the K
grid for B/D is `[4, 8, 16, 32]`. The saved target-level split is preserved:
210 targets for training and 45 for validation. Each model's hyperparameters
are selected using validation target-condition macro MSE. Models are then saved
with their training-only fit; they are not refitted on validation data.

The held-out pseudobulk and published DE response files are **never opened**.
Reported validation scores were used for tuning and are not final test scores.
Zero-response, training-mean, and training-condition-mean baselines are included.

Key files in the result directory:

- `models/{A,B,C,D}_*.npz`: coefficients, intercepts, factors, and configuration.
- `embedding_pca.npz`: PCA transform and training target IDs.
- `target_embeddings_pca32.h5ad`: transformed inputs and target annotations.
- `metrics.csv`: train/validation profile metrics and simple baselines.
- `hyperparameter_search.csv`: all validation tuning scores.
- `donor_metrics.csv`, `condition_metrics.csv`, `replicate_metrics.csv`:
  errors at complementary resolutions.
- `validation_profile_predictions.h5ad`: observed LFC in X, predicted LFC
  in layers A/B/C/D; rows are target-condition pairs.
- `validation_replicate_predictions.h5ad`: observed LFC in X, predicted LFC
  in layers A/B/C/D; donor/guide rows and metadata are retained.
- `run_manifest.json`: source/code hashes, fitted dimensions, chosen settings,
  split counts, and an explicit test-response access policy.

Load a model without pickle:

```python
import sys
sys.path.insert(0, 'scripts')
from perturbseq_models import EmbeddingPCA, LinearResponseModel
pca = EmbeddingPCA.load('results/pseudobulk_pca32/embedding_pca.npz')
model = LinearResponseModel.load('results/pseudobulk_pca32/models/D_condition_low_rank.npz')
prediction = model.predict(pca.transform(new_embedding_matrix), condition_names)
```

`new_embedding_matrix` must use the same embedding dimensions and order as the
training file. Prediction gene IDs/order are in the saved response `.var`.

## Stratified performance

Training runs with the saved annotation metadata also write stratified reports.
To generate them from an existing completed fit, without retraining:

```bash
python scripts/evaluate_perturbseq_strata.py --results-dir results/pseudobulk_pca32
```

Reports use the existing `leiden_cluster` and `go_bp_slim_term_count_bin` labels,
separately and jointly. No new count bins are fitted. Both train and validation
splits are reported, at donor-balanced profile and raw replicate resolutions.
Weights are normalized within each stratum, retaining equal target weights.
Baselines are computed from training responses only. The held-out test response
files are not opened. Validation scores remain tuning scores.

- `metrics_by_leiden_cluster.csv`
- `metrics_by_go_bp_slim_term_count_bin.csv`
- `metrics_by_leiden_cluster_and_go_bp_slim_term_count_bin.csv`
- `stratified_metrics.csv`: all splits, resolutions, strata, models, and baselines.
- `stratum_coverage.csv`: unique target, observation, and replicate counts.
- `stratified_metrics_manifest.json`: reporting domains and evaluation policy.

Every table includes target counts. Strata with no evaluated targets have zero
counts and undefined metric values, rather than zero error. `small_stratum`
marks fewer than five independent targets. `mse_skill_vs_condition_mean` is
`1 - model MSE / training-condition-mean baseline MSE`, computed separately
inside each stratum; positive values mean an improvement over that baseline.
All original Leiden clusters appear in the CSV coverage domains when
`project_data/all_gene_leiden_clusters.csv` is available. Only represented
targets contribute to each split's metrics.

## Repeated target-holdout benchmarks

`notebooks/PerturbSEQBenchmarkResults.ipynb` displays the new experiments; the
earlier single-split results above are preserved separately.

```bash
# Activate the rctd environment first. Use a fresh directory for a new plan.
python scripts/run_perturbseq_benchmarks.py prepare
sbatch scripts/run_perturbseq_benchmarks.sbatch
# After the entire array finishes:
python scripts/plot_perturbseq_benchmarks.py
```

The default output is `results/perturbseq_protocols_pca32/`. The array runs 35
experiments, four CPUs and 12 GB per task, with at most four simultaneous tasks:

- Five seeded random 179/38/38 target splits of the 255 benchmark targets.
- Five distinct whole-cluster test combinations, each with exactly 38 targets.
  Clusters 0 (81), 1 (50), and 2 (45) exceed the test budget and are excluded
  from test selection. Remaining targets are randomly split 179/38.
- For each random parent, nested training sets of 25/50/100/150/179 targets.
  Validation and test IDs are unchanged within each parent. A seeded balanced
  ordering tracks cluster proportions, then GO Slim breadth proportions within
  clusters, then shuffles targets within cells. Sparse strata are not forced
  into small subsets. Cutoffs are fixed: low 1–2, medium 3, high 4+, and
  unannotated zero/missing. Existing count-bin labels are also retained.

All models use identical inputs and outcomes within each run. The PCA is fitted
on unique training embeddings only, with 32 components (24 at n=25, owing to
the rank of centered training data). No variance scaling or whitening is used.
Validation target-condition MSE selects ridge strength and response rank.
Models are not refitted on validation targets. Model D shares its response
basis across conditions; C/D use learned condition-specific intercepts.

Matched NTC normalization is a predefined sample-level transformation; it is
not fitted using held-out perturbation responses. Profiles preserve equal
target/condition/donor weights, with cell-weighted guide means within donors.
All donors and guide-level LFCs are retained in `pool/replicate_lfc.h5ad`.
The primary metrics evaluate donor-balanced target-condition profiles. They
do not measure donor-specific predictions or constitute donor holdout.

**Scope of inference:** the original external 45 test targets remain unused.
These resplits operate on the already selected 1,500 response genes, originally
chosen using the original training partition. Thus results are conditional on
that fixed panel; they do not independently evaluate response-gene selection.
Leiden labels remain the fixed unsupervised annotations computed previously.
Only learned modeling transformations are refitted on each training subset.

Implementation boundaries:

- `perturbseq_splits.py`: metadata-only partitions and balanced ordering.
- `perturbseq_models.py`: response preprocessing and model architectures.
- `perturbseq_experiments.py`: training/validation selection, without test inputs.
- `run_perturbseq_benchmarks.py`: fixed input preparation and one-run orchestration.
- `plot_perturbseq_benchmarks.py`: complete-run collection and reusable plotting.

Saved artifacts:

- `config.json`: source hashes, normalization, fixed-panel caveat, parameter grids.
- `pool/`: original embeddings, donor/guide LFCs, fixed target-condition profiles.
- `splits/plan.json`: every target ID, seed, held-out cluster combination,
  oversized-cluster report, and ordered parent training lists; per-run CSVs
  include unused parent-training targets at smaller sample sizes.
- `runs/<run_id>/`: assignments, train-only PCA, four selected models,
  hyperparameter search, overall/condition and per-perturbation metrics,
  cluster/GO stratification, nearest training target IDs/cosine similarities,
  validation/test predictions, and completion manifest with IDs and settings.
  `evaluation_predictions.h5ad` stores observed LFC in X, model predictions in
  layers A/B/C/D, and retained GO/cluster annotations in obs.
- `summary/`: combined tables, actual partition sizes, configuration records,
  paired model-minus-baseline comparisons, and training-stratum allocations.
- `figures/`: PNG/PDF comparisons for all protocols, with separate panels for
  pooled conditions, Rest, Stim8hr, and Stim48hr; additional cluster/GO panels.

RMSE pools squared errors over response genes and equally weighted target-
condition profiles before taking the square root. Each target's reported
overall error averages its condition MSEs before taking the square root.
Plot error bars show descriptive SD over five splits. Splits overlap, so these
are not independent confidence intervals. Cluster test eligibility also differs
from random holdout: comparisons between protocols change both novelty and
the pool of evaluated targets. Inspect per-target and similarity tables.

## Combined 1,000-target subset

The parameterized `SubsetPerturbSEQ.ipynb` and `run_subset_perturbseq.sbatch`
save the larger cohort under `notebooks/project_data_1000/`, keeping the earlier
subset intact. The same core QC and hierarchical Leiden/GO Slim sampler are
used, with cached all-gene Leiden labels and GO annotations.

All 1,000 targets are stored together: `responses.h5ad` has 3,000
target-condition rows, `gene_embeddings.h5ad` has 1,000 targets, and
`GWCD4i.pseudobulk_benchmark_subset.h5ad` includes all target donor/guide rows
and NTCs. Train/validation/test labels remain in metadata (700/150/150 targets).
No separate held-out source files are created. NTCs retain their control label.

```bash
sbatch notebooks/run_subset_perturbseq.sbatch
# Set --dependency=afterok:<subset_job_id> on this submission:
sbatch scripts/prepare_perturbseq_benchmarks.sbatch \
  --data notebooks/project_data_1000 \
  --output results/perturbseq_protocols_pca32_1000 \
  --expected-targets 1000 --include-source-test
# Set --dependency=afterok:<prepare_job_id>:
sbatch scripts/run_perturbseq_benchmarks.sbatch \
  --output results/perturbseq_protocols_pca32_1000
# Set --dependency=afterok:<model_array_job_id>:
sbatch scripts/collect_perturbseq_benchmarks.sbatch \
  results/perturbseq_protocols_pca32_1000 \
  figures/presentation_summary_1000 \
  notebooks/PerturbSEQBenchmarkResults_1000.ipynb
```

`--include-source-test` includes all source-labeled targets in the resampling
pool. Every experiment then uses its own saved assignments; test responses for
that experiment are excluded from PCA, fitting, tuning, and subset construction.
All five random splits and all five cluster splits have 700/150/150 targets.
Nested learning curves retain 25/50/100/150/full-700 training targets.

The response panel is reselected from the new notebook's training partition,
as before. Therefore old/new runs have different target compositions and may
have different response panels; their RMSE difference is not a controlled
estimate of the effect of increasing training size. The nested learning curves
within the larger benchmark hold the panel and validation/test targets fixed.
