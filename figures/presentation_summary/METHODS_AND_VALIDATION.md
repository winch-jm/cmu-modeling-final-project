# Models A–D: presentation summary

Generated from existing saved evaluations and checkpoints; **no models were retrained**. All primary figures pool stimulation conditions.

## Key observations

| Holdout | A RMSE | B RMSE | C RMSE | D RMSE | Condition-mean baseline |
|---|---:|---:|---:|---:|---:|
| Random target holdout | 0.43442 ± 0.01738 | 0.43436 ± 0.01739 | 0.42245 ± 0.01727 | 0.42241 ± 0.01718 | 0.42240 ± 0.01727 |
| Whole-cluster holdout | 0.42539 ± 0.00610 | 0.42546 ± 0.00603 | 0.41279 ± 0.00659 | 0.41281 ± 0.00658 | 0.41280 ± 0.00664 |

Values are mean ± **sample SD across five splits** (not SEM or confidence intervals). Lower RMSE is better.

| Paired RMSE improvement | Random holdout | Cluster holdout |
|---|---:|---:|
| A − C | +0.011967 ± 0.000495 | +0.012600 ± 0.000509 |
| B − D | +0.011945 ± 0.000468 | +0.012658 ± 0.000623 |
| A − B | +0.000057 ± 0.000067 | -0.000074 ± 0.000183 |
| C − D | +0.000036 ± 0.000119 | -0.000015 ± 0.000043 |

- Context-dependent models have lower average RMSE than their shared counterparts. Low-rank effects are much smaller and vary in sign across splits.
- C/D closely match the training condition-mean baseline. The observed context advantage therefore does not demonstrate a substantial benefit from target embeddings.
- Cluster-holdout RMSE is lower here, but the tested targets differ. This cannot be interpreted as a pure effect of distribution shift.
- The learning curves improve mainly from 25 to about 100 targets, with little further change on this fixed panel. Saved nesting and fixed evaluation sets were verified.

## GO Slim breadth and coverage

The **existing** categories are low (1–2), medium (3), and high (≥4) generic GO Slim BP annotations. No bins were re-estimated. All eligible targets here are annotated; no unannotated test category was fabricated. C/D overlap closely within breadth categories. Category differences are descriptive and can reflect target composition.

| Holdout | Category | Unique test perturbations across five splits | Target appearances |
|---|---|---:|---:|
| Whole-cluster holdout | high | 14 | 33 |
| Whole-cluster holdout | low | 54 | 132 |
| Whole-cluster holdout | medium | 11 | 25 |
| Random target holdout | high | 36 | 47 |
| Random target holdout | low | 76 | 107 |
| Random target holdout | medium | 30 | 36 |

Per-split category sizes are in `go_breadth_test_counts_by_split.csv`; category RMSE is calculated per split before computing cross-split means. Paired per-target MSE differences are supplied as a supplementary analysis.

## Metric, baseline, and validation

- The existing metric is unchanged: **RMSE = sqrt(Σᵢ wᵢ mean_g[(yᵢg − ŷᵢg)²] / Σᵢ wᵢ)** over test target-condition profiles and all 1,500 response genes. Each target has three conditions with equal weights (1/3 each), hence targets and conditions contribute equally. Averaging per-target RMSE values would be a different metric and was not used. Category RMSE renormalizes the same weights within the category.
- Observed profiles are guide-level log2(CPM + 1) differences from matched run/donor/condition pooled NTCs, cell-weighted within donor and equally averaged across donors. These primary results concern donor-averaged responses, not donor-specific predictions.
- `training_condition_mean` predicts each response gene’s weighted average LFC among **training perturbations in that stimulation condition**. It is not raw NTC expression. The NTCs define the upstream LFC reference. The other saved baselines are a global training LFC mean and zero LFC.
- All 35 runs were checked against split CSVs, plan/manifests, PCA training IDs, source embedding IDs, exact response panels, saved checkpoint predictions, and prediction layers. All models have the same validation/test target-condition observations per run. No duplicate or missing target-condition observations were found. Per-observation, per-target, overall, category and condition metrics reproduce their saved values.
- All test sets contain **38 targets × 3 conditions = 114 profiles**; source pool size is 255 targets. Full partitions are 179/38/38. The 25 learning-size experiments retain their parent’s validation/test IDs and use verified nested training prefixes.

### Similar predictions are not duplicate results

- A/B: exactly equal predictions in 0/35 runs. Numerically equivalent predictions (atol=1e-12, rtol=1e-10) in 1/35 runs. Test prediction RMS differences range from 1.24e-17 to 0.0387; absolute overall RMSE differences range from 0 to 0.00326. The detailed audit records ridge strengths and selected response ranks.
- C/D: exactly equal predictions in 0/35 runs. Numerically equivalent predictions (atol=1e-12, rtol=1e-10) in 0/35 runs. Test prediction RMS differences range from 0.000569 to 0.0449; absolute overall RMSE differences range from 3.21e-07 to 0.0033. The detailed audit records ridge strengths and selected response ranks.
- Numerical-equivalence case: `learning_01_n025`, A/B, n=25, PCA dimension=24, low-rank dimension=24, ridge strengths=100/100. When A/B have the same ridge strength and the low-rank dimension equals the input dimension, the reduced-rank constraint is inactive; equivalence is expected.

The saved checkpoints contain distinct direct and reduced-rank parameterizations. Strong selected regularization can shrink embedding contributions toward the shared or condition-specific mean, explaining near-overlapping errors; it does not prove that the architectures are equivalent. The training size and full validation search remain as recorded in the original runs. Saved prediction layers are float32; auditing uses saved full-precision checkpoints to avoid interpreting storage rounding as a model difference.

## Uncertainties and limitations

- Repeated splits overlap in target identities. Plotted SD is descriptive variation across split choices; no independent biological replication, confidence interval, or statistical significance is claimed.
- Cluster tests exclude oversized clusters 0 (81 targets), 1 (50), and 2 (45). Their target composition and coverage differ from random holdout. Within-split model comparisons are paired; comparisons **between holdout protocols are not matched**.
- The existing 1,500-gene response panel was selected before these resplits using the original training partition. Results are conditional on that panel, rather than an independent rerun of response-gene selection. The original external 45 test targets remain unused.
- PCA has 24 components at n=25 and 32 otherwise; training-size sensitivity includes that rank change.
- GO Slim annotation counts reflect annotation coverage and do not establish a causal measure of functional complexity. Embedding-distance points include repeated targets across splits and are shown without a fitted significance claim.

## Figure captions and paths

### `01_paired_improvement_random_holdout`

Random target holdout. Each paired RMSE difference uses exactly the same 38 test targets, three conditions and 1,500 genes within a split. Mean A−C=0.01197; B−D=0.01195; A−B=0.00006; C−D=0.00004. Positive values favor the second model. Context effects exceed low-rank effects in these runs. Points are five saved splits; diamonds/error bars show mean ± sample SD, not biological uncertainty or confidence intervals. Splits overlap; no significance test is implied. Small effects remain on the same unbroken axis as context effects.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/01_paired_improvement_random_holdout.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/01_paired_improvement_random_holdout.pdf`

### `01_paired_improvement_cluster_holdout`

Whole-cluster holdout. Each paired RMSE difference uses exactly the same 38 test targets, three conditions and 1,500 genes within a split. Mean A−C=0.01260; B−D=0.01266; A−B=-0.00007; C−D=-0.00001. Positive values favor the second model. Context effects exceed low-rank effects in these runs. Points are five saved splits; diamonds/error bars show mean ± sample SD, not biological uncertainty or confidence intervals. Splits overlap; no significance test is implied. Small effects remain on the same unbroken axis as context effects.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/01_paired_improvement_cluster_holdout.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/01_paired_improvement_cluster_holdout.pdf`

### `02_go_breadth_prediction_error`

All conditions pooled; categories are the saved low (1–2), medium (3), high (≥4) GO Slim BP counts. Each category RMSE is computed within each split before averaging across splits; targets are not pooled across repeated appearances. Paired effects use identical target-condition rows in each category and split. Models C and D closely overlap across GO Slim breadth categories. Breadth-associated error differences are descriptive and can reflect target composition. Counts beneath labels are unique test perturbations over all five splits within each protocol, not the sum of repeated appearances. Diamonds/error bars show mean ± sample SD across the available splits (five here), not SEM or confidence intervals. No missing category is imputed.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/02_go_breadth_prediction_error.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/02_go_breadth_prediction_error.pdf`

### `02_go_breadth_context_improvement`

All conditions pooled; categories are the saved low (1–2), medium (3), high (≥4) GO Slim BP counts. Each category RMSE is computed within each split before averaging across splits; targets are not pooled across repeated appearances. Paired effects use identical target-condition rows in each category and split. Context-related improvements are positive on average across the observed breadth categories; these are observational annotations, not causal effects of breadth. Counts beneath labels are unique test perturbations over all five splits within each protocol, not the sum of repeated appearances. Diamonds/error bars show mean ± sample SD across the available splits (five here), not SEM or confidence intervals. No missing category is imputed.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/02_go_breadth_context_improvement.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/02_go_breadth_context_improvement.pdf`

### `03_random_vs_cluster_holdout`

Pooled-condition test RMSE for Models A–D under five random and five whole-cluster holdouts. Every split has 179/38/38 train/validation/test targets and 114 test target-condition profiles. Small points show individual splits; larger points/error bars show mean ± sample split SD. Cluster-holdout errors are lower here, but the target compositions differ: clusters 0 (81 targets), 1 (50), and 2 (45) are too large for the 38-target test budget and cannot enter cluster tests. Thus this is not a matched estimate of distribution shift. The RMSE axis begins at zero; no inference of statistical significance is made.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/03_random_vs_cluster_holdout.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/03_random_vs_cluster_holdout.pdf`

### `04_nested_learning_curves`

Pooled-condition test RMSE at 25, 50, 100, 150, and 179 training targets. Saved target IDs and balanced-order prefixes were checked: subsets are nested and validation/test IDs are identical within each parent. Lines/bands show mean ± sample SD across five parent splits, which share some test targets and are not independent biological replicates. Error generally decreases most between 25 and 100 targets and changes little thereafter; A/B and C/D substantially overlap. PCA is fitted on training targets only: 24 components at n=25, 32 otherwise, so this curve includes that preprocessing change. Models were selected using validation data in the original runs; no new training was performed. The RMSE axis starts at zero.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/04_nested_learning_curves.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/04_nested_learning_curves.pdf`

### `05_embedding_distance`

For Models C and D, each point is one test target in one saved random or cluster split. Cosine distance = 1 − maximum cosine similarity to that run’s training targets, recomputed in the original pretrained embedding space and checked against saved nearest-neighbor identities and scores. Per-target RMSE pools all three conditions and 1,500 genes. Repeated appearances of a target across splits are retained; this descriptive scatter is not an independent-sample correlation test. The two protocols evaluate different target compositions. No fitted trend, significance claim, or causal interpretation is added.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/05_embedding_distance.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/05_embedding_distance.pdf`

### `S01_paired_per_target_mse`

Supplementary paired per-target MSE differences for the same four factorial comparisons. Full-precision predictions are reproduced from saved checkpoints and saved PCA solely for validation/inference, without fitting; these reproduce the original per-target MSE tables and the float32 saved prediction layers within storage precision. MSE averages squared residuals over genes and the three conditions within each target; it is not a difference of RMSEs. Faint points show individual target appearances; black diamonds/error bars show the mean ± sample SD of five split-level mean MSE improvements. Targets recurring across splits are not independent biological replicates. Individual targets can worsen despite a positive average context improvement.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/S01_paired_per_target_mse.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/S01_paired_per_target_mse.pdf`

## Reproduce

```bash
python scripts/plot_presentation_summary.py
```

Source results: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/results/perturbseq_protocols_pca32`. The script audits and plots saved data; it contains no fitting calls.

Primary combined CSV: `performance_and_improvements_summary.csv`. Split-level paired values, GO counts, individual errors/distances, validation reports and prediction-identity checks are saved alongside the figures.
