# Methods and validation

Source: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/results/perturbseq_protocols_pca32_1000`. Pool: 1,000 targets; panel: 1,500 response genes.

## Metric and preprocessing

**RMSE = sqrt(Σᵢ wᵢ mean_g[(yᵢg − ŷᵢg)²] / Σᵢ wᵢ)**. Weights are renormalized within each category. Per-target MSE pools conditions before its square root. Paired MSE differences are supplied separately from RMSE differences.

Responses: log2(target CPM + 1) − log2(matched pooled-control CPM + 1), using full-library totals. Guide responses are cell-weighted within donor and donors are equally averaged. No donor-specific prediction claim is made.

The saved condition-mean baseline is reproduced from training perturbation responses only. Other saved baselines are the global training LFC mean and zero LFC.

## Source layout and access policy

No current-run test responses used for PCA, fitting, selection, or sampling. 0 source targets are outside the resampling pool. Source labels are reassigned by saved experiment plans.

The existing 1500-gene panel was selected before these resplits using the source training partition. Results are conditional on that fixed panel, not an end-to-end independent feature-selection evaluation.

## Actual partitions

| Run | Train | Validation | Test |
|---|---:|---:|---:|
| cluster_00 | 700 | 150 | 150 |
| cluster_01 | 700 | 150 | 150 |
| cluster_02 | 700 | 150 | 150 |
| cluster_03 | 700 | 150 | 150 |
| cluster_04 | 700 | 150 | 150 |
| random_00 | 700 | 150 | 150 |
| random_01 | 700 | 150 | 150 |
| random_02 | 700 | 150 | 150 |
| random_03 | 700 | 150 | 150 |
| random_04 | 700 | 150 | 150 |
| learning_00_n025 | 25 | 150 | 150 |
| learning_00_n050 | 50 | 150 | 150 |
| learning_00_n100 | 100 | 150 | 150 |
| learning_00_n150 | 150 | 150 | 150 |
| learning_00_n700 | 700 | 150 | 150 |
| learning_01_n025 | 25 | 150 | 150 |
| learning_01_n050 | 50 | 150 | 150 |
| learning_01_n100 | 100 | 150 | 150 |
| learning_01_n150 | 150 | 150 | 150 |
| learning_01_n700 | 700 | 150 | 150 |
| learning_02_n025 | 25 | 150 | 150 |
| learning_02_n050 | 50 | 150 | 150 |
| learning_02_n100 | 100 | 150 | 150 |
| learning_02_n150 | 150 | 150 | 150 |
| learning_02_n700 | 700 | 150 | 150 |
| learning_03_n025 | 25 | 150 | 150 |
| learning_03_n050 | 50 | 150 | 150 |
| learning_03_n100 | 100 | 150 | 150 |
| learning_03_n150 | 150 | 150 | 150 |
| learning_03_n700 | 700 | 150 | 150 |
| learning_04_n025 | 25 | 150 | 150 |
| learning_04_n050 | 50 | 150 | 150 |
| learning_04_n100 | 100 | 150 | 150 |
| learning_04_n150 | 150 | 150 | 150 |
| learning_04_n700 | 700 | 150 | 150 |

## GO Slim coverage

| Holdout | Category | Unique targets | Target appearances |
|---|---|---:|---:|
| Whole-cluster holdout | high | 52 | 124 |
| Whole-cluster holdout | low | 212 | 518 |
| Whole-cluster holdout | medium | 56 | 108 |
| Random target holdout | high | 160 | 213 |
| Random target holdout | low | 315 | 415 |
| Random target holdout | medium | 95 | 122 |

Categories are the existing low/medium/high labels; no bins are refitted for plotting. Per-split sizes and category metrics are retained in separate CSVs; no missing category is imputed.

## Prediction identity audit

- A/B: exact equality 0/35 runs; numerical equivalence 5/35 runs (atol=1e-12, rtol=1e-10). Prediction RMS differences: 7.53e-18–0.0171. Absolute overall RMSE differences: 0–0.000717.
- C/D: exact equality 0/35 runs; numerical equivalence 0/35 runs (atol=1e-12, rtol=1e-10). Prediction RMS differences: 0.000458–0.0187. Absolute overall RMSE differences: 2.96e-07–0.000791.
- `cluster_00` A/B: n=700, input dimension=32, low-rank dimension=32, ridge strengths=100/100. The rank constraint is inactive, so numerical equivalence is expected.
- `cluster_04` A/B: n=700, input dimension=32, low-rank dimension=32, ridge strengths=10/10. The rank constraint is inactive, so numerical equivalence is expected.
- `random_00` A/B: n=700, input dimension=32, low-rank dimension=32, ridge strengths=100/100. The rank constraint is inactive, so numerical equivalence is expected.
- `learning_00_n150` A/B: n=150, input dimension=32, low-rank dimension=32, ridge strengths=100/100. The rank constraint is inactive, so numerical equivalence is expected.
- `learning_00_n700` A/B: n=700, input dimension=32, low-rank dimension=32, ridge strengths=100/100. The rank constraint is inactive, so numerical equivalence is expected.

Near-overlapping RMSE does not mean identical predictions. Strong regularization can shrink embedding contributions toward average responses. Checkpoints retain distinct direct/reduced-rank parameterizations. Full-precision saved checkpoint inference is checked against float32 prediction layers and the original full-precision metric CSVs; no fitting occurs in this audit.
