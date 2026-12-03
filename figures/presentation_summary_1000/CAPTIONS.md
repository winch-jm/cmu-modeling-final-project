# Figure captions and output paths

## 01_paired_improvement_random_holdout

Random target holdout. Each paired RMSE difference uses exactly the same 150 test targets, 3 conditions and 1,500 genes within a split. Mean A−C=0.01262; B−D=0.01264; A−B=-0.00000; C−D=0.00001. Positive values favor the second model. All four differences are displayed on the same scale. Points are five saved splits; diamonds/error bars show mean ± sample SD, not biological uncertainty or confidence intervals. Splits overlap; no significance test is implied. Small effects remain on the same unbroken axis as context effects.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/01_paired_improvement_random_holdout.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/01_paired_improvement_random_holdout.pdf`

## 01_paired_improvement_cluster_holdout

Whole-cluster holdout. Each paired RMSE difference uses exactly the same 150 test targets, 3 conditions and 1,500 genes within a split. Mean A−C=0.01306; B−D=0.01307; A−B=-0.00011; C−D=-0.00010. Positive values favor the second model. All four differences are displayed on the same scale. Points are five saved splits; diamonds/error bars show mean ± sample SD, not biological uncertainty or confidence intervals. Splits overlap; no significance test is implied. Small effects remain on the same unbroken axis as context effects.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/01_paired_improvement_cluster_holdout.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/01_paired_improvement_cluster_holdout.pdf`

## 02_go_breadth_prediction_error

All conditions pooled; categories are the saved low (1–2), medium (3), high (≥4) GO Slim BP counts. Each category RMSE is computed within each split before averaging across splits; targets are not pooled across repeated appearances. Paired effects use identical target-condition rows in each category and split. Mean C/D category RMSE ranges from 0.42775 to 0.47074. Breadth-associated differences are descriptive and can reflect target composition. Counts beneath labels are unique test perturbations over all five splits within each protocol, not the sum of repeated appearances. Diamonds/error bars show mean ± sample SD across the available splits (five here), not SEM or confidence intervals. No missing category is imputed.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/02_go_breadth_prediction_error.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/02_go_breadth_prediction_error.pdf`

## 02_go_breadth_context_improvement

All conditions pooled; categories are the saved low (1–2), medium (3), high (≥4) GO Slim BP counts. Each category RMSE is computed within each split before averaging across splits; targets are not pooled across repeated appearances. Paired effects use identical target-condition rows in each category and split. Mean paired context improvements range from +0.01167 to +0.01347 across the displayed protocol/categories. These are observational annotations, not causal effects of breadth. Counts beneath labels are unique test perturbations over all five splits within each protocol, not the sum of repeated appearances. Diamonds/error bars show mean ± sample SD across the available splits (five here), not SEM or confidence intervals. No missing category is imputed.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/02_go_breadth_context_improvement.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/02_go_breadth_context_improvement.pdf`

## 03_random_vs_cluster_holdout

Pooled-condition test RMSE for Models A–D under five random and five whole-cluster holdouts. Actual partition sizes are recorded per run; tests have 150 targets and 450 target-condition profiles. Small points show individual splits; larger points/error bars show mean ± sample split SD. Target compositions differ. Oversized clusters excluded from cluster tests: 0 (309 targets), 1 (196 targets), 2 (175 targets). Thus differences between protocols are not a matched estimate of distribution shift. The RMSE axis begins at zero; no inference of statistical significance is made.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/03_random_vs_cluster_holdout.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/03_random_vs_cluster_holdout.pdf`

## 04_nested_learning_curves

Pooled-condition test RMSE at 25, 50, 100, 150, 700 training targets. Saved target IDs and balanced-order prefixes were checked: subsets are nested and validation/test IDs are identical within each parent. Lines/bands show mean ± sample SD across five parent splits, which share some test targets and are not independent biological replicates. Model C mean RMSE is 0.44379 at n=25 and 0.43571 at n=700. PCA is fitted on training targets only: 24 components at n=25, 32 otherwise, so this curve includes that preprocessing change. Models were selected using validation data in the original runs; no new training was performed. The RMSE axis starts at zero.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/04_nested_learning_curves.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/04_nested_learning_curves.pdf`

## 05_embedding_distance

For Models C and D, each point is one test target in one saved random or cluster split. Cosine distance = 1 − maximum cosine similarity to that run’s training targets, recomputed in the original pretrained embedding space and checked against saved nearest-neighbor identities and scores. Per-target RMSE pools all 3 conditions and 1,500 genes. Repeated appearances of a target across splits are retained; this descriptive scatter is not an independent-sample correlation test. The two protocols evaluate different target compositions. No fitted trend, significance claim, or causal interpretation is added.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/05_embedding_distance.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/05_embedding_distance.pdf`

## S01_paired_per_target_mse

Supplementary paired per-target MSE differences for the same four factorial comparisons. Full-precision predictions are reproduced from saved checkpoints and saved PCA solely for validation/inference, without fitting; these reproduce the original per-target MSE tables and the float32 saved prediction layers within storage precision. MSE averages squared residuals over genes and the three conditions within each target; it is not a difference of RMSEs. Faint points show individual target appearances; black diamonds/error bars show the mean ± sample SD of five split-level mean MSE improvements. Targets recurring across splits are not independent biological replicates. Individual targets can worsen despite a positive average context improvement.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/S01_paired_per_target_mse.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary_1000/S01_paired_per_target_mse.pdf`

