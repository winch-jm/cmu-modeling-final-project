# Figure captions and output paths

## 01_paired_improvement_random_holdout

Random target holdout. Each paired RMSE difference uses exactly the same 38 test targets, three conditions and 1,500 genes within a split. Mean A−C=0.01197; B−D=0.01195; A−B=0.00006; C−D=0.00004. Positive values favor the second model. Context effects exceed low-rank effects in these runs. Points are five saved splits; diamonds/error bars show mean ± sample SD, not biological uncertainty or confidence intervals. Splits overlap; no significance test is implied. Small effects remain on the same unbroken axis as context effects.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/01_paired_improvement_random_holdout.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/01_paired_improvement_random_holdout.pdf`

## 01_paired_improvement_cluster_holdout

Whole-cluster holdout. Each paired RMSE difference uses exactly the same 38 test targets, three conditions and 1,500 genes within a split. Mean A−C=0.01260; B−D=0.01266; A−B=-0.00007; C−D=-0.00001. Positive values favor the second model. Context effects exceed low-rank effects in these runs. Points are five saved splits; diamonds/error bars show mean ± sample SD, not biological uncertainty or confidence intervals. Splits overlap; no significance test is implied. Small effects remain on the same unbroken axis as context effects.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/01_paired_improvement_cluster_holdout.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/01_paired_improvement_cluster_holdout.pdf`

## 02_go_breadth_prediction_error

All conditions pooled; categories are the saved low (1–2), medium (3), high (≥4) GO Slim BP counts. Each category RMSE is computed within each split before averaging across splits; targets are not pooled across repeated appearances. Paired effects use identical target-condition rows in each category and split. Models C and D closely overlap across GO Slim breadth categories. Breadth-associated error differences are descriptive and can reflect target composition. Counts beneath labels are unique test perturbations over all five splits within each protocol, not the sum of repeated appearances. Diamonds/error bars show mean ± sample SD across the available splits (five here), not SEM or confidence intervals. No missing category is imputed.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/02_go_breadth_prediction_error.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/02_go_breadth_prediction_error.pdf`

## 02_go_breadth_context_improvement

All conditions pooled; categories are the saved low (1–2), medium (3), high (≥4) GO Slim BP counts. Each category RMSE is computed within each split before averaging across splits; targets are not pooled across repeated appearances. Paired effects use identical target-condition rows in each category and split. Context-related improvements are positive on average across the observed breadth categories; these are observational annotations, not causal effects of breadth. Counts beneath labels are unique test perturbations over all five splits within each protocol, not the sum of repeated appearances. Diamonds/error bars show mean ± sample SD across the available splits (five here), not SEM or confidence intervals. No missing category is imputed.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/02_go_breadth_context_improvement.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/02_go_breadth_context_improvement.pdf`

## 03_random_vs_cluster_holdout

Pooled-condition test RMSE for Models A–D under five random and five whole-cluster holdouts. Every split has 179/38/38 train/validation/test targets and 114 test target-condition profiles. Small points show individual splits; larger points/error bars show mean ± sample split SD. Cluster-holdout errors are lower here, but the target compositions differ: clusters 0 (81 targets), 1 (50), and 2 (45) are too large for the 38-target test budget and cannot enter cluster tests. Thus this is not a matched estimate of distribution shift. The RMSE axis begins at zero; no inference of statistical significance is made.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/03_random_vs_cluster_holdout.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/03_random_vs_cluster_holdout.pdf`

## 04_nested_learning_curves

Pooled-condition test RMSE at 25, 50, 100, 150, and 179 training targets. Saved target IDs and balanced-order prefixes were checked: subsets are nested and validation/test IDs are identical within each parent. Lines/bands show mean ± sample SD across five parent splits, which share some test targets and are not independent biological replicates. Error generally decreases most between 25 and 100 targets and changes little thereafter; A/B and C/D substantially overlap. PCA is fitted on training targets only: 24 components at n=25, 32 otherwise, so this curve includes that preprocessing change. Models were selected using validation data in the original runs; no new training was performed. The RMSE axis starts at zero.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/04_nested_learning_curves.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/04_nested_learning_curves.pdf`

## 05_embedding_distance

For Models C and D, each point is one test target in one saved random or cluster split. Cosine distance = 1 − maximum cosine similarity to that run’s training targets, recomputed in the original pretrained embedding space and checked against saved nearest-neighbor identities and scores. Per-target RMSE pools all three conditions and 1,500 genes. Repeated appearances of a target across splits are retained; this descriptive scatter is not an independent-sample correlation test. The two protocols evaluate different target compositions. No fitted trend, significance claim, or causal interpretation is added.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/05_embedding_distance.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/05_embedding_distance.pdf`

## S01_paired_per_target_mse

Supplementary paired per-target MSE differences for the same four factorial comparisons. Full-precision predictions are reproduced from saved checkpoints and saved PCA solely for validation/inference, without fitting; these reproduce the original per-target MSE tables and the float32 saved prediction layers within storage precision. MSE averages squared residuals over genes and the three conditions within each target; it is not a difference of RMSEs. Faint points show individual target appearances; black diamonds/error bars show the mean ± sample SD of five split-level mean MSE improvements. Targets recurring across splits are not independent biological replicates. Individual targets can worsen despite a positive average context improvement.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/S01_paired_per_target_mse.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_summary/S01_paired_per_target_mse.pdf`

