# Figure captions

All metrics use the 1,000-target benchmark and its fixed 1,500-gene panel. RMSE is calculated globally as sqrt(weighted mean of gene-wise squared residuals across target-condition profiles), with equal target and condition weights. It is not the mean of per-target RMSEs. Uncertainty is sample SD (ddof=1) over five overlapping splits or parent splits, never SEM or a confidence interval.

## context_benefit

Paired test RMSE improvements by stimulation condition for five random and five whole-Leiden-cluster holdouts of the 1,000-target pool. Each split tests 150 targets on the same 1,500 response genes for all four models. Points represent splits; diamonds and bars show mean ± sample SD across five overlapping splits, not biological replication or confidence intervals. Models C/D change both the condition-specific intercepts μ_c and mapping coefficients W_c or U_c. Consequently A−C and B−D measure their combined predictive benefit and do not isolate perturbation–context interactions. The existing training-condition-mean LFC baseline is reported in the data tables. Pooled-condition improvements are included in summary_metrics.csv.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/context_benefit.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/context_benefit.pdf`

## biological_breadth

Random target holdout, all stimulation conditions pooled. Panel A shows Models C/D; Panel B shows paired A−C and B−D within each category and split. Known functional breadth uses the existing generic GO Slim BP annotation-count categories: low 1–2, medium 3, high ≥4. Test coverage across five splits is low: 315 unique targets / 415 appearances; medium: 95 unique targets / 122 appearances; high: 160 unique targets / 213 appearances. Repeated appearances are not additional unique targets. Diamonds/bars show mean ± sample SD across five overlapping splits; small points show individual split/category estimates. Category RMSE pools weighted squared errors before its square root. Annotation breadth is not a measure of biological response complexity; no significance follows from SD-bar overlap. Context benefits include both condition-specific intercepts and mapping coefficients.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/biological_breadth.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/biological_breadth.pdf`

## supplementary/biological_breadth_cluster

Whole-cluster holdout, all stimulation conditions pooled. Panel A shows Models C/D; Panel B shows paired A−C and B−D within each category and split. Known functional breadth uses the existing generic GO Slim BP annotation-count categories: low 1–2, medium 3, high ≥4. Test coverage across five splits is low: 212 unique targets / 518 appearances; medium: 56 unique targets / 108 appearances; high: 52 unique targets / 124 appearances. Repeated appearances are not additional unique targets. Diamonds/bars show mean ± sample SD across five overlapping splits; small points show individual split/category estimates. Category RMSE pools weighted squared errors before its square root. Annotation breadth is not a measure of biological response complexity; no significance follows from SD-bar overlap. Context benefits include both condition-specific intercepts and mapping coefficients.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/supplementary/biological_breadth_cluster.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/supplementary/biological_breadth_cluster.pdf`

## data_scarcity

All-condition test RMSE and paired low-rank benefits at the saved 25/50/100/150/700 training-target counts. Saved IDs and balanced-order prefixes verify that subsets are nested, with the same 150 validation and 150 test targets within each parent. Each of five parent random splits has one seeded proportional ordering (Leiden cluster → GO Slim count category → shuffled target). The SD therefore reflects variation across parent splits and their training orders/test compositions; there are no additional independent subsampling repetitions within a parent. Panel A uses mean ± SD ribbons; Panel B uses mean ± SD bars with faint parent trajectories. The training-count axis is logarithmic. PCA is training-only with 24 components at n=25 and 32 otherwise. Positive paired differences favor the low-rank model; no small-data advantage is assumed.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/data_scarcity.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/data_scarcity.pdf`

## program_complexity

Predefined K = 4/8/16/32 sweep on the five original 700/150/150 random splits. For each K, model, and split, ridge strength was selected using the existing saved validation MSE search only. The original output contained test predictions only for the selected K, so the missing fixed-rank checkpoints were fitted on training profiles using the already saved training-only PCA; 10 B/D checkpoints were reused and 30 missing fixed-rank checkpoints were fitted. All regenerated validation scores reproduce the original search. Original Models A–D are unchanged. Test outcomes did not select K or ridge strength. Points show splits; lines/ribbons show mean ± sample split SD. Dashed A/C references are the means of the original validation-selected direct models on those same tests. For each condition, effective linear mapping rank is at most min(K,d), with d=32 here. B at K=d can recover A with the same ridge strength; D also constrains conditions to one shared response basis, so K=d need not recover unrestricted C.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/program_complexity.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/program_complexity.pdf`

## supplementary/low_rank_benefit_by_rank

Paired A−B and C−D at each predefined rank, using the same test observations and original direct reference within each split. Other settings and validation-only selection follow Figure 4. Points show split-level values; bars are mean ± sample split SD. This is a difference plot centered on zero, allowing small signed effects to be read without truncating an absolute RMSE axis. No test-based rank selection or significance claim is made.

- PNG: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/supplementary/low_rank_benefit_by_rank.png`
- PDF: `/home/jwinchel/modsim-perturb/cmu-modeling-final-project/figures/presentation_final/supplementary/low_rank_benefit_by_rank.pdf`

