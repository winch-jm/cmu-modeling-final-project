# Models A–D: figure summary

**No retraining.** Eight figures were generated from the saved 35 evaluations: seven primary figures and one supplementary per-target MSE figure. All primary metrics pool the three stimulation conditions.

## Main findings

- Context dependence improves paired test RMSE by about **0.012** (random) and **0.0126** (cluster holdout). Low-rank effects are much smaller (mean differences below 0.0001 in magnitude) and vary in sign.
- C/D closely match the **training condition-mean baseline**. These comparisons do not establish substantial predictive benefit from target embeddings beyond that average.
- C/D overlap across GO Slim breadth categories. Context improvements are positive on average in low, medium, and high categories; this is an observational breakdown.
- Learning improves mostly from 25 to about 100 training targets, then changes little. Saved training subsets are nested; validation/test targets remain fixed within each parent.
- Each test split has **38 targets × 3 conditions = 114 profiles**. Random tests cover **142 unique targets** across repeats; cluster tests cover **79**. Lower cluster-holdout errors cannot be interpreted as a pure distribution-shift effect because target composition differs.

## Validation and conventions

All 35 runs passed checks for common A–D split assignments and test observations, matching response genes, saved predictions and metrics, and missing/duplicate target-condition rows (none found). A/B are numerically equivalent in one n=25 run: both select ridge 100 and B uses all 24 input components, so its rank constraint is inactive. Other A/B and all C/D prediction pairs are distinct.

**Lower RMSE is better.** The existing convention is unchanged: take the square root after averaging squared residuals across 1,500 genes and weighted target-condition profiles. Targets and their three conditions have equal weight; category metrics renormalize those weights within the category. Per-target RMSEs are not averaged to form overall RMSE. Observed responses are donor-balanced LFC profiles relative to matched NTCs. The condition-mean baseline is the training perturbations’ mean LFC per condition, not NTC expression.

## Uncertainty and limitations

- Error bars/bands are **sample SD across five overlapping splits**, not SEM, confidence intervals, or biological replication. No statistical significance is claimed.
- Cluster tests exclude clusters 0/1/2 because their sizes (81/50/45) exceed the test budget. Protocol comparisons are not matched.
- The response-gene panel was selected before these resplits using the original training partition; results are conditional on it. The original external 45 test targets remain unused.
- PCA uses 24 components at n=25 and 32 otherwise. GO annotation counts and embedding-distance scatter are descriptive; recurring test targets are not independent.

## Files

- [Figure captions and complete PNG/PDF paths](CAPTIONS.md)
- [Performance and paired improvement summary](performance_and_improvements_summary.csv)
- [GO category target counts](go_breadth_unique_test_counts.csv)
- [Validation report](validation_report.json)
- [Detailed methods and numerical-equivalence audit](METHODS_AND_VALIDATION.md)
- [All output paths and hashes](output_manifest.csv)

Regenerate with `python scripts/plot_presentation_summary.py`. Figures are PNG at 300 dpi and vector PDF.
