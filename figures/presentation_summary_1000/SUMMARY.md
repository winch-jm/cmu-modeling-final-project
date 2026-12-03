# Models A–D: figure summary

**No retraining during figure generation.** Eight figures summarize 35 completed evaluations of 1,000 targets. Primary metrics pool all three stimulation conditions.

## Model performance

| Holdout | A RMSE | B RMSE | C RMSE | D RMSE | Condition-mean baseline |
|---|---:|---:|---:|---:|---:|
| Random target holdout | 0.44833 ± 0.01018 | 0.44834 ± 0.01018 | 0.43571 ± 0.01020 | 0.43570 ± 0.01020 | 0.43569 ± 0.01019 |
| Whole-cluster holdout | 0.44987 ± 0.01223 | 0.44998 ± 0.01189 | 0.43681 ± 0.01174 | 0.43691 ± 0.01137 | 0.43680 ± 0.01185 |

Values are mean ± **sample split SD**, not SEM or confidence intervals. Lower RMSE is better.

## Paired improvements

| Difference | Random holdout | Cluster holdout |
|---|---:|---:|
| A − C | +0.012618 ± 0.000132 | +0.013063 ± 0.000509 |
| B − D | +0.012636 ± 0.000117 | +0.013069 ± 0.000538 |
| A − B | -0.000005 ± 0.000021 | -0.000109 ± 0.000348 |
| C − D | +0.000014 ± 0.000036 | -0.000104 ± 0.000392 |

Positive values favor the second model. These comparisons use identical target-condition observations within each saved split. The condition-mean baseline in the table shows whether target embeddings add predictive benefit beyond condition-specific mean LFCs.

## Sampling and coverage

| Holdout | Test targets per split | Unique test targets across repeats |
|---|---:|---:|
| Random target holdout | 150 | 570 |
| Whole-cluster holdout | 150 | 320 |

Verified nested training sizes: **25, 50, 100, 150, 700**. Validation/test IDs stay fixed within each of the five parent splits. GO Slim category counts are reported in `go_breadth_unique_test_counts.csv` and beneath plot labels.

## Validation and interpretation

All 35 runs passed checks for shared A–D assignments and test observations, common 1,500-gene panels, saved predictions/metrics, and missing/duplicated target-condition rows (none found). Overall RMSE is the square root of the weighted average squared residual over genes and target-condition profiles; per-target RMSEs are not averaged to form overall RMSE. Targets and their three conditions contribute equally.

The baseline is the weighted **mean training perturbation LFC per condition**, not NTC expression. The observed LFCs are donor-balanced differences from matched run/donor/condition NTCs.

## Limitations

- Error bars/bands are descriptive SD over overlapping splits; they are not independent biological replicates or confidence intervals. No significance claims are made.
- Whole-cluster tests exclude oversized clusters: 0 (309 targets), 1 (196 targets), 2 (175 targets). Protocol comparisons differ in target composition and are not matched distribution-shift estimates.
- The response panel was selected before the repeated splits; results are conditional on that panel. PCA and model fitting/selection are training/validation only within each run.
- PCA has 24 components at n=25 and 32 otherwise. GO breadth and nearest-target embedding distance are descriptive annotations.

## Files

- [Figure captions and full PNG/PDF paths](CAPTIONS.md)
- [Performance and paired-improvement summary](performance_and_improvements_summary.csv)
- [Methods and prediction-identity audit](METHODS_AND_VALIDATION.md)
- [Validation report](validation_report.json)
- [All output paths and hashes](output_manifest.csv)

Regenerate with `python scripts/plot_presentation_summary.py --results YOUR_RESULTS --output YOUR_FIGURES`. All figures are 300-dpi PNG and vector PDF.
