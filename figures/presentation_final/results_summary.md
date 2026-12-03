# Results summary: 1,000 perturbation targets

## 1. Stimulation context

Mean paired condition-specific RMSE improvements range from +0.01050 to +0.01794 over the displayed condition/protocol/architecture comparisons. These changes combine condition-specific intercepts and mapping coefficients and cannot establish perturbation–context interactions alone. The previous baseline is the weighted mean training perturbation LFC per condition, not NTC expression; Models C/D closely match it in the pooled saved evaluations.

## 2. Known functional breadth

Mean C/D category RMSE spans 0.42830–0.44453; paired context improvements span +0.01167–+0.01282. The low/medium/high categories contain 315 unique targets (415 appearances), 95 unique targets (122 appearances), 160 unique targets (213 appearances), respectively, over five random splits. This is an observational breakdown by known annotation breadth, not evidence about response complexity or statistical significance.

## 3. Data scarcity

Model C mean test RMSE is 0.44379 at n=25 and 0.43571 at n=700; all saved training sizes are 25/50/100/150/700. Paired low-rank mean improvements across these sizes span -0.000050–+0.000102, with SD across five parent splits. Subsets are verified nested, validation/test IDs remain fixed within each parent, and each parent contributes one balanced ordering rather than additional subsampling repetitions.

## 4. Program complexity

Across predefined K=4/8/16/32, Model B mean test RMSE spans 0.448331–0.448338, and Model D spans 0.435700–0.435710. Only validation-selected K had existing test predictions, so 30 missing fixed-rank checkpoints were fitted while 10 were reused; ridge selection used saved validation scores only. The embedding dimension is d=32 in this sweep, limiting each condition’s linear map rank; no best K is chosen from test results.

## Validation and limitations

All original 35 runs and all 40 fixed-rank model/split evaluations passed checks for matching targets, conditions, genes, assignments, weights and saved predictions/metrics. The fixed panel was chosen before resplitting, so results are conditional on it; cluster holdouts exclude oversized clusters and evaluate a different target composition from random holdout. Repeated target appearances and overlapping splits are not independent biological observations.

- A/B prediction comparison: 5/35 original runs are numerically equivalent (atol=1e-12, rtol=1e-10); RMS prediction differences range from 7.53e-18 to 0.0171. Full details and selected settings are in data/prediction_identity_audit.csv.
- C/D prediction comparison: 0/35 original runs are numerically equivalent (atol=1e-12, rtol=1e-10); RMS prediction differences range from 0.000458 to 0.0187. Full details and selected settings are in data/prediction_identity_audit.csv.

Regenerate with `python scripts/plot_presentation_final.py` after generating the rank sweep with `python scripts/evaluate_perturbseq_rank_sweep.py`. Original benchmark outputs and the previously shared evaluation bundle remain unchanged.
