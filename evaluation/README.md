# Evaluation

This module prepares the 1,348-gene scGenePT-compatible panel and compares Ajay's ridge and FiLM variants against zero and condition-wise mean baselines. Models are trained using Jeff's training targets; the 45 validation targets are reserved for reporting. The held-out test LFC file is never read.

## Inputs

- `project_data/`: Jeff's updated `responses.h5ad` (train + validation only), `gene_embeddings.h5ad`, `splits.csv`, `response_genes.csv`, `benchmark_manifest.json`
- `scGenePT_GO_BP_(D=1536).h5ad`: full source embeddings, stored locally
- `scripts/embedding_ridge.py` and `scripts/film_program_model.py`: Ajay's original files

From the repository root:

```bash
python -m pip install -r requirements-evaluation.txt
python -m evaluation.prepare_final_panel \
  --data-dir project_data \
  --source-embeddings 'scGenePT_GO_BP_(D=1536).h5ad' \
  --out-dir results/evaluation/final_panel
python -m pytest -q tests
```

The panel builder uses exact Ensembl IDs and preserves Jeff's gene order. It writes train/validation NPZs, coverage tables, and a provenance manifest. The original 1,500-gene panel is reduced to 1,348 genes present in the source embeddings; excluded IDs are recorded rather than imputed.

For the model comparison (prefer GPU-enabled Colab for repeated FiLM fitting):

```bash
python -m evaluation.run_comparison \
  --panel-dir results/evaluation/final_panel \
  --out-dir results/evaluation/comparison \
  --steps 250
```

The comparison saves validation predictions, per-target metrics, overall/contrast metrics and training-only model-selection diagnostics. The comparison script is an **exploratory fixed-training-budget evaluation**. Inspect loss traces and prediction RMS before treating its results as converged model performance. Do not compare with earlier 1,500-gene or PCA-substitute experiments.

## Working rules

- Keep `project_data/`, the full scGenePT H5AD, NPZs and model outputs out of Git.
- Do not edit Ajay's model files or Jeff's dataset to use this module.
- Use target, condition and gene IDs for all prediction alignment.
- Never use held-out test LFC to select models, features, thresholds, or analysis choices.
