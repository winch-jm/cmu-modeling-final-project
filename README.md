# cmu-modeling-final-project
Biological Modeling and Simulation Final Project

Place the extracted Visium data in `data/raw/`, then convert to AnnData
(run from this directory):

```sh
python3 -m pip install -r requirements-anndata.txt
python3 scripts/format_anndata.py
```

Writes eight files to `data/anndata/`: raw and filtered counts for each of
the four samples. Use `--matrix filtered` or `--matrix raw` to select one
matrix type, `--output-dir PATH` to change the destination, and `--overwrite`
to replace existing outputs.

Each file keeps sparse, unnormalized counts in `X`, feature IDs as `var_names`,
gene symbols in `var['gene_symbol']`, spot annotations in `obs`, and full-resolution
pixel coordinates (x, y) in `obsm['spatial']`. Images and scale factors are in
`uns['spatial']`; complete source CSV tables and Excel sheets are retained in
`uns['source_tables']` and `uns['workbook']`. No spots or features are removed.
The tar archive duplicates the extracted inputs and is not converted separately.

## Evaluate the saved Perturb-seq models on a laptop

Obtain `perturbseq_evaluation_1000.tar.gz` from the project maintainer. The
processed evaluation data and checkpoints are distributed separately from Git.
Extract it from the root of a fresh clone:

```bash
tar -xzf /path/to/perturbseq_evaluation_1000.tar.gz
python3 evaluation_bundle/verify.py
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation_bundle/requirements-evaluation.txt
python evaluation_bundle/code/plot_presentation_summary.py \
  --results results/perturbseq_protocols_pca32_1000 \
  --output figures/laptop_evaluation
```

This evaluates all 140 saved Models A–D across 35 experiments and writes figures,
CSVs, and validation reports. It runs on CPU without Slurm or the original large
pseudobulk file. The archive includes frozen evaluation code, processed profiles
and embeddings, split assignments, model/PCA checkpoints, and file checksums.
See `evaluation_bundle/README.md` after extraction for details.

To rebuild the bundle from complete local benchmark outputs:

```bash
python scripts/package_perturbseq_evaluation.py
```

The resulting archive, SHA-256 checksum, manifest, and quickstart are saved under
`artifacts/`. Packaging and evaluation do not retrain models.
