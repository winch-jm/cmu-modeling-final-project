from dataclasses import dataclass
from pathlib import Path
import json

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

CONDITIONS = ("Rest", "Stim8hr", "Stim48hr")
ALLOWED_SPLITS = ("train", "validation")


def _strings(values):
    return np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x)
                       for x in values], dtype=str)


def _column(group, key):
    """Read a standard AnnData HDF5 vector or categorical column."""
    obj = group[key]
    if isinstance(obj, h5py.Dataset):
        return _strings(obj[()]) if obj.dtype.kind in ("O", "S", "U") else obj[()]
    if "codes" not in obj or "categories" not in obj:
        raise ValueError(f"Unsupported H5AD column encoding: {key}")
    codes = np.asarray(obj["codes"][()], dtype=int)
    categories = _strings(obj["categories"][()])
    if np.any((codes < 0) | (codes >= len(categories))):
        raise ValueError(f"Missing/invalid categories in {key}")
    return categories[codes]


def _read_rows(dataset, indices):
    """HDF5 fancy indexing requires ordered, unique integer row indices."""
    indices = np.asarray(indices, dtype=int)
    if indices.size == 0:
        raise ValueError("Requested split has no observations")
    order = np.argsort(indices)
    sorted_rows = dataset[indices[order], :]
    return np.asarray(sorted_rows)[np.argsort(order), :]


@dataclass(frozen=True)
class BenchmarkData:
    split: str
    target_ids: tuple[str, ...]
    conditions: tuple[str, ...]
    gene_ids: tuple[str, ...]
    y: np.ndarray                  # target x condition x response gene
    se: np.ndarray                 # target x condition x response gene
    target_embeddings: np.ndarray  # target x embedding dimension

    def __post_init__(self):
        p, c, g = len(self.target_ids), len(self.conditions), len(self.gene_ids)
        if self.y.shape != (p, c, g) or self.se.shape != (p, c, g):
            raise ValueError("Response arrays do not match the declared IDs")
        if self.target_embeddings.shape[0] != p:
            raise ValueError("Embedding rows do not match targets")
        if not np.isfinite(self.y).all():
            raise ValueError("Nonfinite LFCs")
        if not (np.isfinite(self.se).all() and (self.se > 0).all()):
            raise ValueError("Standard errors must be finite and positive")


def load_benchmark(data_dir: str | Path, *, split: str) -> BenchmarkData:
    """Load train/validation benchmark with strict target and gene-ID alignment.

    Parameters
    ----------
    data_dir: path to notebooks/benchmark_selection
    split: 'train' or 'validation'. Test is deliberately not supported.

    Never use validation labels to fit models, choose hyperparameters, choose
    subsets or derive preprocessing. Model fitting must use split='train'.
    """
    if split not in ALLOWED_SPLITS:
        raise ValueError("Only 'train' or 'validation' allowed. Held-out test labels are sealed.")
    folder = Path(data_dir)
    partitions = pd.read_csv(folder / "splits.csv", dtype=str)
    if not {"split", "target_contrast"}.issubset(partitions.columns):
        raise ValueError("Unexpected splits.csv schema")
    if partitions.target_contrast.isna().any() or partitions.target_contrast.duplicated().any():
        raise ValueError("Missing/duplicate targets in splits.csv")
    if not set(partitions.split).issubset({"train", "validation", "test"}):
        raise ValueError("Unexpected split labels")
    targets = tuple(sorted(partitions.loc[partitions.split == split, "target_contrast"]))
    allowed = dict(zip(partitions.target_contrast, partitions.split))
    gene_table = pd.read_csv(folder / "response_genes.csv", dtype={"gene_id": str})
    ordered = gene_table.sort_values("response_gene_order")
    gene_ids = tuple(ordered.gene_id.astype(str))
    if len(set(gene_ids)) != len(gene_ids):
        raise ValueError("Duplicate response gene IDs")
    if not np.array_equal(ordered.response_gene_order.to_numpy(), np.arange(len(ordered))):
        raise ValueError("response_gene_order must be consecutive starting from zero")
    with open(folder / "benchmark_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest["selected_target_count"] != len(partitions):
        raise ValueError("Split count disagrees with manifest")
    if manifest["split_counts"][split] != len(targets):
        raise ValueError("Split size disagrees with manifest")
    if manifest["responses"]["response_gene_count"] != len(gene_ids):
        raise ValueError("Response gene count disagrees with manifest")
    with h5py.File(folder / "responses.h5ad", "r") as f:
        obs = f["obs"]
        row_targets = _column(obs, "target_contrast")
        row_conditions = _column(obs, "culture_condition")
        row_split = _column(obs, "benchmark_split") if "benchmark_split" in obs else None
        genes = _column(f["var"], "gene_id")
        if tuple(genes) != gene_ids:
            raise ValueError("H5AD response-gene order differs from response_genes.csv")
        if len(row_targets) != f["X"].shape[0]:
            raise ValueError("Observation count mismatch")
        if any(allowed.get(t) not in ("train", "validation") for t in row_targets):
            raise ValueError("responses.h5ad contains test/unknown target(s); refuse to load")
        if row_split is not None and any(allowed.get(t) != s for t, s in zip(row_targets, row_split)):
            raise ValueError("H5AD split labels disagree with splits.csv")
        lookup = {}
        for i, (target, condition) in enumerate(zip(row_targets, row_conditions)):
            if condition not in CONDITIONS:
                raise ValueError(f"Unexpected condition: {condition}")
            key = (target, condition)
            if key in lookup:
                raise ValueError(f"Duplicate response row: {key}")
            lookup[key] = i
        keys = [(t, c) for t in targets for c in CONDITIONS]
        if any(key not in lookup for key in keys):
            raise ValueError("Missing target-condition response combination")
        row_indices = [lookup[k] for k in keys]
        y = _read_rows(f["X"], row_indices).reshape(len(targets), len(CONDITIONS), len(gene_ids))
        se = _read_rows(f["layers/lfcSE"], row_indices).reshape(y.shape)
    with h5py.File(folder / "gene_embeddings.h5ad", "r") as f:
        embedding_targets = _column(f["obs"], "target_contrast")
        if len(set(embedding_targets)) != len(embedding_targets):
            raise ValueError("Duplicate target embedding IDs")
        lookup = {t: i for i, t in enumerate(embedding_targets)}
        if any(t not in lookup for t in targets):
            raise ValueError("Missing embedding for a target")
        matrix = f["X"]
        if isinstance(matrix, h5py.Group):
            arr = sparse.csr_matrix((matrix["data"][()], matrix["indices"][()],
                                     matrix["indptr"][()]), shape=tuple(matrix.attrs["shape"]))
            embeddings = arr[[lookup[t] for t in targets], :].toarray()
        else:
            embeddings = np.asarray(matrix[()][[lookup[t] for t in targets]])
    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite embedding values")
    return BenchmarkData(split, targets, CONDITIONS, gene_ids, y, se, embeddings)
