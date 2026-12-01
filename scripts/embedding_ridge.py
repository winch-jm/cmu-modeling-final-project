"""
Pipeline
  1. load       responses (log fold change, SE) for train + validation targets
  2. embed      target embeddings -> standardise -> PCA (train only) -> unit-variance PCs
  3. select     alpha by CV on training knockdowns (mu recomputed inside every fold)
  4. fit        mu and theta on all training knockdowns
  5. predict    validation knockdowns; score against mean baseline and predict-zero

Self-contained: needs only numpy, pandas, scipy, h5py. Reads project_data/; never opens
the held-out test files.

Usage
  python scripts/embedding_ridge.py
  python scripts/embedding_ridge.py --d 64 --out results/project_data/embedding_ridge.csv
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
PD = ROOT / "project_data"
CONDS = ["Rest", "Stim8hr", "Stim48hr"]


# --------------------------------------------------------------------------
# h5ad helpers
# --------------------------------------------------------------------------
def read_col(grp):
    """One obs/var column from an .h5ad (handles categoricals)."""
    if isinstance(grp, h5py.Group):
        cats = grp["categories"][:].astype(str)
        return np.asarray(pd.Categorical.from_codes(grp["codes"][:], cats))
    vals = grp[:]
    return vals.astype(str) if vals.dtype.kind in "SO" else vals


def read_csr(grp):
    """A CSR matrix from an .h5ad, as a dense array."""
    shape = tuple(grp.attrs["shape"])
    data, idx, ptr = grp["data"][:], grp["indices"][:], grp["indptr"][:]
    out = np.zeros(shape)
    for i in range(shape[0]):
        out[i, idx[ptr[i]:ptr[i + 1]]] = data[ptr[i]:ptr[i + 1]]
    return out


# --------------------------------------------------------------------------
# 1. Load responses
# --------------------------------------------------------------------------
def load_responses(se_floor=0.05):
    """Returns {split: dict(Y, w, n_down, ids, names)} with Y, w shaped (P, C, G)."""
    with h5py.File(PD / "responses.h5ad", "r") as f:
        lfc, se = f["layers"]["log_fc"][:], f["layers"]["lfcSE"][:]
        split = read_col(f["obs"]["benchmark_split"])
        cond = read_col(f["obs"]["culture_condition"])
        tgt = read_col(f["obs"]["target_contrast"])
        tname = read_col(f["obs"]["target_contrast_gene_name"])
        n_down = f["obs"]["n_downstream"][:]
        gene_ids = read_col(f["var"]["gene_id"])
    assert set(split) <= {"train", "validation"}, "test rows found in responses.h5ad"
    G = len(gene_ids)

    out = {}
    for s in ("train", "validation"):
        ids = sorted(set(tgt[split == s]))
        pos = {t: i for i, t in enumerate(ids)}
        P = len(ids)
        Y, S = np.full((P, 3, G), np.nan), np.full((P, 3, G), np.nan)
        ND, names = np.zeros((P, 3)), [""] * P
        for r in np.where(split == s)[0]:
            p, c = pos[tgt[r]], CONDS.index(cond[r])
            Y[p, c], S[p, c], ND[p, c], names[p] = lfc[r], se[r], n_down[r], tname[r]
        assert not np.isnan(Y).any(), f"missing (target, condition) rows in {s}"
        w = 1.0 / np.clip(S, se_floor, None) ** 2
        # a target's own gene (if in the readout panel) is excluded from its row
        own = np.isin(gene_ids[None, :], np.array(ids)[:, None])          # (P, G)
        w[np.broadcast_to(own[:, None, :], w.shape)] = 0.0
        out[s] = dict(Y=Y, w=w, n_down=ND, ids=ids, names=names)
    return out


# --------------------------------------------------------------------------
# 2. Embeddings -> PCs (fit on training targets only)
# --------------------------------------------------------------------------
def embed(train_ids, other_ids, d):
    with h5py.File(PD / "gene_embeddings.h5ad", "r") as f:
        emb = pd.DataFrame(read_csr(f["X"]), index=read_col(f["obs"]["ensembl_gene_id"]))
    Z = emb.loc[train_ids].to_numpy()
    mu, sd = Z.mean(0), Z.std(0) + 1e-8
    _, sv, Vt = np.linalg.svd((Z - mu) / sd, full_matrices=False)
    proj = lambda ids: ((emb.loc[ids].to_numpy() - mu) / sd) @ Vt[:d].T
    scale = proj(train_ids).std(0)                    # unit variance per PC
    var_explained = (sv ** 2 / (sv ** 2).sum())[:d].sum()
    return proj(train_ids) / scale, proj(other_ids) / scale, var_explained


# --------------------------------------------------------------------------
# 3-4. Ridge fit / predict and alpha selection
# --------------------------------------------------------------------------
def fit(E, Y, alpha):
    """mu (C, G) and theta (C, D, G) from training embeddings E (P, D), responses Y (P, C, G)."""
    mu = Y.mean(0)
    A = E.T @ E + alpha * np.eye(E.shape[1])
    theta = np.stack([np.linalg.solve(A, E.T @ (Y[:, c] - mu[c])) for c in range(Y.shape[1])])
    return mu, theta


def predict(mu, theta, E):
    """(P, C, G) = mu + e_p . theta."""
    return mu[None] + np.einsum("pd,cdg->pcg", E, theta)


def select_alpha(E, Y, w, alphas, folds, seed=0):
    """k-fold CV over training knockdowns; mu and theta refit inside every fold."""
    fold = np.random.default_rng(seed).permutation(len(E)) % folds
    errs = []
    for a in alphas:
        err = 0.0
        for f in range(folds):
            te = fold == f
            mu, theta = fit(E[~te], Y[~te], a)
            err += (w[te] * (Y[te] - predict(mu, theta, E[te])) ** 2).sum()
        errs.append(err / w.sum())
    return alphas[int(np.argmin(errs))], errs


# --------------------------------------------------------------------------
# 5. Scoring
# --------------------------------------------------------------------------
def score(preds, data, mu_train):
    """Per (knockdown, condition) pair: Spearman, Pearson, weighted RMSE, and
    dev_pearson = Pearson of (pred - mu) vs (obs - mu), the knockdown-specific part."""
    rows = []
    for p in range(len(data["ids"])):
        for c in range(3):
            obs, w = data["Y"][p, c], data["w"][p, c]
            k = w > 0
            for name, P in preds.items():
                pr = P[p, c]
                dev = pr[k] - mu_train[c][k]
                rows.append(dict(
                    target=data["names"][p], cond=CONDS[c], method=name,
                    n_downstream=data["n_down"][p, c],
                    spearman=spearmanr(pr[k], obs[k]).correlation if pr[k].std() > 0 else np.nan,
                    pearson=pearsonr(pr[k], obs[k])[0] if pr[k].std() > 0 else np.nan,
                    dev_pearson=np.corrcoef(dev, obs[k] - mu_train[c][k])[0, 1]
                    if dev.std() > 1e-12 else np.nan,
                    wrmse=float(np.sqrt((w * (pr - obs) ** 2).sum() / w.sum()))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--d", type=int, default=32, help="embedding PCs")
    ap.add_argument("--alphas", type=float, nargs="+", default=list(10.0 ** np.arange(0, 7)))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=None, help="CSV of per-pair validation scores")
    args = ap.parse_args()

    # 1. load
    data = load_responses()
    tr, va = data["train"], data["validation"]
    P, C, G = tr["Y"].shape
    # 2. embed
    Etr, Eva, ve = embed(tr["ids"], va["ids"], args.d)
    print(f"Train {P} knockdowns, validation {len(va['ids'])}, {G} genes, {C} conditions")
    print(f"Embedding: {args.d} PCs ({ve:.0%} of training embedding variance)")

    # 3. select alpha
    alpha, errs = select_alpha(Etr, tr["Y"], tr["w"], args.alphas, args.folds)
    print(f"\nCV ({args.folds}-fold, weighted MSE):")
    for a, e in zip(args.alphas, errs):
        print(f"  alpha {a:>10g}  {e:.5f}{'  <- chosen' if a == alpha else ''}")
    shrink = P / (P + alpha)
    print(f"  slopes kept at roughly {shrink:.1%} of their unpenalised size "
          f"(each PC has sum e^2 = {P})")

    # 4. fit on all training knockdowns
    mu, theta = fit(Etr, tr["Y"], alpha)
    print(f"\nParameters: (D + 1) x G x C = ({args.d} + 1) x {G} x {C} "
          f"= {(args.d + 1) * G * C:,}")

    # 5. predict and score
    preds = {"embedding_ridge": predict(mu, theta, Eva),
             "mean_baseline": np.broadcast_to(mu, va["Y"].shape),
             "zero": np.zeros_like(va["Y"])}
    df = score(preds, va, mu)
    df.loc[df.method == "zero", "dev_pearson"] = np.nan   # undefined: no prediction
    cols = ["spearman", "pearson", "dev_pearson", "wrmse"]
    order = list(preds)
    show = lambda d: d.groupby("method")[cols].mean().reindex(order).round(4).to_string()
    print(f"\nValidation, mean over {len(va['ids']) * C} (knockdown, condition) pairs:")
    print(show(df))
    strong = df[df.n_downstream >= 10]
    print(f"\nValidation, pairs with >=10 downstream DE genes (n={len(strong) // len(order)}):")
    print(show(strong))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"\nSaved per-pair scores to {args.out}")


if __name__ == "__main__":
    main()
