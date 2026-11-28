"""CLIP item vectors (image ViT-B/32, text fallback) reduced by PCA, for candidates and customer-item cosine features."""
import os

import numpy as np
import pandas as pd

CLIP_DIM = 64
_cache = {}


def clip_vectors():
    """(pd.Index of article_id, float32 L2-normalised CLIP_DIM vectors). Image vector where available, else text."""
    if "v" in _cache:
        return _cache["v"]
    d = os.path.expanduser("~/.cache/hm")
    cache = os.path.join(d, f"clip_pca{CLIP_DIM}.npz")   # the PCA pass peaks near 1 GB; later runs load 27 MB
    if os.path.exists(cache):
        z = np.load(cache)
        _cache["v"] = (pd.Index(z["ids"]), z["Z"])
        return _cache["v"]
    im = pd.read_parquet(os.path.join(d, "clip_vitb32.parquet"))
    ids = im["article_id"].to_numpy().astype("int32")
    X = im.drop(columns="article_id").to_numpy(dtype="float32")
    del im
    tx = pd.read_parquet(os.path.join(d, "clip_text_vitb32.parquet"))
    tx = tx[~tx["article_id"].isin(ids)]
    if len(tx):
        # text vectors live in the same joint space; use them for the few articles without an image
        ids = np.concatenate([ids, tx["article_id"].to_numpy().astype("int32")])
        X = np.vstack([X, tx.drop(columns="article_id").to_numpy(dtype="float32")])
    del tx
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    rng = np.random.default_rng(0)
    sub = Xc[rng.choice(len(Xc), size=min(30000, len(Xc)), replace=False)]
    _, _, vt = np.linalg.svd(sub, full_matrices=False)
    Z = (Xc @ vt[:CLIP_DIM].T).astype("float32")
    del X, Xc, sub
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    np.savez(cache, ids=ids, Z=Z)
    _cache["v"] = (pd.Index(ids), Z)
    return _cache["v"]


def customer_vectors(rep, tau=60.0, max_days=365):
    """Recency-weighted mean CLIP vector per customer from rep (cid, article_id, rep_days, rep_n)."""
    items, Z = clip_vectors()
    r = rep[(rep["rep_days"] <= max_days)]
    ii = items.get_indexer(r["article_id"].to_numpy())
    ok = ii >= 0
    r = r[ok]
    ii = ii[ok]
    w = (np.exp(-r["rep_days"].to_numpy() / tau) * r["rep_n"].to_numpy()).astype("float32")
    ucode, uidx = np.unique(r["cid"].to_numpy(), return_inverse=True)
    U = np.zeros((len(ucode), CLIP_DIM), dtype="float32")
    np.add.at(U, uidx, Z[ii] * w[:, None])
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    return pd.Series(np.arange(len(ucode)), index=ucode), U


def pair_cos(cids, aids, cust_row, U, chunk=2_000_000):
    """Cosine of customer CLIP vector and article CLIP vector, NaN when either is missing."""
    items, Z = clip_vectors()
    out = np.full(len(cids), np.nan, dtype="float32")
    for st in range(0, len(cids), chunk):
        ri = cust_row.reindex(cids[st:st + chunk]).to_numpy()
        ii = items.get_indexer(aids[st:st + chunk])
        ok = ~np.isnan(ri) & (ii >= 0)
        out[st:st + chunk][ok] = np.einsum("ij,ij->i", U[ri[ok].astype(int)], Z[ii[ok]])
    return out


def nearest(cust_row, U, pool_ids, n, chunk=20000):
    """Top-n pool articles by cosine for each customer with a vector. Returns a frame cid, article_id, clip_rank."""
    items, Z = clip_vectors()
    pool_ids = np.asarray(pool_ids)
    pi = items.get_indexer(pool_ids)
    pool_ids = pool_ids[pi >= 0]
    P = Z[pi[pi >= 0]]
    ucode = cust_row.index.to_numpy()
    oc, oa, orr = [], [], []
    n = min(n, len(pool_ids) - 1)
    for st in range(0, len(ucode), chunk):
        sc = U[st:st + chunk] @ P.T
        top = np.argpartition(-sc, n, axis=1)[:, :n]
        ts = np.take_along_axis(sc, top, axis=1)
        top = np.take_along_axis(top, np.argsort(-ts, axis=1), axis=1)
        oc.append(np.repeat(ucode[st:st + chunk], n))
        oa.append(pool_ids[top].ravel())
        orr.append(np.tile(np.arange(n, dtype="float32"), len(top)))
    return pd.DataFrame({"cid": np.concatenate(oc).astype("int32"), "article_id": np.concatenate(oa).astype("int32"),
                         "clip_rank": np.concatenate(orr)})
