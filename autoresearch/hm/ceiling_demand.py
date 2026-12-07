"""Which number is right for knowing each item's sales during the week? (week of 19 August 2020, analysis only)

Loop R retrained the production ranker on the four earlier weeks with the item's sales that week as an extra feature
(its count included the customer's own purchase) and got MAP@12 0.039 from 0.035. Loop P stacked "the share of
everyone else who bought the item that week" on top of the system's score, trained on the same week split by customer,
and got 0.070 from 0.034. This script trains the same ranker both ways on the same rows, with three versions of the
feature:

  incl   share of the week's buyers who bought the item, counting the customer (loop R's version)
  loo    the same share among the other buyers, leaving the customer out (loop P's version). A buyer of an item sees
         one purchase less than a non-buyer of the same item, so a model that can tell items apart and is trained on
         the same week can learn that shift.
  other  the share among the other half of the week's buyers only, so all customers in a half see the same value for
         an item and there is no such shift

Each comes with its value relative to the customer's highest candidate, as in loop P. Rankers are trained on buyers in
half A, either on the week before (candidates from 12 Aug, that week's purchases, the feature computed on that week) or
on the same week, and scored on buyers in half B of the week of 19 Aug. Loop P's residual stacker is reproduced too.

Reads ~/.cache/hm/rprobe (loop R's frames). Aggregates only.
Usage: autoresearch/hm/locked.py <log> autoresearch/hm/ceiling_demand.py
"""
import gc
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

D = os.path.expanduser("~/.cache/hm")
P = os.path.join(D, "rprobe")
W = pd.Timestamp("2020-08-19")
W0 = pd.Timestamp("2020-08-12")
K = 12
THREADS = 8
T0 = time.time()
rng = np.random.default_rng(0)
EXTRA = ["incl", "incl_rel", "loo", "loo_rel", "other", "other_rel"]


def log(s):
    print(f"{s}  ({time.time() - T0:.0f}s)", flush=True)


def half_c(c):
    return ((np.asarray(c).astype(np.int64) * 2654435761) % 1000) < 500


def map12(cid, y, s, n_true):
    o = np.lexsort((-s, cid))
    c, yy = cid[o], y[o].astype(np.float64)
    start = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    pos = np.arange(len(c)) - np.repeat(start, np.diff(np.r_[start, len(c)]))
    m = pos < K
    c, yy, pos = c[m], yy[m], pos[m]
    hits = pd.Series(yy).groupby(c).cumsum().to_numpy()
    prec = np.where(yy > 0, hits / (pos + 1), 0.0)
    ap = pd.Series(prec).groupby(c).sum()
    return float((ap.reindex(n_true.index).fillna(0) / np.minimum(n_true, K)).mean())


def week_truth(t0):
    tx = pd.read_parquet(os.path.join(D, "transactions.parquet"), columns=["t_dat", "cid", "article_id"],
                         filters=[("t_dat", ">=", t0), ("t_dat", "<", t0 + pd.Timedelta(days=7))])
    return tx[["cid", "article_id"]].drop_duplicates().reset_index(drop=True).astype("int64")


def demand_cols(cid, art, y, truth):
    """The three versions of the item's sales that week, and each relative to the customer's best candidate."""
    a = pd.Series(art)
    nb = truth["cid"].nunique()
    n_item = a.map(truth.groupby("article_id").size()).fillna(0).to_numpy(np.float32)
    th = half_c(truth["cid"].to_numpy())
    ta, tb = truth[th], truth[~th]
    share_a = a.map(ta.groupby("article_id").size() / ta["cid"].nunique()).fillna(0).to_numpy(np.float32)
    share_b = a.map(tb.groupby("article_id").size() / tb["cid"].nunique()).fillna(0).to_numpy(np.float32)
    out = {"incl": n_item / nb,
           "loo": (n_item - y) / (nb - 1),
           "other": np.where(half_c(cid), share_b, share_a)}          # a customer in half A sees half B's share
    for k in ("incl", "loo", "other"):
        mx = pd.Series(out[k]).groupby(cid).transform("max").to_numpy(np.float32)
        out[k + "_rel"] = out[k] - mx
    return out


def load(path, feats, with_score):
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    X = np.empty((n, len(feats) + len(EXTRA)), dtype=np.float32)
    cid = np.empty(n, dtype=np.int64)
    art = np.empty(n, dtype=np.int64)
    score = np.empty(n, dtype=np.float32) if with_score else None
    st = 0
    for i in range(pf.num_row_groups):
        f = pf.read_row_group(i, columns=["cid", "article_id"] + (["score"] if with_score else []) + feats).to_pandas()
        k = len(f)
        cid[st:st + k] = f["cid"].to_numpy()
        art[st:st + k] = f["article_id"].to_numpy()
        if with_score:
            score[st:st + k] = f["score"].to_numpy()
        for j, c in enumerate(feats):
            X[st:st + k, j] = f[c].to_numpy(dtype=np.float32)
        st += k
        del f
    return X, cid, art, score


def fit(Xf, yf, cf, mask, cols, init=None, small=False):
    import lightgbm as lgb
    idx = np.flatnonzero(mask)
    idx = idx[np.isin(cf[idx], np.unique(cf[idx][yf[idx] == 1]))]
    idx = idx[np.argsort(cf[idx], kind="stable")]
    X = Xf[np.ix_(idx, cols)]
    y, cid = yf[idx], cf[idx]
    groups = np.diff(np.r_[np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]]), len(cid)])
    if small:      # loop P's residual stacker
        kw = dict(n_estimators=150, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1)
    else:          # the production ranker's settings
        kw = dict(n_estimators=300, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8)
    r = lgb.LGBMRanker(objective="lambdarank", learning_rate=0.05, num_threads=THREADS, seed=42, deterministic=True,
                       verbose=-1, **kw)
    r.fit(X, y, group=groups, init_score=None if init is None else init[idx])
    del X
    return r


def predict(r, Xf, idx, cols):
    out = np.empty(len(idx), dtype=np.float64)
    for st in range(0, len(idx), 1_000_000):
        out[st:st + 1_000_000] = r.predict(Xf[np.ix_(idx[st:st + 1_000_000], cols)], num_threads=THREADS)
    return out


if __name__ == "__main__":
    feats = [c for c in pq.ParquetFile(os.path.join(P, "inf_0819.parquet")).schema_arrow.names
             if c not in ("cid", "article_id", "score", "y")]
    nf = len(feats)
    ci = {c: i for i, c in enumerate(feats + EXTRA)}

    # ---- the week being predicted
    X, cid, art, s_prod = load(os.path.join(P, "inf_0819.parquet"), feats, True)
    truth = week_truth(W)
    lk = np.unique((truth["cid"].to_numpy().astype(np.int64) << 30) | truth["article_id"].to_numpy().astype(np.int64))
    y = np.isin((cid << 30) | art, lk).astype(np.int8)
    for k, v in demand_cols(cid, art, y, truth).items():
        X[:, ci[k]] = v
    hc = half_c(cid)
    ev = np.flatnonzero(~hc)
    n_true = truth[~half_c(truth["cid"].to_numpy())].groupby("cid").size()
    ce, ye = cid[ev], y[ev]
    log(f"week of {W.date()}: {len(y):,} candidates, {int(y.sum()):,} bought; scoring on {len(n_true):,} buyers in half B")

    # ---- the week before
    PX, pcid, part, _ = load(os.path.join(P, f"full_{W0.date()}.parquet"), feats, False)
    ptruth = week_truth(W0)
    lk = np.unique((ptruth["cid"].to_numpy().astype(np.int64) << 30) | ptruth["article_id"].to_numpy().astype(np.int64))
    py = np.isin((pcid << 30) | part, lk).astype(np.int8)
    for k, v in demand_cols(pcid, part, py, ptruth).items():
        PX[:, ci[k]] = v
    phc = half_c(pcid)
    del part, lk
    gc.collect()
    log(f"week of {W0.date()}: {len(py):,} candidates, {int(py.sum()):,} bought")

    print(f"\nMAP@12 on half B of the week of {W.date()}")
    print(f"  perfect ranking of the candidates   {map12(ce, ye, ye + 1e-6 * rng.random(len(ye)), n_true):.4f}")
    print(f"  production ranker                   {map12(ce, ye, s_prod[ev], n_true):.4f}")
    for k in ("incl", "loo", "other"):
        print(f"  ranking by '{k}' alone{'':<{14 - len(k)}}{map12(ce, ye, X[ev, ci[k]] + 1e-9 * rng.random(len(ev)), n_true):.4f}")
    print(f"  ranking by last week's sales alone   {map12(ce, ye, X[ev, ci['a_n1w']] + 1e-9 * rng.random(len(ev)), n_true):.4f}")

    variants = {"no extra feature": [], "+ incl": ["incl", "incl_rel"], "+ loo": ["loo", "loo_rel"],
                "+ other": ["other", "other_rel"]}
    res = {}
    for regime, (XX, yy, cc, tr) in (("trained on the week before", (PX, py, pcid, phc)),
                                     ("trained on the same week", (X, y, cid, hc))):
        print(f"\n  production ranker settings, {regime} (buyers in half A), all 43 features")
        for v, extra in variants.items():
            cols = list(range(nf)) + [ci[c] for c in extra]
            r = fit(XX, yy, cc, tr, cols)
            m = map12(ce, ye, predict(r, X, ev, cols), n_true)
            res[(regime, v)] = m
            base = res[(regime, "no extra feature")]
            print(f"    {v:<18} {m:.4f}   {m - base:+.4f}", flush=True)
            del r
            gc.collect()

    print("\n  loop P's residual stacker (from the production score; score, c_days, c_n6w), trained on the same week")
    S = np.column_stack([s_prod, X[:, ci["c_days"]], X[:, ci["c_n6w"]]] + [X[:, ci[c]] for c in EXTRA]).astype(np.float32)
    sc = {c: i for i, c in enumerate(["score", "c_days", "c_n6w"] + EXTRA)}
    samp = hc & ((y == 1) | (rng.random(len(y)) < 0.3))
    sbase = None
    for v, extra in variants.items():
        if v == "+ incl":
            continue
        cols = [sc["score"], sc["c_days"], sc["c_n6w"]] + [sc[c] for c in extra]
        r = fit(S, y, cid, samp, cols, init=s_prod.astype(np.float64), small=True)
        m = map12(ce, ye, s_prod[ev] + predict(r, S, ev, cols), n_true)
        sbase = m if sbase is None else sbase
        print(f"    {v:<18} {m:.4f}   {m - sbase:+.4f}", flush=True)
    log("done")
