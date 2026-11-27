"""Agent-edited model file for the churn loop. See program.md for the rules; churn_prepare.py is fixed.

fit_predict(ctx) builds point-in-time features at each training cutoff (ctx.train_cutoffs) and at ctx.T, trains a
LightGBM churn classifier and a LightGBM value regressor, and returns predictions for ctx.test_ids.
"""
import numpy as np
import lightgbm as lgb

PER_CUTOFF = 150_000          # training customers sampled per training cutoff
N_TRAIN_CUTOFFS = 4           # most recent training cutoffs used
LOOKBACK = 180


def feats(tx, t, ids):
    """Basic RFM features at cutoff t (data strictly before t) for ids. Returns (names, float32 matrix)."""
    w = tx.between(t - LOOKBACK, t)
    n = int(max(ids.max(), w.cid.max())) + 1
    cid, dy, pr = w.cid, w.day.astype(np.int32), w.price.astype(np.float64)
    last = np.full(n, -10_000, np.int32)
    np.maximum.at(last, cid, dy)
    first = np.full(n, 10_000, np.int32)
    np.minimum.at(first, cid, dy)
    key = np.unique(cid.astype(np.int64) * 1024 + dy)
    kc = (key // 1024).astype(np.int64)
    F = np.bincount(kc, minlength=n)
    N = np.bincount(cid, minlength=n)
    M = np.bincount(cid, weights=pr, minlength=n)
    online = np.bincount(cid, weights=(w.ch == 2).astype(np.float64), minlength=n)
    rec56 = dy >= t - 56
    F56 = np.bincount(kc[(key % 1024) >= t - 56], minlength=n)
    M56 = np.bincount(cid[rec56], weights=pr[rec56], minlength=n)
    # all-history tenure: first purchase in the data before t
    allw = tx.between(0, t)
    first_all = np.full(n, 10_000, np.int32)
    np.minimum.at(first_all, allw.cid[allw.cid < n], allw.day[allw.cid < n].astype(np.int32))
    cols = {
        "recency": t - last[ids],
        "span180": last[ids] - first[ids],
        "tenure": t - first_all[ids],
        "F180": F[ids], "N180": N[ids], "M180": M[ids] * 100,
        "F56": F56[ids], "M56": M56[ids] * 100,
        "avg_price": M[ids] / np.maximum(N[ids], 1) * 100,
        "online_share": online[ids] / np.maximum(N[ids], 1),
    }
    return list(cols), np.column_stack([np.asarray(v, np.float32) for v in cols.values()])


def fit_predict(ctx):
    rng = np.random.default_rng(ctx.seed)
    Xs, ys, vs = [], [], []
    for t in ctx.train_cutoffs[-N_TRAIN_CUTOFFS:]:
        ids = ctx.population(t)
        if len(ids) > PER_CUTOFF:
            ids = np.sort(rng.choice(ids, PER_CUTOFF, replace=False))
        names, X = feats(ctx.tx, t, ids)
        c, s = ctx.labels(t, ids)
        Xs.append(X); ys.append(c); vs.append(s)
    X = np.vstack(Xs); y = np.concatenate(ys); v = np.concatenate(vs)
    del Xs
    base = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=ctx.num_threads,
                seed=ctx.seed, verbose=-1, deterministic=True, force_row_wise=True)
    clf = lgb.train({**base, "objective": "binary"}, lgb.Dataset(X, y, feature_name=names), num_boost_round=400)
    reg = lgb.train({**base, "objective": "regression"}, lgb.Dataset(X, np.log1p(v * 100), feature_name=names),
                    num_boost_round=300)
    del X
    _, Xt = feats(ctx.tx, ctx.T, ctx.test_ids)
    return {"p_churn": clf.predict(Xt), "value": reg.predict(Xt)}
