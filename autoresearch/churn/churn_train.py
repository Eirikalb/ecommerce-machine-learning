"""Agent-edited model file for the churn loop. See program.md for the rules; churn_prepare.py is fixed.

fit_predict(ctx) builds point-in-time features at each training cutoff (ctx.train_cutoffs) and at ctx.T, trains a
LightGBM churn classifier and a LightGBM value regressor, and returns predictions for ctx.test_ids.
"""
import numpy as np
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1

PER_CUTOFF = 150_000          # training customers sampled per training cutoff
N_TRAIN_CUTOFFS = 4           # most recent training cutoffs used
LOOKBACK = 180
USE_BG = True                 # C1: BG/NBD + Gamma-Gamma outputs as features
BG_ONLY = False               # C1: return the BG/NBD model alone


def purchase_days(w):
    """Distinct (cid, day) pairs of a Tx slice, sorted by day, without an int64 sort of the whole slice."""
    d = w.day
    edges = np.r_[0, np.nonzero(np.diff(d))[0] + 1, len(d)]
    cs, ds = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        u = np.unique(w.cid[a:b])
        cs.append(u); ds.append(np.full(len(u), d[a], np.int16))
    return np.concatenate(cs), np.concatenate(ds).astype(np.int32)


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


# ---------------------------------------------------------------------------------------------------------------
# C1: BG/NBD (Fader, Hardie & Lee 2005) and Gamma-Gamma spend, fitted by maximum likelihood with scipy at each cutoff
# on a sample of everyone with a purchase before the cutoff. Time unit: weeks. A "transaction" is a purchase day.

BG_FIT_N = 150_000
TAU_W = 56 / 7.0


def _bg_summary(tx, t, n):
    """Per-cid arrays (length n) over all history before t: nd purchase days, first and last day, spend."""
    w = tx.between(0, t)
    kc, kd = purchase_days(w)
    nd = np.bincount(kc, minlength=n)
    first = np.full(n, 10_000, np.int64); np.minimum.at(first, kc, kd)
    last = np.full(n, -1, np.int64); np.maximum.at(last, kc, kd)
    spend = np.bincount(w.cid, weights=w.price.astype(np.float64), minlength=n) * 100
    return nd, first, last, spend


def _bg_take(S, t, ids):
    nd, first, last, spend = (a[ids] for a in S)
    return ((nd - 1).astype(np.float64), (last - first) / 7.0, (t - first) / 7.0,
            np.maximum(spend / np.maximum(nd, 1), 1e-3))


def _bg_nll(p, x, txr, T_):
    r, alpha, a, b = np.exp(p)
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    A3 = -(r + x) * np.log(alpha + T_)
    with np.errstate(divide="ignore"):
        A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + txr), -np.inf)
    return -(A1 + A2 + np.logaddexp(A3, A4)).sum() / len(x)


def _gg_nll(p, x, m):
    pp, q, g = np.exp(p)
    return -(gammaln(pp * x + q) - gammaln(pp * x) - gammaln(q) + q * np.log(g) + (pp * x - 1) * np.log(m)
             + pp * x * np.log(x) - (pp * x + q) * np.log(g + m * x)).sum() / len(x)


def bg_features(tx, t, ids, rng):
    """P(churn), P(alive), E[purchase days in 56d], Gamma-Gamma mean spend and their product, at cutoff t."""
    n = int(max(ids.max(), tx.cid.max())) + 1
    S = _bg_summary(tx, t, n)
    seen = np.nonzero(S[0] > 0)[0]
    fit_ids = np.sort(rng.choice(seen, min(BG_FIT_N, len(seen)), replace=False))
    x, txr, T_, m = _bg_take(S, t, fit_ids)
    r, alpha, a, b = np.exp(minimize(_bg_nll, np.log([0.5, 5.0, 0.5, 2.0]), args=(x, txr, T_), method="L-BFGS-B",
                                     bounds=[(-8, 6)] * 4).x)
    rep = x > 0
    pp, q, g = np.exp(minimize(_gg_nll, np.log([2.0, 3.0, 10.0]), args=(x[rep] + 1, m[rep]), method="L-BFGS-B",
                               bounds=[(-6, 8)] * 3).x)
    m_pop = m.mean()
    x, txr, T_, m = _bg_take(S, t, ids)
    ratio = np.where(x > 0, (a / np.maximum(b + x - 1, 1e-12)) * ((alpha + T_) / (alpha + txr)) ** (r + x), 0.0)
    p_alive = 1.0 / (1.0 + ratio)
    p_zero = ((alpha + T_) / (alpha + T_ + TAU_W)) ** (r + x)
    p_churn = 1 - p_alive + p_alive * p_zero
    z = TAU_W / (alpha + T_ + TAU_W)
    e_purch = ((a + b + x - 1) / (a - 1) * (1 - p_zero * hyp2f1(r + x, b + x, a + b + x - 1, z))) / (1 + ratio)
    gg = np.where(x > 0, pp * (g + (x + 1) * m) / (pp * (x + 1) + q - 1), m_pop)
    cols = {"bg_p_churn": p_churn, "bg_p_alive": p_alive, "bg_e_purch": e_purch, "gg_mean": gg,
            "bg_value": e_purch * gg}
    return list(cols), np.column_stack([np.nan_to_num(np.asarray(v, np.float64)).astype(np.float32)
                                        for v in cols.values()])


def build(tx, t, ids, rng):
    names, X = feats(tx, t, ids)
    if USE_BG:
        n2, X2 = bg_features(tx, t, ids, rng)
        names, X = names + n2, np.hstack([X, X2])
    return names, X


def fit_predict(ctx):
    rng = np.random.default_rng(ctx.seed)
    if BG_ONLY:
        names, X = bg_features(ctx.tx, ctx.T, ctx.test_ids, rng)
        return {"p_churn": X[:, names.index("bg_p_churn")], "value": X[:, names.index("bg_value")]}
    Xs, ys, vs = [], [], []
    for t in ctx.train_cutoffs[-N_TRAIN_CUTOFFS:]:
        ids = ctx.population(t)
        if len(ids) > PER_CUTOFF:
            ids = np.sort(rng.choice(ids, PER_CUTOFF, replace=False))
        names, X = build(ctx.tx, t, ids, rng)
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
    _, Xt = build(ctx.tx, ctx.T, ctx.test_ids, rng)
    return {"p_churn": clf.predict(Xt), "value": reg.predict(Xt)}
