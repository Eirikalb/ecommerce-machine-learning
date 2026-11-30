"""Agent-edited model file for the churn loop. See program.md for the rules; churn_prepare.py is fixed.

fit_predict(ctx) builds point-in-time features at each training cutoff (ctx.train_cutoffs) and at ctx.T, trains a
LightGBM churn classifier and a LightGBM value regressor, and returns predictions for ctx.test_ids.
"""
import os

import numpy as np
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1

PER_CUTOFF = 150_000          # training customers sampled per training cutoff (C1-C30: 150k)
N_TRAIN_CUTOFFS = 4           # most recent training cutoffs used. C31: 6 x 100k: screen +0.0005 (06-02 +0.001)
ROW_BUDGET = 0                # C31b: 600k rows over up to 6 cutoffs: full 0.828978 (+0.00015); C38 on C35:
                              # screen +0.0003 (06-02 +0.0005): the market state already carries most of it. Off
LOOKBACK = 180
LAST = {}                     # the last fitted models, for analysis only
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


# ---------------------------------------------------------------------------------------------------------------
# C2: rich RFM. Windowed and time-decayed purchase days and spend, inter-purchase-time statistics, "overdue" ratios.

HIST = 365
USE_RICH = True
# C16: sequence. Trend of the inter-purchase times (OLS slope of log gap on its order, and the last 3 gaps vs the
# earlier ones) and the last basket: all items on markdown, markdown share, size and spend vs the usual, channel.
USE_SEQ = False              # C16 screen 0.817999 (-0.00005 vs C10c screen 0.818046): off
# C28: renewal estimate from the customer's own gaps in the year: among their gaps longer than the current silence
# r, the share longer than r + 56 (P(no purchase in the next 56 days | silent for r)), smoothed with a prior of
# RENEW_A pseudo-gaps at the population rate; and the share of their gaps longer than r.
USE_RENEW = False            # C28 screen 0.821538 (+0.000006 vs C25 0.821532): off
# C30: weekly rhythm. Share of the customer's purchase days in the year on Saturday / Sunday, number of distinct
# weekdays used, and the share of purchase days in the first week of a month (payday shoppers).
USE_WEEK = False            # C30 screen 0.821370 (see the C29 screen reference in agenda)
# C35: market state at the cutoff (the same value for every customer at t): online share of the items sold in the
# last 28 days, and units sold in the last 28 days vs the same 28 days one year earlier (NaN before the data).
USE_MARKET = True
MARKET_PLUS = False          # C36 + last-window market churn rate, online-share trend: screen -0.0001: off
MARKET_REL = False           # C40 customer relative to the market: screen ~0 (-0.0003, +0.0003): off


SEG_NOW = False              # C37 segment excess churn, last completed window: screen -0.0005 (06-02 -0.0012): off


def _seg_key(tx, t, ids):
    """Segment at t: online-share band (0, (0, .5), [.5, 1), 1) x purchase-day band (1, 2-3, 4-7, 8+), 180 days."""
    w = tx.between(t - LOOKBACK, t)
    n = int(max(ids.max(), w.cid.max())) + 1
    items = np.bincount(w.cid, minlength=n)[ids].astype(np.float64)
    on = np.bincount(w.cid, weights=(w.ch == 2).astype(np.float64), minlength=n)[ids] / np.maximum(items, 1)
    kc, _ = purchase_days(w)
    nd = np.bincount(kc, minlength=n)[ids]
    ob = np.where(on == 0, 0, np.where(on < 0.5, 1, np.where(on < 1, 2, 3)))
    return ob * 4 + np.digitize(nd, [2, 4, 8])


def seg_now(tx, t, ids):
    t0 = t - 56
    if t0 - LOOKBACK < 0:
        return ["seg_excess_last"], np.full((len(ids), 1), np.nan, np.float32)
    pop = np.unique(tx.between(t0 - LOOKBACK, t0).cid)
    churn = ~np.isin(pop, np.unique(tx.between(t0, t).cid), assume_unique=True)
    k0 = _seg_key(tx, t0, pop)
    rate = (np.bincount(k0, weights=churn.astype(np.float64), minlength=16) + 1) / (np.bincount(k0, minlength=16) + 2)
    ex = rate - churn.mean()
    return ["seg_excess_last"], ex[_seg_key(tx, t, ids)][:, None].astype(np.float32)


USE_CHANNEL_REC = False      # C43 channel recency: screen +0.0005; full first 4 windows +0.0001 mean: off


def channel_rec(tx, t, ids):
    w = tx.between(t - 365, t)
    n = int(max(ids.max(), w.cid.max())) + 1
    cols = {}
    for name, c in (("store", 1), ("online", 2)):
        m = w.ch == c
        last = np.full(n, -10_000, np.int32)
        np.maximum.at(last, w.cid[m], w.day[m].astype(np.int32))
        key = np.unique(w.cid[m].astype(np.int64) * 1024 + (w.day[m].astype(np.int64) - (t - 400)))
        cnt = np.bincount(key // 1024, minlength=n)
        r = (t - last[ids]).astype(np.float64)
        cols[f"rec_{name}"] = np.where(r > 1000, np.nan, r)
        cols[f"days_{name}_365"] = cnt[ids].astype(np.float64)
    names = list(cols)
    return names, np.column_stack([cols[k] for k in names]).astype(np.float32)


def market(tx, t, ids):
    w = tx.between(t - 28, t)
    on = float((w.ch == 2).mean()) if len(w) else np.nan
    ly = tx.between(t - 365 - 28, t - 365) if t - 365 - 28 >= 0 else None
    yoy = len(w) / max(len(ly), 1) if ly is not None else np.nan
    names = ["mkt_online_28", "mkt_yoy_28"]
    vals = [on, yoy]
    if MARKET_PLUS:
        p = tx.between(t - 112, t - 28)
        vals.append(on - float((p.ch == 2).mean()) if len(p) else np.nan)
        t0 = t - 56                                  # last cutoff whose 56-day outcome has ended by t
        if t0 - LOOKBACK >= 0:
            act = np.unique(tx.between(t0 - LOOKBACK, t0).cid)
            back = np.unique(tx.between(t0, t).cid)
            vals.append(1.0 - np.isin(act, back, assume_unique=True).mean())
        else:
            vals.append(np.nan)
        names += ["mkt_online_trend", "mkt_churn_last"]
    return names, np.column_stack([np.full(len(ids), v) for v in vals]).astype(np.float32)
RENEW_A = 2.0


def rich_rfm(tx, t, ids):
    allw = tx.between(0, t)
    n = int(max(ids.max(), allw.cid.max())) + 1
    first_all = np.full(n, 10_000, np.int32)
    np.minimum.at(first_all, allw.cid, allw.day.astype(np.int32))
    del allw
    w = tx.between(max(0, t - HIST), t)
    cid = w.cid
    age = (t - w.day.astype(np.int32)).astype(np.float32)          # days before t, >= 1
    pr = w.price.astype(np.float32) * 100
    kc, kd = purchase_days(w)
    kage = (t - kd).astype(np.float32)
    out = {}
    for wk in (1, 2, 4, 8, 26):
        m = kage <= 7 * wk
        out[f"days_{wk}w"] = np.bincount(kc[m], minlength=n)
        m2 = age <= 7 * wk
        out[f"spend_{wk}w"] = np.bincount(cid[m2], weights=pr[m2], minlength=n)
    for hl in (7, 28, 90):
        out[f"ddays_hl{hl}"] = np.bincount(kc, weights=0.5 ** (kage / hl), minlength=n)
        out[f"dspend_hl{hl}"] = np.bincount(cid, weights=pr * 0.5 ** (age / hl), minlength=n)
    nd = np.bincount(kc, minlength=n).astype(np.float64)
    last = np.full(n, -10_000, np.int32)
    np.maximum.at(last, kc, kd)
    o = np.argsort(kc, kind="stable")                               # (cid, day) order
    kc, kd = kc[o], kd[o]
    same = kc[1:] == kc[:-1]
    gap = (kd[1:] - kd[:-1]).astype(np.float64)[same]
    gc = kc[1:][same]
    ng = np.bincount(gc, minlength=n).astype(np.float64)
    sg = np.bincount(gc, weights=gap, minlength=n)
    sg2 = np.bincount(gc, weights=gap ** 2, minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_gap = np.where(ng > 0, sg / np.maximum(ng, 1), np.nan)
        std_gap = np.where(ng > 1, np.sqrt(np.maximum(sg2 / np.maximum(ng, 1) - mean_gap ** 2, 0)), np.nan)
        lastgap = np.full(n, np.nan)
        if len(gc):
            ends = np.r_[np.nonzero(np.diff(gc))[0], len(gc) - 1]
            lastgap[gc[ends]] = gap[ends]
        rec = (t - last).astype(np.float64)
        tenure = (t - first_all).astype(np.float64)
        rate = nd / np.maximum(np.minimum(tenure, HIST), 1)
        items = np.bincount(cid, minlength=n).astype(np.float64)
        spend = np.bincount(cid, weights=pr, minlength=n).astype(np.float64)
        out.update({
            "n_days_365": nd, "items_365": items, "spend_365": spend,
            "items_per_day": items / np.maximum(nd, 1), "spend_per_day": spend / np.maximum(nd, 1),
            "mean_gap": mean_gap, "std_gap": std_gap, "cv_gap": std_gap / mean_gap, "last_gap": lastgap,
            "rate_365": rate, "overdue": rec / mean_gap, "overdue_last": rec / lastgap, "overdue_rate": rec * rate,
            "overdue_z": (rec - mean_gap) / std_gap,
        })
        if USE_SEQ and len(gc):
            starts = np.r_[0, np.nonzero(np.diff(gc))[0] + 1]
            lens = np.diff(np.r_[starts, len(gc)])
            idx = (np.arange(len(gc)) - np.repeat(starts, lens)).astype(np.float64)
            lg = np.log1p(gap)
            S1 = np.bincount(gc, weights=idx, minlength=n)
            S2 = np.bincount(gc, weights=idx ** 2, minlength=n)
            Sg = np.bincount(gc, weights=lg, minlength=n)
            Sig = np.bincount(gc, weights=idx * lg, minlength=n)
            den = ng * S2 - S1 ** 2
            out["log_gap_slope"] = np.where(ng >= 3, (ng * Sig - S1 * Sg) / np.where(den > 0, den, np.nan), np.nan)
            late = (np.repeat(lens, lens) - 1 - idx) < 3
            nl = np.bincount(gc[late], minlength=n).astype(np.float64)
            ml = np.bincount(gc[late], weights=gap[late], minlength=n) / np.maximum(nl, 1)
            ne = ng - nl
            me = np.bincount(gc[~late], weights=gap[~late], minlength=n) / np.maximum(ne, 1)
            out["gap_last3_ratio"] = np.where(ne >= 2, ml / me, np.nan)
        elif USE_SEQ:
            out["log_gap_slope"] = np.full(n, np.nan)
            out["gap_last3_ratio"] = np.full(n, np.nan)
        if USE_WEEK:                                                 # C30 (kc, kd: purchase days in the year)
            wd = (kd + 3) % 7                                        # day 0 = 2018-09-20, a Thursday: 0 = Monday
            dom = (np.datetime64("2018-09-20") + kd.astype("timedelta64[D]")).astype("datetime64[D]")
            first_wk = (dom - dom.astype("datetime64[M]")).astype(np.int64) < 7
            out["weekend_share"] = np.bincount(kc, weights=(wd >= 5).astype(np.float64), minlength=n) / np.maximum(nd, 1)
            out["n_weekdays"] = (np.bincount(kc * 7 + wd, minlength=n * 7).reshape(n, 7) > 0).sum(1)
            out["month_start_share"] = np.bincount(kc, weights=first_wk.astype(np.float64), minlength=n) / np.maximum(nd, 1)
        if USE_RENEW:
            rg = rec[gc] if len(gc) else np.zeros(0)
            longer = (gap > rg).astype(np.float64)
            beyond = (gap > rg + 56).astype(np.float64)
            nl = np.bincount(gc, weights=longer, minlength=n)
            nb = np.bincount(gc, weights=beyond, minlength=n)
            prior = nb.sum() / max(nl.sum(), 1.0)
            out["renew_p56"] = np.where(ng > 0, (nb + RENEW_A * prior) / (nl + RENEW_A), np.nan)
            out["renew_longer"] = np.where(ng > 0, nl / np.maximum(ng, 1), np.nan)
    names = list(out)
    X = np.column_stack([np.asarray(out[k])[ids].astype(np.float32) for k in names])
    X[~np.isfinite(X)] = np.nan
    return names, X


# ---------------------------------------------------------------------------------------------------------------
# C4: mix and behaviour. Channel share and its shift, discount share (price vs the article's max price in the year
# before t), category breadth, and whether the customer's favourite department is fading in the assortment.

USE_MIX = True
USE_DEPT_TE = False          # C13: OOF churn rate of the favourite department: screen -0.00003, off
_ART = {}


def _art_maps(articles):
    if "ids" not in _ART:
        a = articles.sort_values("article_id")
        _ART["ids"] = a.article_id.values.astype(np.int64)
        for col in ("department_no", "product_group_name", "index_group_no", "product_code"):
            _ART[col] = a[col].astype("category").cat.codes.values.astype(np.int32)
        _ART["n_prod"] = int(_ART["product_code"].max()) + 1
    return _ART


def mix(tx, t, ids, articles):
    A = _art_maps(articles)
    w = tx.between(max(0, t - 365), t)
    ai = np.searchsorted(A["ids"], w.art).astype(np.int32)
    dy = w.day.astype(np.int32)
    na = len(A["ids"])
    # assortment-level stats on all rows: article reference price = max price in the year before t, and the
    # department trend = items in the last 28 days vs the 84 days before (per 28 days)
    ref = np.zeros(na, np.float32)
    np.maximum.at(ref, ai, w.price)
    dept_all = A["department_no"][ai]
    nd = int(A["department_no"].max()) + 1
    last28 = np.bincount(dept_all[dy >= t - 28], minlength=nd).astype(np.float64)
    prev = np.bincount(dept_all[(dy < t - 28) & (dy >= t - 112)], minlength=nd).astype(np.float64) / 3
    trend = (last28 + 10) / (prev + 10)
    del dept_all
    # customer-level stats only on the rows of ids; customers are indexed by position in ids
    n = int(max(ids.max(), w.cid.max())) + 1
    pos = np.full(n, -1, np.int64)
    pos[ids] = np.arange(len(ids))
    p = pos[w.cid]
    keep = p >= 0
    p, ai, dy = p[keep], ai[keep], dy[keep]
    price, ch = w.price[keep], w.ch[keep]
    m = len(ids)
    rel = price / np.maximum(ref[ai], 1e-6)
    disc = (rel < 0.9).astype(np.float64)
    r180 = dy >= t - 180
    items180 = np.bincount(p[r180], minlength=m).astype(np.float64)
    out = {
        "disc_share_180": np.bincount(p[r180], weights=disc[r180], minlength=m) / np.maximum(items180, 1),
        "price_rel_180": np.bincount(p[r180], weights=rel[r180].astype(np.float64), minlength=m)
        / np.maximum(items180, 1),
    }
    on = (ch == 2).astype(np.float64)
    r90 = dy >= t - 90
    p90 = r180 & ~r90
    i90 = np.bincount(p[r90], minlength=m).astype(np.float64)
    ip90 = np.bincount(p[p90], minlength=m).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        s90 = np.where(i90 > 0, np.bincount(p[r90], weights=on[r90], minlength=m) / i90, np.nan)
        sp90 = np.where(ip90 > 0, np.bincount(p[p90], weights=on[p90], minlength=m) / ip90, np.nan)
    out["online_share_90"] = s90
    out["online_shift"] = s90 - sp90
    # category breadth over the year (dense bincounts for the small hierarchies)
    for col, key in (("product_group_name", "n_pgroups"), ("index_group_no", "n_igroups")):
        nc = int(A[col].max()) + 1
        out[key] = (np.bincount(p * nc + A[col][ai], minlength=m * nc).reshape(m, nc) > 0).sum(1)
    dept = A["department_no"][ai]
    k, c = np.unique(p * 4096 + dept, return_counts=True)
    kc, kdp = k // 4096, k % 4096
    out["n_depts"] = np.bincount(kc, minlength=m)
    # the customer's favourite department (most items in the year) and the item-weighted mean trend of their mix
    o = np.lexsort((-c, kc))
    firstpos = np.r_[0, np.nonzero(np.diff(kc[o]))[0] + 1]
    fav = np.full(m, -1, np.int64)
    fav[kc[o][firstpos]] = kdp[o][firstpos]
    tot = np.bincount(kc, weights=c, minlength=m)
    favshare = np.zeros(m)
    favshare[kc[o][firstpos]] = c[o][firstpos] / tot[kc[o][firstpos]]
    out["fav_dept_trend"] = np.where(fav >= 0, trend[np.maximum(fav, 0)], np.nan)
    out["fav_dept_share"] = favshare
    out["mix_trend"] = np.bincount(kc, weights=c * trend[kdp], minlength=m) / np.maximum(tot, 1)
    out["fav_dept_code"] = np.where(fav >= 0, fav, np.nan)
    seq = []
    if USE_SEQ:                                       # C16: the last basket (all items bought on the last day)
        lastd = np.full(m, -1, np.int32)
        np.maximum.at(lastd, p, dy)
        lb = dy == lastd[p]
        nb = np.bincount(p[lb], minlength=m).astype(np.float64)
        db = np.bincount(p[lb], weights=disc[lb], minlength=m)
        sb = np.bincount(p[lb], weights=price[lb].astype(np.float64), minlength=m)
        ndays = np.bincount(np.unique(p * 512 + (t - dy)) // 512, minlength=m).astype(np.float64)
        iy = np.bincount(p, minlength=m).astype(np.float64)
        sy = np.bincount(p, weights=price.astype(np.float64), minlength=m)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["last_all_disc"] = np.where(nb > 0, (db == nb).astype(np.float64), np.nan)
            out["last_disc_share"] = np.where(nb > 0, db / nb, np.nan)
            out["last_items_rel"] = np.where(nb > 0, nb / (iy / ndays), np.nan)
            out["last_spend_rel"] = np.where(nb > 0, sb / (sy / ndays), np.nan)
            out["last_online"] = np.where(nb > 0, np.bincount(p[lb], weights=on[lb], minlength=m) / nb, np.nan)
        seq = ["last_all_disc", "last_disc_share", "last_items_rel", "last_spend_rel", "last_online"]
    order = ["disc_share_180", "price_rel_180", "online_share_90", "online_shift", "n_depts", "n_pgroups",
             "n_igroups", "fav_dept_trend", "fav_dept_share", "mix_trend"] + (["fav_dept_code"] if USE_DEPT_TE else []) + seq
    X = np.column_stack([np.asarray(out[k], np.float64).astype(np.float32) for k in order])
    return order, X

# ---------------------------------------------------------------------------------------------------------------
# C5: customer attributes. Note: customers.parquet is a snapshot from the end of the data (Sep 2020), so the status
# fields may postdate T. LEFT CLUB has only 467 customers, so the leak is bounded.

USE_ATTR = "all"              # "none", "age", "all"
_CUST = {}


def attrs(customers, ids):
    if "age" not in _CUST:
        n = int(customers.cid.max()) + 1
        for col in ("age", "FN", "Active"):
            a = np.full(n, np.nan, np.float32)
            a[customers.cid.values] = customers[col].values
            _CUST[col] = a
        for col in ("club_member_status", "fashion_news_frequency"):
            a = np.full(n, -1, np.float32)
            a[customers.cid.values] = customers[col].cat.codes.values
            _CUST[col] = a
    cols = ["age"] if USE_ATTR == "age" else ["age", "FN", "Active", "club_member_status", "fashion_news_frequency"]
    return cols, np.column_stack([_CUST[c][ids] for c in cols])


# ---------------------------------------------------------------------------------------------------------------
# C6: survival framing. Discrete-time hazard over the 8 weeks after the cutoff: one row per customer-week at risk,
# label = first purchase in that week. P(churn) = prod_k (1 - h_k). Also gives the time to next purchase.

HAZARD = False               # C6 full 0.823925 (+0.0004 over C5, below the bar): off
HAZ_PER_CUTOFF = 75_000
WEEKS = 8


def first_week(tx, t, ids):
    """Week index (0..7) of the first purchase in [t, t+56), or WEEKS if none. Needs t + 56 <= T."""
    w = tx.between(t, t + 7 * WEEKS)
    n = int(max(ids.max(), w.cid.max())) + 1
    first = np.full(n, 10_000, np.int32)
    np.minimum.at(first, w.cid, w.day.astype(np.int32))
    f = first[ids]
    return np.where(f < 10_000, (f - t) // 7, WEEKS).astype(np.int32)


def expand(X, fw):
    """Customer-week rows: weeks 0..min(fw, 7); label 1 in the week of the first purchase."""
    k = np.minimum(fw, WEEKS - 1) + 1
    rows = np.repeat(np.arange(len(fw)), k)
    wk = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
    lab = (wk == fw[rows]).astype(np.int8)
    return np.hstack([X[rows], wk[:, None].astype(np.float32)]), lab


# C41: an MLP on the same features as a blend partner for the trees (logit blend with weight MLP_W; 0 = off).
# Inputs: per column, NaN -> training median plus a missing flag, clip to the training 1st-99th percentile,
# signed log for heavy tails, standardise. 2 hidden layers (256, 128), dropout 0.1, Adam, 4 epochs, batch 2048.
MLP_W = 0.0                  # C41 w 0.25: screen +0.0006; full first 4 windows +0.0002 +0.0005 -0.0004 -0.0003: off
MLP_EPOCHS = 4


def _mlp_prep(X, stats=None):
    X = X.astype(np.float32, copy=True)
    if stats is None:
        nanc = np.isnan(X).any(0)
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isfinite(med), med, 0).astype(np.float32)
        lo, hi = np.nanpercentile(X, [1, 99], axis=0)
        lo, hi = np.nan_to_num(lo).astype(np.float32), np.nan_to_num(hi).astype(np.float32)
        stats = {"nanc": nanc, "med": med, "lo": lo, "hi": hi}
    miss = np.isnan(X[:, stats["nanc"]]).astype(np.float32)
    X = np.where(np.isnan(X), stats["med"], X)
    np.clip(X, stats["lo"], stats["hi"], out=X)
    X = np.sign(X) * np.log1p(np.abs(X))
    if "mu" not in stats:
        stats["mu"], stats["sd"] = X.mean(0), X.std(0) + 1e-6
    X = (X - stats["mu"]) / stats["sd"]
    return np.hstack([X, miss]).astype(np.float32), stats


def mlp_fit(X, y, seed, threads):
    """A numpy MLP (torch and LightGBM load two OpenMP runtimes, which hangs on macOS)."""
    rng = np.random.default_rng(seed + 77)
    A, st = _mlp_prep(X)
    d = A.shape[1]
    sizes = [d, 256, 128, 1]
    P = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        P += [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32), np.zeros(b, np.float32)]
    M = [np.zeros_like(p) for p in P]
    V = [np.zeros_like(p) for p in P]
    yt = y.astype(np.float32)
    lr, b1, b2, eps, step, keep = 1e-3, 0.9, 0.999, 1e-8, 0, 0.9
    for _ in range(MLP_EPOCHS):
        perm = rng.permutation(len(yt))
        for i in range(0, len(yt), 2048):
            idx = perm[i:i + 2048]
            x, t_ = A[idx], yt[idx]
            z1 = x @ P[0] + P[1]
            m1 = (rng.random(z1.shape) < keep).astype(np.float32) / keep
            h1 = np.maximum(z1, 0) * m1
            z2 = h1 @ P[2] + P[3]
            m2 = (rng.random(z2.shape) < keep).astype(np.float32) / keep
            h2 = np.maximum(z2, 0) * m2
            z3 = (h2 @ P[4] + P[5]).ravel()
            g3 = ((1 / (1 + np.exp(-z3)) - t_) / len(idx))[:, None].astype(np.float32)
            g_h2 = (g3 @ P[4].T) * m2 * (z2 > 0)
            g_h1 = (g_h2 @ P[2].T) * m1 * (z1 > 0)
            G = [x.T @ g_h1, g_h1.sum(0), h1.T @ g_h2, g_h2.sum(0), h2.T @ g3, g3.sum(0)]
            step += 1
            for j in range(6):
                M[j] = b1 * M[j] + (1 - b1) * G[j]
                V[j] = b2 * V[j] + (1 - b2) * G[j] ** 2
                P[j] -= lr * (M[j] / (1 - b1 ** step)) / (np.sqrt(V[j] / (1 - b2 ** step)) + eps)
    return P, st


def mlp_predict(model, Xt):
    P, st = model
    B, _ = _mlp_prep(Xt, st)
    out = []
    for i in range(0, len(B), 65536):
        h = np.maximum(B[i:i + 65536] @ P[0] + P[1], 0)
        h = np.maximum(h @ P[2] + P[3], 0)
        out.append(1 / (1 + np.exp(-(h @ P[4] + P[5]).ravel())))
    return np.concatenate(out).astype(np.float64)


def _stack_inputs(*ps):
    return np.column_stack([np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))) for p in ps])


def hazard_predict(model, Xt):
    s = np.zeros(len(Xt))
    surv_week = []
    for k in range(WEEKS):
        h = model.predict(np.hstack([Xt, np.full((len(Xt), 1), k, np.float32)]))
        s += np.log1p(-np.clip(h, 0, 1 - 1e-9))
        surv_week.append(np.exp(s))
    return np.exp(s), np.column_stack(surv_week)

P_MODE = "blend"             # "clf", "hazard", "blend"
BLEND_W = 0.5                # weight of the classifier in the blend
# C17: stacking. Base models GBDT, discrete-time hazard and BG/NBD; a logistic meta-learner on their logits, fitted
# out of time: the base models are refitted on the older training cutoffs and predict the most recent one (whose
# labels they never saw), the meta-learner is fitted there, then applied to the base models trained on all cutoffs.
STACK = False                # C17 full 0.826958 (+0.0003, 2 windows lost, below the bar): off
DUMP_TAG = "exp"             # experiments dump as "exp"; the merged config's dumps are "best"
# C12: classifier capacity (C1-C11: lr 0.05, 400 rounds, 63 leaves)
CLF_PARAMS = {"boosting": "dart", "drop_rate": 0.1, "skip_drop": 0.5, "learning_rate": 0.1}
                             # C32 + feature_fraction 0.6: screen 0.821151 (-0.0002 vs C29 screen 0.821374)
                             # C39 min_data_in_leaf 500: screen +0.0006, full first 4 windows -0.00002: off
MONO = {}                    # C33 monotone recency/BG/F180/n_days: screen 0.821414 (+0.00004): off
REG_PARAMS = {}              # C42 DART value model: screen vsp +0.0019 (AP same), +~80 s per full window: off
                             # C26a drop_rate 0.2: screen 0.821271 (-0.0003 vs 0.821532)
N_BAG = 1                    # C27 2 bagged DART classifiers: screen 0.821851 (+0.0003, 2x classifier time): off
                             # C25 DART (above); C12a lr .03/800/127 leaves: screen -0.0025; C12b lr .03/700/ff .6: +0.0001
CLF_ROUNDS = 400             # predictions per window into .cache/dumps for offline analysis ("" = off)

# C7: value-aware. VALUE_MODE "log" = L2 on log1p(spend) (C1-C6), "tweedie" = E[spend] directly, "hurdle" =
# (1 - p_churn) x E[spend | buys] (gamma GBDT on buyers). TARGET_MODE: who to contact; "p" = P(churn),
# "p_trail" = P(churn) x trailing 180-day spend, "p_cond" = P(churn) x E[spend | buys] = expected lost value.
VALUE_MODE = "log"           # C7a/b: Tweedie and hurdle lose value Spearman (0.456, 0.449 vs 0.485 screen)
TWEEDIE_P = 1.5
MONEY = True                 # with "log": also fit a Tweedie E[spend] (dumped as value_raw; right money level)
TARGET_MODE = "p_trail"      # C7a: worth_saving 0.195 -> 0.256 screen


# C8: segment-specific models. "tenure": new (< 180 days since first purchase) vs established;
# "freq": 1 / 2-4 / 5-11 / 12+ purchase days in the year. SEG_W = weight of the segment model vs the global one.
SEGMENT = ""                 # C8a "tenure": screen 0.812976 (-0.0034); any blend with the global model is worse
SEG_W = 1.0

# C9: seasonality. What the customer did in the same 56-day window one year earlier ([t-365, t-309)) and the
# 56 days before it; NaN when t - 365 is before the data starts.
USE_SEASON = True


def season(tx, t, ids):
    n = int(ids.max()) + 1
    lo = t - 365
    cols = {}
    for name, a, b in (("ly_out", lo, lo + 56), ("ly_pre", lo - 56, lo)):
        if a < 0:
            cols[name + "_days"] = np.full(len(ids), np.nan)
            cols[name + "_spend"] = np.full(len(ids), np.nan)
            continue
        w = tx.between(a, b)
        m = w.cid < n
        kc, _ = purchase_days(Tx_sub(w, m)) if m.sum() else (np.zeros(0, np.int64), None)
        cols[name + "_days"] = np.bincount(kc, minlength=n)[ids].astype(np.float64)
        cols[name + "_spend"] = np.bincount(w.cid[m], weights=w.price[m].astype(np.float64) * 100, minlength=n)[ids]
    with np.errstate(divide="ignore", invalid="ignore"):
        cols["ly_ratio"] = (cols["ly_out_days"] + 0.5) / (cols["ly_pre_days"] + 0.5)
    names = list(cols)
    return names, np.column_stack([np.asarray(cols[k], np.float64).astype(np.float32) for k in names])


# C10: postal code. Smoothed churn rate of the customer's postal code on the training cutoffs (out-of-fold for
# training rows, 5 folds by cid), and the postal code's size. A local proxy for store closures and region.
USE_POSTAL = True
PC_PRIOR_M = 50.0
PC_EXCL_SELF = True          # C10b: test rows exclude their own past rows too (pure neighbour signal)
PC_HIDE_PLACEHOLDER = True   # C10c: hide the placeholder code (3% of customers, churn 0.81; possibly wiped data)


PC_MODE = "time"             # "oof" (C10c: OOF by cid over the sampled training rows) or "time" (C20: as C19, the
                             # excess churn of the whole population at the cutoffs whose outcome ended before the
                             # row's cutoff, the customer's own past outcomes included)
PC_SPLIT = False             # C21: neighbours-only rate + the customer's own past excess churn and count, apart
                             # (screen 0.817585; C21b without the count 0.817826; C19b screen 0.818517, C20 0.820063)
PC_OWN_FEATS = False         # C21c: neighbours-only rate, no own features: full 0.827801 (C20 0.827984): off
OWN_M = 1.0


def postal_stats(ctx):
    postal(ctx.customers, ctx.test_ids[:1])
    pcmap = _CUST["pc"]
    npc = int(pcmap.max()) + 2
    out = []
    for t in stat_cutoffs(ctx):
        ids = ctx.population(t)
        y, _ = ctx.labels(t, ids)
        pc = pcmap[np.minimum(ids, len(pcmap) - 1)]
        k = np.where((pc >= 0) & (ids < len(pcmap)), pc, npc - 1)
        yr = (y - y.mean()).astype(np.float32)
        out.append((t, np.bincount(k, weights=yr, minlength=npc), np.bincount(k, minlength=npc).astype(np.float64),
                    ids.astype(np.int32), yr))
    return out


def postal_time_te(stats, t, ids):
    """(te with own past outcomes [C20], te of the neighbours only, own past excess churn, own past count)."""
    pcmap = _CUST["pc"]
    npc = int(pcmap.max()) + 2
    S, C = np.zeros(npc), np.zeros(npc)
    own_s, own_c = np.zeros(len(ids)), np.zeros(len(ids))
    for tj, s, c, idj, yj in stats:
        if tj + PROD_H <= t:
            S += s
            C += c
            if PC_SPLIT:
                j = np.minimum(np.searchsorted(idj, ids), len(idj) - 1)
                hit = idj[j] == ids
                own_s += np.where(hit, yj[j], 0.0)
                own_c += hit
    pc = pcmap[np.minimum(ids, len(pcmap) - 1)]
    k = np.where((pc >= 0) & (ids < len(pcmap)), pc, npc - 1)
    te = S[k] / (C[k] + PC_PRIOR_M)
    te_nb = (S[k] - own_s) / (C[k] - own_c + PC_PRIOR_M)
    te_own = np.where(own_c > 0, own_s / (own_c + OWN_M), np.nan)
    if C.sum() == 0:
        te[:] = np.nan
        te_nb[:] = np.nan
    return te, te_nb, te_own, own_c


def postal(customers, ids):
    if "pc" not in _CUST:
        n = int(customers.cid.max()) + 1
        a = np.full(n, -1, np.int64)
        a[customers.cid.values] = customers.postal_code.cat.codes.values
        _CUST["pc"] = a
        _CUST["pc_size"] = np.bincount(a[a >= 0]).astype(np.float32)
    return _CUST["pc"][ids]


def postal_te(pc_tr, y_tr, fold_tr, pc_te, cid_tr, cid_te):
    npc = int(max(pc_tr.max(), pc_te.max())) + 2
    prior = y_tr.mean()
    k = np.where(pc_tr >= 0, pc_tr, npc - 1)
    s_all = np.bincount(k, weights=y_tr, minlength=npc)
    c_all = np.bincount(k, minlength=npc).astype(np.float64)
    te_tr = np.empty(len(pc_tr))
    for f in range(5):
        m = fold_tr == f
        s = s_all - np.bincount(k[m], weights=y_tr[m], minlength=npc)
        c = c_all - np.bincount(k[m], minlength=npc)
        te_tr[m] = ((s + PC_PRIOR_M * prior) / (c + PC_PRIOR_M))[k[m]]
    kt = np.where(pc_te >= 0, pc_te, npc - 1)
    s_t, c_t = s_all[kt], c_all[kt]
    if PC_EXCL_SELF:                       # neighbours only: drop the test customer's own past training rows
        u, inv = np.unique(cid_tr, return_inverse=True)
        s_own_u = np.bincount(inv, weights=y_tr, minlength=len(u))
        c_own_u = np.bincount(inv, minlength=len(u)).astype(np.float64)
        j = np.searchsorted(u, cid_te)
        hit = (j < len(u)) & (u[np.minimum(j, len(u) - 1)] == cid_te)
        jj = np.minimum(j, len(u) - 1)
        s_t = s_t - np.where(hit, s_own_u[jj], 0.0)
        c_t = c_t - np.where(hit, c_own_u[jj], 0.0)
    te_te = (s_t + PC_PRIOR_M * prior) / (c_t + PC_PRIOR_M)
    return te_tr, te_te


# C11: local activity now. Among the other customers of the same postal code: active buyers in the last 28 days vs
# the 84 before (per 28 days), and their online share in the last 28 days vs before. A real-time proxy for the
# local store being open (lockdowns) and for the neighbourhood drifting away.
USE_LOCAL = False            # C11 full 0.827791 (+0.0003, below the bar): off


def local_activity(tx, t, ids, customers):
    postal(customers, ids[:1])
    pcmap = _CUST["pc"]
    npc = int(pcmap.max()) + 2
    w = tx.between(t - 112, t)
    cid = w.cid
    ok = cid < len(pcmap)
    cid, dy, ch = cid[ok], w.day[ok].astype(np.int32), w.ch[ok]
    recent = dy >= t - 28
    out = {}
    pc_ids = pcmap[np.minimum(ids, len(pcmap) - 1)]
    k_ids = np.where(pc_ids >= 0, pc_ids, npc - 1)
    for name, m in (("now", recent), ("before", ~recent)):
        u = np.unique(cid[m])                                       # active customers in the period
        pcu = pcmap[u]
        cnt = np.bincount(np.where(pcu >= 0, pcu, npc - 1), minlength=npc).astype(np.float64)
        self_on = np.isin(ids, u).astype(np.float64)
        out[name] = cnt[k_ids] - self_on                            # other active neighbours
        pc_rows = pcmap[cid[m]]
        kr = np.where(pc_rows >= 0, pc_rows, npc - 1)
        on = np.bincount(kr, weights=(ch[m] == 2).astype(np.float64), minlength=npc)
        tot = np.bincount(kr, minlength=npc).astype(np.float64)
        out[name + "_on"] = (on[k_ids] + 1) / (tot[k_ids] + 2)
    size = _CUST["pc_size"]
    sz = np.where(pc_ids >= 0, size[np.maximum(pc_ids, 0)], np.nan) - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        cols = {"loc_active_now": out["now"] / np.maximum(sz, 1),
                "loc_trend": (out["now"] + 0.5) / (out["before"] / 3 + 0.5),
                "loc_online_now": out["now_on"],
                "loc_online_shift": out["now_on"] - out["before_on"]}
    names = list(cols)
    return names, np.column_stack([np.asarray(cols[k], np.float64).astype(np.float32) for k in names])


class Tx_sub:
    def __init__(self, w, m):
        self.day, self.cid = w.day[m], w.cid[m]


# C15: taste. CLIP ViT-B/32 image embeddings of the articles (~/.cache/hm/clip_vitb32.parquet, L2-normalised),
# reduced by a PCA fitted on the articles sold in the year before T (unsupervised, known at T). Per customer over the
# year before t: the mean taste vector (first TASTE_K components), its distance from the average taste, the spread
# of their purchases around it, the drift of the last 90 days from the 275 days before (1 - cosine), and how close
# their taste is to what sells now (cosine with the last 28 days' sales) and to where sales are moving (projection on
# the sales mean of the last 28 days minus the 84 before).
USE_TASTE = False            # C15a full 0.826819 (+0.0002, 5/6 windows up, below the bar): off
TASTE_K = 8
TASTE_DIM = 16
TASTE_SUP = False            # C15b: OOF ridge from the 64-dim mean taste to churn: screen 0.817955 (-0.0001), off
TASTE_ALPHA = 10.0
TASTE_NEW = False            # C15c: new-arrival fit (max / top-10 cosine): screen 0.817624 (-0.0004), off
TASTE_FILE = os.path.expanduser("~/.cache/hm/clip_vitb32.parquet")
_EMB = {}


def taste_basis(tx, T, articles):
    A = _art_maps(articles)
    na = len(A["ids"])
    if "raw" not in _EMB:
        import pyarrow.parquet as pq
        t = pq.read_table(TASTE_FILE)
        aid = t.column("article_id").to_numpy().astype(np.int64)
        raw = np.zeros((na, 512), np.float32)
        idx = np.searchsorted(A["ids"], aid)
        ok = (idx < na) & (A["ids"][np.minimum(idx, na - 1)] == aid)
        for j in range(512):
            raw[idx[ok], j] = t.column(f"e{j}").to_numpy()[ok]
        del t
        has = np.zeros(na, bool)
        has[idx[ok]] = True
        _EMB["raw"], _EMB["has"] = raw, has
    if _EMB.get("T") == T:
        return
    raw, has = _EMB["raw"], _EMB["has"]
    w = tx.between(max(0, T - 365), T)
    sold = np.zeros(na, bool)
    sold[np.searchsorted(A["ids"], np.unique(w.art))] = True
    m = sold & has
    mu = raw[m].mean(0)
    Xc = raw[m] - mu
    _, V = np.linalg.eigh(Xc.T @ Xc / len(Xc))
    del Xc
    V = V[:, ::-1][:, :TASTE_DIM]
    P = np.zeros((na, TASTE_DIM), np.float32)
    P[has] = (raw[has] - mu) @ V
    first = np.full(na, 1 << 30, np.int64)
    if TASTE_NEW:                                    # first sale day of each article, from data before T
        u, i0 = np.unique(tx.art, return_index=True)
        first[np.searchsorted(A["ids"], u)] = tx.day[i0]
    _EMB.update(P=P, sq=(P.astype(np.float64) ** 2).sum(1), T=T, first=first)


def taste(tx, t, ids, articles):
    A = _art_maps(articles)
    P, has, sq = _EMB["P"], _EMB["has"], _EMB["sq"]
    w = tx.between(max(0, t - 365), t)
    ai = np.searchsorted(A["ids"], w.art)
    dy = w.day.astype(np.int32)
    ok = has[ai]
    # what sells: the sales-weighted mean taste of the last 28 days and of the 84 days before
    r28 = ok & (dy >= t - 28)
    p84 = ok & (dy < t - 28) & (dy >= t - 112)
    now = P[ai[r28]].mean(0).astype(np.float64)
    trend = now - P[ai[p84]].mean(0).astype(np.float64)
    n = int(max(ids.max(), w.cid.max())) + 1
    pos = np.full(n, -1, np.int64)
    pos[ids] = np.arange(len(ids))
    p = pos[w.cid]
    keep = (p >= 0) & ok
    p, ai, dy = p[keep], ai[keep], dy[keep]
    m = len(ids)
    rec = dy >= t - 90
    c_all = np.bincount(p, minlength=m).astype(np.float64)
    c_rec = np.bincount(p[rec], minlength=m).astype(np.float64)
    S_all = np.empty((m, TASTE_DIM))
    S_rec = np.empty((m, TASTE_DIM))
    for j in range(TASTE_DIM):
        v = P[ai, j].astype(np.float64)
        S_all[:, j] = np.bincount(p, weights=v, minlength=m)
        S_rec[:, j] = np.bincount(p[rec], weights=v[rec], minlength=m)
    sq_all = np.bincount(p, weights=sq[ai], minlength=m)
    c_old = c_all - c_rec
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = S_all / c_all[:, None]
        mrec = S_rec / c_rec[:, None]
        mold = (S_all - S_rec) / c_old[:, None]
        nm = np.sqrt((mean ** 2).sum(1))

        def cos(a, b):
            return (a * b).sum(1) / (np.sqrt((a ** 2).sum(1)) * np.sqrt((b ** 2).sum(1)))
        cols = {f"taste_pc{j}": mean[:, j] for j in range(TASTE_K)}
        cols["taste_dist"] = nm
        cols["taste_spread"] = np.sqrt(np.maximum(sq_all / c_all - nm ** 2, 0))
        cols["taste_drift"] = np.where((c_rec > 0) & (c_old > 0), 1 - cos(mrec, mold), np.nan)
        cols["taste_fit_now"] = cos(mean, now[None, :])
        cols["taste_trend"] = (mean @ trend) / np.sqrt((trend ** 2).sum())
        if TASTE_SUP:
            for j in range(TASTE_DIM):
                cols[f"taste_hd{j}"] = mean[:, j]
        if TASTE_NEW:
            first = _EMB["first"]
            new = np.nonzero(has & (first >= t - 28) & (first < t))[0]
            Pn = P[new].astype(np.float32)
            Pn /= np.maximum(np.linalg.norm(Pn, axis=1, keepdims=True), 1e-6)
            mn = (mean / np.maximum(nm, 1e-9)[:, None]).astype(np.float32)
            nmax = np.full(m, np.nan)
            ntop = np.full(m, np.nan)
            okc = np.nonzero(c_all > 0)[0] if len(new) else np.zeros(0, np.int64)
            for a in range(0, len(okc), 5_000):
                ch = okc[a:a + 5_000]
                s = mn[ch] @ Pn.T
                k = min(10, s.shape[1])
                part = -np.partition(-s, k - 1, axis=1)[:, :k]
                nmax[ch] = part.max(1)
                ntop[ch] = part.mean(1)
            cols["taste_new_max"] = nmax
            cols["taste_new_top10"] = ntop
    names = list(cols)
    X = np.column_stack([np.asarray(cols[k], np.float64).astype(np.float32) for k in names])
    X[~np.isfinite(X)] = np.nan
    return names, X


# C19: product churn propensity. For each product_code, the excess churn (label minus the cutoff's mean) of the
# customers who bought it in the 180 days before a training cutoff, summed over the cutoffs whose outcome ended
# before the row's own cutoff (so training rows see what test rows see), smoothed towards 0 with PROD_M. Per
# customer: item mean over the 180 days, the last basket's mean, and the max.
USE_PROD_TE = True           # C19 full 0.827104 (+0.00047, 5/6 windows up: just under the bar)
PROD_M = 30.0
PROD_H = 56                  # the label horizon (horizon6m.py sets 182)
ART_TE = True                # C19b: article-level excess churn, shrunk towards its product's (M = PROD_M)
PROD_SPEND = False           # C34 product excess log spend: screen 0.821035 (-0.0003), vsp -0.0005: off


def prod_stats(ctx):
    """Per training cutoff: (t, sum of excess churn per article, item count per article[, excess log spend])."""
    A = _art_maps(ctx.articles)
    na = len(A["ids"])
    out = []
    for t in stat_cutoffs(ctx):
        ids = ctx.population(t)
        y, sp = ctx.labels(t, ids)
        w = ctx.tx.between(t - LOOKBACK, t)
        yr = y.astype(np.float32) - np.float32(y.mean())
        ai = np.searchsorted(A["ids"], w.art).astype(np.int32)
        row = np.searchsorted(ids, w.cid)
        s = np.bincount(ai, weights=yr[row], minlength=na).astype(np.float32)
        rec = (t, s, np.bincount(ai, minlength=na).astype(np.float32))
        if PROD_SPEND:
            ls = np.log1p(sp.astype(np.float32) * 100)
            rec = rec + (np.bincount(ai, weights=(ls - ls.mean())[row], minlength=na).astype(np.float32),)
        out.append(rec)
        del ai, row
    return out


def prod_feats(tx, t, ids, stats, articles):
    A = _art_maps(articles)
    na = len(A["ids"])
    Sa = np.zeros(na)
    Ca = np.zeros(na)
    Va = np.zeros(na)
    for st in stats:
        tj, s, c = st[:3]
        if tj + PROD_H <= t:
            Sa += s
            Ca += c
            if PROD_SPEND:
                Va += st[3]
    names = (["prod_te_mean", "prod_te_last", "prod_te_max"] + (["art_te_mean", "art_te_last"] if ART_TE else [])
             + (["prod_spend_te", "prod_spend_te_last"] if PROD_SPEND else []))
    if Ca.sum() == 0:
        return names, np.full((len(ids), len(names)), np.nan, np.float32)
    pc = A["product_code"]
    Sp = np.bincount(pc, weights=Sa, minlength=A["n_prod"])
    Cp = np.bincount(pc, weights=Ca, minlength=A["n_prod"])
    te_p = (Sp / (Cp + PROD_M))[pc]                                  # per article: its product's excess churn
    te_a = (Sa + PROD_M * te_p) / (Ca + PROD_M)
    w = tx.between(t - LOOKBACK, t)
    n = int(max(ids.max(), w.cid.max())) + 1
    pos = np.full(n, -1, np.int32)
    pos[ids] = np.arange(len(ids), dtype=np.int32)
    p = pos[w.cid]
    k = p >= 0
    p, dy = p[k], w.day[k]
    ai = np.searchsorted(A["ids"], w.art[k]).astype(np.int32)
    m = len(ids)
    cnt = np.bincount(p, minlength=m).astype(np.float64)
    lastd = np.full(m, -1, np.int16)
    np.maximum.at(lastd, p, dy)
    lb = dy == lastd[p]
    nlb = np.maximum(np.bincount(p[lb], minlength=m), 1)
    cols = []
    tv = None
    if PROD_SPEND:                                                   # product-level excess log spend
        Vp = np.bincount(pc, weights=Va, minlength=A["n_prod"])
        tv = (Vp / (Cp + PROD_M))[pc]
    for te, full in ((te_p, True), (te_a, ART_TE), (tv, PROD_SPEND)):
        if not full:
            continue
        if te is tv:
            v = te[ai]
            cols.append(np.bincount(p, weights=v, minlength=m) / np.maximum(cnt, 1))
            cols.append(np.bincount(p[lb], weights=v[lb], minlength=m) / nlb)
            continue
        v = te[ai]
        cols.append(np.bincount(p, weights=v, minlength=m) / np.maximum(cnt, 1))
        cols.append(np.bincount(p[lb], weights=v[lb], minlength=m) / nlb)
        if te is te_p:
            mx = np.full(m, -np.inf)
            np.maximum.at(mx, p, v)
            cols.append(mx)
        del v
    X = np.column_stack(cols).astype(np.float32)
    X[cnt == 0] = np.nan
    return names, X


# C22: promotion and newness. Units sold on the customer's last and first purchase days relative to the median day
# of the year before t (peak days = promotions: Black Friday, sale starts), and the share of their items in the
# 180 days bought within 14 days of the article's first sale (fashion-forward vs late buyers).
USE_PROMO = False            # C22 screen 0.819805 (-0.0003 vs C20 screen 0.820063): off
_PRE = {}
# C23: recency weighting of the training cutoffs: row weight 0.5 ** ((latest cutoff - t) / CUT_HL) (0 = off)
CUT_HL = 0                   # C23 half-life 112 days: screen 0.818542 (-0.0015): off
# C24: the C19 / C20 statistics also from the cutoffs halfway between the training cutoffs (t - 28)
STATS_DENSE = False          # C24 full 0.828052 (+0.00007 over C20): off


def stat_cutoffs(ctx):
    cuts = set(ctx.train_cutoffs)
    if STATS_DENSE:
        cuts |= {t - 28 for t in ctx.train_cutoffs if t - 28 - LOOKBACK >= 0}
    return sorted(cuts)


def promo_basis(tx, T, articles):
    if _PRE.get("T") == T:
        return
    A = _art_maps(articles)
    first_c = np.full(int(tx.cid.max()) + 1, 1 << 20, np.int32)
    first_a = np.full(len(A["ids"]), 1 << 20, np.int32)
    step = 4_000_000                                       # chunked: no 28M-row int64 temporaries
    for a in range(0, len(tx), step):
        d = tx.day[a:a + step].astype(np.int32)
        np.minimum.at(first_c, tx.cid[a:a + step], d)
        np.minimum.at(first_a, np.searchsorted(A["ids"], tx.art[a:a + step]), d)
    _PRE.update(T=T, first_c=first_c, first_a=first_a, vol=np.bincount(tx.day, minlength=T).astype(np.float64))


def promo(tx, t, ids, articles):
    A = _art_maps(articles)
    vol = _PRE["vol"][:t]
    med = max(float(np.median(vol[max(0, t - 365):t])), 1.0)
    w = tx.between(t - LOOKBACK, t)
    n = int(max(ids.max(), w.cid.max())) + 1
    pos = np.full(n, -1, np.int32)
    pos[ids] = np.arange(len(ids), dtype=np.int32)
    p = pos[w.cid]
    k = p >= 0
    p, dy = p[k], w.day[k]
    m = len(ids)
    lastd = np.full(m, -1, np.int16)
    np.maximum.at(lastd, p, dy)
    fc = _PRE["first_c"]
    first = fc[np.minimum(ids, len(fc) - 1)].astype(np.int64)
    ai = np.searchsorted(A["ids"], w.art[k])
    age = dy.astype(np.int32) - _PRE["first_a"][ai]
    new = (age <= 14).astype(np.float64)
    cnt = np.bincount(p, minlength=m).astype(np.float64)
    cols = {"last_day_vol": vol[np.clip(lastd, 0, t - 1)] / med,
            "first_day_vol": np.where(first < t, vol[np.clip(first, 0, t - 1)] / med, np.nan),
            "new_share_180": np.bincount(p, weights=new, minlength=m) / np.maximum(cnt, 1)}
    names = list(cols)
    return names, np.column_stack([np.asarray(cols[c], np.float64).astype(np.float32) for c in names])


def _segment(X, names):
    if SEGMENT == "tenure":
        return (X[:, names.index("tenure")] >= 180).astype(np.int8)
    nd = X[:, names.index("n_days_365")]
    return np.digitize(nd, [2, 5, 12]).astype(np.int8)


def build(tx, t, ids, rng, articles=None, customers=None, pstats=None):
    names, X = feats(tx, t, ids)
    if USE_BG:
        n2, X2 = bg_features(tx, t, ids, rng)
        names, X = names + n2, np.hstack([X, X2])
    if USE_RICH:
        n3, X3 = rich_rfm(tx, t, ids)
        names, X = names + n3, np.hstack([X, X3])
    if USE_MIX:
        n5, X5 = mix(tx, t, ids, articles)
        names, X = names + n5, np.hstack([X, X5])
    if USE_ATTR != "none":
        n6, X6 = attrs(customers, ids)
        names, X = names + n6, np.hstack([X, X6])
    if USE_SEASON:
        n7, X7 = season(tx, t, ids)
        names, X = names + n7, np.hstack([X, X7])
    if USE_LOCAL:
        n8, X8 = local_activity(tx, t, ids, customers)
        names, X = names + n8, np.hstack([X, X8])
    if USE_TASTE:
        n9, X9 = taste(tx, t, ids, articles)
        names, X = names + n9, np.hstack([X, X9])
    if pstats is not None:
        n10, X10 = prod_feats(tx, t, ids, pstats, articles)
        names, X = names + n10, np.hstack([X, X10])
    if USE_PROMO:
        n11, X11 = promo(tx, t, ids, articles)
        names, X = names + n11, np.hstack([X, X11])
    if USE_MARKET:
        n12, X12 = market(tx, t, ids)
        names, X = names + n12, np.hstack([X, X12])
        if MARKET_REL:                                               # C40: the customer relative to the market
            w = tx.between(t - 365, t)
            share56 = float((w.day >= t - 56).mean()) if len(w) else np.nan
            col = lambda k: X[:, names.index(k)].astype(np.float64)                # noqa: E731
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.column_stack([col("online_share_90") - col("mkt_online_28"),
                                       (col("days_8w") / np.maximum(col("n_days_365"), 1)) / share56])
            names, X = names + ["rel_online", "rel_activity"], np.hstack([X, rel.astype(np.float32)])
    if SEG_NOW:
        n13, X13 = seg_now(tx, t, ids)
        names, X = names + n13, np.hstack([X, X13])
    if USE_CHANNEL_REC:
        n14, X14 = channel_rec(tx, t, ids)
        names, X = names + n14, np.hstack([X, X14])
    return names, X


def fit_predict(ctx):
    rng = np.random.default_rng(ctx.seed)
    if BG_ONLY:
        names, X = bg_features(ctx.tx, ctx.T, ctx.test_ids, rng)
        return {"p_churn": X[:, names.index("bg_p_churn")], "value": X[:, names.index("bg_value")]}
    Xs, ys, vs, fws, idl = [], [], [], [], []
    if USE_TASTE:
        taste_basis(ctx.tx, ctx.T, ctx.articles)
    pstats = prod_stats(ctx) if USE_PROD_TE else None
    if USE_PROMO:
        promo_basis(ctx.tx, ctx.T, ctx.articles)
    per_cut = ROW_BUDGET // len(ctx.train_cutoffs[-N_TRAIN_CUTOFFS:]) if ROW_BUDGET else PER_CUTOFF
    for t in ctx.train_cutoffs[-N_TRAIN_CUTOFFS:]:
        ids = ctx.population(t)
        if len(ids) > per_cut:
            ids = np.sort(rng.choice(ids, per_cut, replace=False))
        names, X = build(ctx.tx, t, ids, rng, ctx.articles, ctx.customers, pstats)
        c, s = ctx.labels(t, ids)
        Xs.append(X); ys.append(c); vs.append(s); idl.append(ids)
        if HAZARD or STACK:
            fws.append(first_week(ctx.tx, t, ids))
    X = np.vstack(Xs); y = np.concatenate(ys); v = np.concatenate(vs)
    del Xs
    pc_extra = None
    if USE_POSTAL:
        ids_all = np.concatenate(idl).astype(np.int64)
        pc_tr, pc_te = postal(ctx.customers, ids_all), postal(ctx.customers, ctx.test_ids)
        own_tr = own_te = None
        if PC_MODE == "time":                                        # C20
            pst = postal_stats(ctx)
            cuts = ctx.train_cutoffs[-N_TRAIN_CUTOFFS:]
            r_tr = [postal_time_te(pst, t, a) for t, a in zip(cuts, idl)]
            r_te = postal_time_te(pst, ctx.T, ctx.test_ids)
            del pst
            j = 1 if PC_SPLIT else 0
            te_tr = np.concatenate([r[j] for r in r_tr])
            te_te = r_te[j]
            if PC_SPLIT:                                             # C21: own past outcomes as their own features
                own_tr = np.column_stack([np.concatenate([r[2] for r in r_tr]), np.concatenate([r[3] for r in r_tr])])
                own_te = np.column_stack([r_te[2], r_te[3]])
            del r_tr, r_te
            prior = 0.0                                              # excess churn: the prior is 0
        else:
            te_tr, te_te = postal_te(pc_tr, y.astype(np.float64), ids_all % 5, pc_te, ids_all,
                                     ctx.test_ids.astype(np.int64))
            prior = float(y.mean())
        size = _CUST["pc_size"]
        sz = lambda pc: np.where(pc >= 0, size[np.maximum(pc, 0)], np.nan)          # noqa: E731
        if PC_HIDE_PLACEHOLDER:            # the one 120k-customer code: prior rate and the median size
            ph = int(np.argmax(size))
            med = float(np.median(size[size > 0]))
            # where a row has no statistics at all (NaN), the placeholder stays NaN too: otherwise its "prior" value
            # marks it apart from everyone else in those rows (a placeholder flag; bug found in C14b, fixed in C29)
            te_tr = np.where((pc_tr == ph) & np.isfinite(te_tr), prior, te_tr)
            te_te = np.where((pc_te == ph) & np.isfinite(te_te), prior, te_te)
            sz0 = sz
            sz = lambda pc: np.where(pc == ph, med, sz0(pc))                       # noqa: E731
        X = np.hstack([X, np.column_stack([te_tr, sz(pc_tr)]).astype(np.float32)])
        pc_extra = np.column_stack([te_te, sz(pc_te)]).astype(np.float32)
        names = names + ["pc_churn_te", "pc_size"]
        if own_tr is not None and PC_OWN_FEATS:                      # C21b: without the count (train/test shift)
            X = np.hstack([X, own_tr[:, :1].astype(np.float32)])
            pc_extra = np.hstack([pc_extra, own_te[:, :1].astype(np.float32)])
            names = names + ["own_excess_churn"]
    taste_sup = None
    if USE_TASTE and TASTE_SUP:                                      # C15b: OOF ridge, then drop the raw dims
        from sklearn.linear_model import Ridge
        hd = [i for i, k in enumerate(names) if k.startswith("taste_hd")]
        keep_cols = [i for i in range(len(names)) if i not in set(hd)]
        H = np.nan_to_num(X[:, hd].astype(np.float64))
        ids_all = np.concatenate(idl).astype(np.int64)
        fold = ids_all % 5
        score = np.empty(len(y))
        for f in range(5):
            m = fold == f
            score[m] = Ridge(alpha=TASTE_ALPHA).fit(H[~m], y[~m]).predict(H[m])
        ridge_all = Ridge(alpha=TASTE_ALPHA).fit(H, y)
        X = np.hstack([X[:, keep_cols], score[:, None].astype(np.float32)])
        names = [names[i] for i in keep_cols] + ["taste_score"]
        taste_sup = (hd, keep_cols, ridge_all)
        del H
    dept_te = None
    if USE_DEPT_TE:
        j = names.index("fav_dept_code")
        ids_all = np.concatenate(idl).astype(np.int64)
        d_tr = np.nan_to_num(X[:, j], nan=-1).astype(np.int64)
        X[:, j] = postal_te(d_tr, y.astype(np.float64), ids_all % 5, d_tr[:1], ids_all, ids_all[:1])[0]
        dept_te = (j, d_tr, ids_all)
    base = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=ctx.num_threads,
                seed=ctx.seed, verbose=-1, deterministic=True, force_row_wise=True)
    wts = None
    if CUT_HL:                                                       # C23: newer cutoffs weigh more
        cuts = ctx.train_cutoffs[-N_TRAIN_CUTOFFS:]
        wts = np.concatenate([np.full(len(a), 0.5 ** ((cuts[-1] - t) / CUT_HL)) for t, a in zip(cuts, idl)])
    mono = {"monotone_constraints": [MONO.get(k, 0) for k in names]} if MONO else {}
    clf = lgb.train({**base, "objective": "binary", **CLF_PARAMS, **mono},
                    lgb.Dataset(X, y, weight=wts, feature_name=names), num_boost_round=CLF_ROUNDS)
    clf.free_dataset()                                               # the binned training copy (memory)
    mlp = mlp_fit(X, y, ctx.seed, ctx.num_threads) if MLP_W else None   # C41
    bag = []
    for b in range(1, N_BAG):                                        # C27
        m_b = lgb.train({**base, "objective": "binary", **CLF_PARAMS, "seed": ctx.seed + 1000 * b},
                        lgb.Dataset(X, y, weight=wts, feature_name=names), num_boost_round=CLF_ROUNDS)
        m_b.free_dataset()
        bag.append(m_b)
    seg_models = None
    if SEGMENT:                                                      # C8: one classifier per segment
        sg = _segment(X, names)
        seg_models = {k: lgb.train({**base, "objective": "binary"},
                                   lgb.Dataset(X[sg == k], y[sg == k], feature_name=names), num_boost_round=400)
                      for k in np.unique(sg)}
    if VALUE_MODE == "tweedie":
        reg = lgb.train({**base, "objective": "tweedie", "tweedie_variance_power": TWEEDIE_P},
                        lgb.Dataset(X, v * 100, feature_name=names), num_boost_round=300)
    else:
        reg = lgb.train({**base, "objective": "regression", **REG_PARAMS},
                        lgb.Dataset(X, np.log1p(v * 100), feature_name=names), num_boost_round=300)
    reg.free_dataset()
    money = None
    if MONEY and VALUE_MODE == "log":                                # E[spend] in money, for bidding
        money = lgb.train({**base, "objective": "tweedie", "tweedie_variance_power": TWEEDIE_P},
                          lgb.Dataset(X, v * 100, feature_name=names), num_boost_round=300)
        money.free_dataset()
    cond = None
    if VALUE_MODE == "hurdle" or TARGET_MODE == "p_cond":
        b = v > 0                                                    # E[spend | buys in the 56 days]
        cond = lgb.train({**base, "objective": "gamma"}, lgb.Dataset(X[b], v[b] * 100, feature_name=names),
                         num_boost_round=300)
    haz = None
    if HAZARD or STACK:
        fw = np.concatenate(fws)
        off = np.cumsum([0] + [len(a) for a in fws])
        sel = np.concatenate([np.sort(rng.choice(np.arange(a, b), min(HAZ_PER_CUTOFF, b - a), replace=False))
                              for a, b in zip(off[:-1], off[1:])])
        Xh, yh = expand(X[sel], fw[sel])
        haz = lgb.train({**base, "objective": "binary"}, lgb.Dataset(Xh, yh, feature_name=names + ["week"]),
                        num_boost_round=400)
        haz.free_dataset()
        del Xh, yh
    meta = None
    if STACK:                                                        # C17: out-of-time meta-learner
        from sklearn.linear_model import LogisticRegression
        blk = np.repeat(np.arange(len(idl)), [len(a) for a in idl])
        old, new = blk < len(idl) - 1, blk == len(idl) - 1
        clf_o = lgb.train({**base, "objective": "binary", **CLF_PARAMS},
                          lgb.Dataset(X[old], y[old], feature_name=names), num_boost_round=CLF_ROUNDS)
        so = sel[old[sel]]
        Xh, yh = expand(X[so], fw[so])
        haz_o = lgb.train({**base, "objective": "binary"}, lgb.Dataset(Xh, yh, feature_name=names + ["week"]),
                          num_boost_round=400)
        del Xh, yh
        Xn = X[new]
        Z = _stack_inputs(clf_o.predict(Xn), hazard_predict(haz_o, Xn)[0], Xn[:, names.index("bg_p_churn")])
        meta = LogisticRegression(C=1.0, max_iter=500).fit(Z, y[new])
        del Xn, clf_o, haz_o
        LAST["meta"] = (meta.coef_.ravel().round(3).tolist(), round(float(meta.intercept_[0]), 3))
        print(f"    stack meta [gbdt, hazard, bgnbd] coef {LAST['meta'][0]} intercept {LAST['meta'][1]}", flush=True)
    LAST.update(clf=clf, reg=reg, haz=haz, names=names)
    del X
    _, Xt = build(ctx.tx, ctx.T, ctx.test_ids, rng, ctx.articles, ctx.customers, pstats)
    if pc_extra is not None:
        Xt = np.hstack([Xt, pc_extra])
    if dept_te is not None:
        j, d_tr, ids_all = dept_te
        d_te = np.nan_to_num(Xt[:, j], nan=-1).astype(np.int64)
        Xt[:, j] = postal_te(d_tr, y.astype(np.float64), ids_all % 5, d_te, ids_all,
                             ctx.test_ids.astype(np.int64))[1]
    if taste_sup is not None:
        hd, keep_cols, ridge_all = taste_sup
        st = ridge_all.predict(np.nan_to_num(Xt[:, hd].astype(np.float64)))
        Xt = np.hstack([Xt[:, keep_cols], st[:, None].astype(np.float32)])
    p_clf = clf.predict(Xt)
    if bag:
        p_clf = (p_clf + sum(m_b.predict(Xt) for m_b in bag)) / (1 + len(bag))
    p_mlp = None
    if mlp is not None:                                              # C41: logit blend with the MLP
        p_mlp = mlp_predict(mlp, Xt)
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
        p_gbdt = p_clf
        p_clf = 1 / (1 + np.exp(-((1 - MLP_W) * lg(p_gbdt) + MLP_W * lg(p_mlp))))
        LAST["p_gbdt"], LAST["p_mlp"] = p_gbdt, p_mlp
    LAST.update(Xt=Xt, test_ids=ctx.test_ids, money=money)
    if seg_models is not None:
        sgt = _segment(Xt, names)
        p_seg = p_clf.copy()
        for k, mdl in seg_models.items():
            p_seg[sgt == k] = mdl.predict(Xt[sgt == k])
        LAST["p_global"], LAST["p_seg"] = p_clf, p_seg
        p_clf = SEG_W * p_seg + (1 - SEG_W) * p_clf
    out = {"p_churn": p_clf, "value": reg.predict(Xt)}
    dump = {"ids": ctx.test_ids, "p_clf": p_clf, "value": out["value"], "p_bg": Xt[:, names.index("bg_p_churn")]}
    if p_mlp is not None:
        dump.update(p_gbdt=LAST["p_gbdt"], p_mlp=p_mlp)
    if HAZARD or STACK:
        p_haz, surv = hazard_predict(haz, Xt)
        if STACK:
            out["p_churn"] = meta.predict_proba(_stack_inputs(p_clf, p_haz, Xt[:, names.index("bg_p_churn")]))[:, 1]
        else:
            out["p_churn"] = {"clf": p_clf, "hazard": p_haz,
                              "blend": BLEND_W * p_clf + (1 - BLEND_W) * p_haz}[P_MODE]
        dump.update(p_haz=p_haz, surv=surv.astype(np.float32))
    p = out["p_churn"]
    if cond is not None:
        e_cond = cond.predict(Xt)
        dump["e_cond"] = e_cond
        if VALUE_MODE == "hurdle":
            out["value"] = (1 - p) * e_cond
    trail = Xt[:, names.index("M180")].astype(np.float64)
    out["target"] = {"p": p, "p_trail": p * trail, "p_cond": p * (e_cond if cond is not None else trail)}[TARGET_MODE]
    dump["value_raw"] = out["value"] if VALUE_MODE != "log" else (money.predict(Xt) if money is not None
                                                                   else np.expm1(out["value"]))
    if seg_models is not None:
        dump.update(p_global=LAST["p_global"], p_seg=LAST["p_seg"])
    dump["p_final"] = p
    dump["target"] = out["target"]
    if DUMP_TAG:
        d =os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "dumps")
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, f"{DUMP_TAG}_{ctx.mode}_{ctx.T_date}_s{ctx.seed}.npz"), **dump)
    return out
