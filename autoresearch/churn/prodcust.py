"""C108-C110: customer value per product, the early-winner case's "customer value per product: not linked" gap.

Steps (each one call, results in .cache/prodcust/<data>/):
  events    one row per customer-day with a purchase (an "event"): the day's basket, the customer's history before
            that day, and realised forward spend F182 / F365 = spend in (d, d + 182] / (d, d + 365], NaN where the
            data ends first. A customer is new on the day of their first purchase in the data (from 2018-09-20).
  score     the value model: C50's new-customer model extended to returning buyers (the basket features plus the
            customer's history). Rolling and time-respecting: events in the 28-day block [A, A + 28) are scored by a
            Tweedie LightGBM trained on events in [max(2018-11-01, A - 365), A - 183], whose 6-month outcome ended
            before A. Blocks from 2019-06-01. One aggregate look-ahead: within each block, new and returning buyers'
            predictions are rescaled to their class's realised mean F182 over Jun 2019 - Mar 2020 (the data's short
            history makes early "new" customers impure; see `levels`). 12-month value = predicted F182 x r, with
            r = realised F365 / F182 on Jun - Sep 2019 events (new and returning separately): a stated scale factor.
  launches  per-launch aggregates. Launch = first sale in the data between 2019-06-01 and 2020-07-28 (early_prepare's
            eligibility, which needs 56 days of follow-up). Weeks 0-8 = age 0..55, weeks 2-8 = age 7..55 (the
            early-winner target). Product-level only: no customer ids leave the cache.
  report    analysis_product_customer.md: C108 and C109 (full H&M), and product_value_per_unit.csv (product group x
            price band lookup for the early-winner case's value-per-unit model).
  money     C110 on one data set: reorders picked at day 28 by (i), (ii), (iii) or margin alone.
  money_report  analysis_product_customer_villoid.md: C110 across the five replicas and full H&M.
  case      case_data.json key c108_c110 (aggregates only).
  levels    diagnostic: realised forward value by purchase block, new and returning.

usage: prodcust.py events|score|launches|money|levels [--data hm|villoid|villoid_s1..s4] [--blocks i j ...]
       prodcust.py report [--data hm]
       prodcust.py money_report | case
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

KM = 2048                                   # event key = cid * KM + day (days < 734)
L0 = cp.day("2018-11-01")                   # earliest training event (6 weeks of history)
BURN = cp.day("2018-12-20")                 # C50's burn-in, for the 12-month ratio
B0 = cp.day("2019-06-01")                   # first scored block, first launch
LAUNCH_HI = cp.day("2020-07-28")            # last launch with 56 days of follow-up
H6, H12 = 182, 365
BLOCK = 28
QUARTER = 91                                # launch periods for winner groups: 13 weeks from 2019-06-01
MIN_GROUP = 30                              # early_prepare: groups with >= 30 launches
TOP = 0.10
MARGIN = 0.5
NOK_PER_UNIT, EUR_PER_UNIT = 4700.0, 409.0  # C70 (the parent's C63) scale
MAX_TRAIN = 800_000
IG = ["Ladieswear", "Menswear", "Baby/Children", "Divided", "Sport"]
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def setup(data):
    if data != "hm":
        s = data[len("villoid"):]
        cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
        cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")
    store = os.path.join(HERE, ".cache", "prodcust", data)
    os.makedirs(store, exist_ok=True)
    return store


def articles_sorted():
    art = cp._articles()
    art = art.sort_values("article_id").reset_index(drop=True)
    return art, art.article_id.values.astype(np.int64)


# ---------------------------------------------------------------------------------------------------------------
# events

def events(store):
    t0 = time.time()
    tx = cp._load("full")
    n = len(tx)
    last = int(tx.day.max())
    art, aid = articles_sorted()
    ai = np.searchsorted(aid, tx.art).astype(np.int32)
    u, fi = np.unique(ai, return_index=True)
    fa = np.full(len(aid), np.iinfo(np.int16).max, np.int16)
    fa[u] = tx.day[fi]                                   # tx is sorted by day: first occurrence = first sale
    del u, fi
    ig_code = np.full(len(aid), -1, np.int8)
    names = art.index_group_name.astype(str).values
    for j, g in enumerate(IG):
        ig_code[names == g] = j

    cdir = os.path.join(store, "cols")
    os.makedirs(cdir, exist_ok=True)
    feat = []

    def put(nm, v):                                   # one feature column per file, freed right away
        np.save(os.path.join(cdir, nm + ".npy"), np.asarray(v, np.float32))
        feat.append(nm)

    key = tx.cid.astype(np.int64) * KM + tx.day
    order = np.argsort(key, kind="stable")
    ks = key[order]
    del key
    starts = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
    ev_key = ks[starts]
    del ks
    E = len(starts)
    say(f"{n:,} rows, {E:,} customer-days, {time.time() - t0:.0f}s")
    items = np.diff(np.append(starts, n)).astype(np.float32)
    po = tx.price[order]
    spend = np.add.reduceat(po.astype(np.float64), starts)
    put("b_items", items)
    put("b_spend", spend * 100)
    put("b_mean_price", spend / items * 100)
    put("b_max_price", np.maximum.reduceat(po, starts).astype(np.float64) * 100)
    del po
    put("b_online", np.add.reduceat((tx.ch[order] == 2).astype(np.int32), starts) / items)
    ao = ai[order]
    del ai
    put("b_new_arrival", np.add.reduceat(((tx.day[order] - fa[ao]) <= 14).astype(np.int32), starts) / items)
    igo = ig_code[ao]
    del ao, order
    for j, g in enumerate(IG):
        put("b_" + g.lower().replace("/", "_"), np.add.reduceat((igo == j).astype(np.int32), starts) / items)
    del igo, tx, starts, items
    ev_cid = (ev_key // KM).astype(np.int32)
    ev_day = (ev_key % KM).astype(np.int32)
    cs = np.concatenate([[0.0], np.cumsum(spend)])
    idx = np.arange(E)
    j0 = np.searchsorted(ev_key, ev_cid.astype(np.int64) * KM, side="left")
    is_new = j0 == idx
    put("is_new", is_new)
    put("tenure", ev_day - ev_day[j0])
    del j0
    put("recency", np.where(is_new, np.nan, ev_day - ev_day[np.maximum(idx - 1, 0)]))
    for w in (30, 91, 182, 365):
        jw = np.searchsorted(ev_key, ev_key - w, side="left")
        put(f"sp_{w}", (cs[idx] - cs[jw]) * 100)
        if w in (91, 365):
            put(f"n_{w}", idx - jw)
        del jw
    fwd = {}
    for H in (H6, H12):
        k = np.searchsorted(ev_key, ev_key + H, side="right")
        f = cs[k] - cs[idx + 1]
        f[ev_day + H > last] = np.nan
        fwd[H] = f.astype(np.float32)
        del k, f
    del cs, idx
    cust = cp._customers("full")
    age = np.full(int(max(ev_cid.max(), cust.cid.max())) + 1, np.nan)
    age[cust.cid.values] = cust.age.values
    put("age", age[ev_cid])
    put("weekday", (ev_day + 3) % 7)
    np.savez(os.path.join(store, "events.npz"), key=ev_key, day=ev_day.astype(np.int16), is_new=is_new,
             spend=spend.astype(np.float32), F182=fwd[H6], F365=fwd[H12])
    np.save(os.path.join(store, "first_sale.npy"), fa)
    json.dump({"features": feat, "E": int(E), "rows": int(n), "last_day": last},
              open(os.path.join(store, "events.json"), "w"))
    say(f"events done: {len(feat)} features, {time.time() - t0:.0f}s, peak {cp._rss_gb():.2f} GB")


# ---------------------------------------------------------------------------------------------------------------
# value model

def ratios(z):
    d = z["day"].astype(np.int32)
    m = (d >= B0) & np.isfinite(z["F365"])                 # Jun - Sep 2019 purchases, whose 12 months are observed
    r = {}
    for nm, sel in (("new", z["is_new"]), ("returning", ~z["is_new"])):
        s = m & sel
        r[nm] = float(z["F365"][s].sum() / z["F182"][s].sum())
    return r


def score(store, blocks, seed=0):
    t0 = time.time()
    meta = json.load(open(os.path.join(store, "events.json")))
    z = dict(np.load(os.path.join(store, "events.npz")))
    feat = meta["features"]
    C = [np.load(os.path.join(store, "cols", nm + ".npy")) for nm in feat]

    def Xof(rows):
        out = np.empty((len(rows), len(C)), np.float32)
        for c, col in enumerate(C):
            out[:, c] = col[rows]
        return out

    last = meta["last_day"]
    day = z["day"].astype(np.int32)
    pf = os.path.join(store, "pred182.npy")
    pred = np.load(pf) if os.path.exists(pf) else np.full(len(day), np.nan, np.float32)
    rf = os.path.join(store, "pred182_raw.npy")
    raw_all = np.load(rf) if os.path.exists(rf) else np.full(len(day), np.nan, np.float32)
    sf = os.path.join(store, "blocks.json")
    stats = json.load(open(sf)) if os.path.exists(sf) else {}
    rng = np.random.default_rng(seed)
    per = (day >= B0) & (day <= last - H6)
    LEVEL = {"new": float(z["F182"][per & z["is_new"]].mean()),
             "returning": float(z["F182"][per & ~z["is_new"]].mean())}
    say(f"class levels (realised mean F182, purchases {cp.date(B0)} .. {cp.date(last - H6)}): new "
        f"{LEVEL['new']:.4f}, returning {LEVEL['returning']:.4f}")
    base = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, num_threads=cp.NUM_THREADS, seed=seed, verbose=-1, deterministic=True,
                force_row_wise=True, objective="tweedie", tweedie_variance_power=1.5)
    for b in blocks:
        A = B0 + BLOCK * b
        if A > last:
            continue
        lo, hi = max(L0, A - H12), A - H6 - 1
        tr = np.flatnonzero((day >= lo) & (day <= hi))
        if len(tr) > MAX_TRAIN:
            tr = np.sort(rng.choice(tr, MAX_TRAIN, replace=False))
        te = np.flatnonzero((day >= A) & (day < A + BLOCK))
        y = z["F182"][tr].astype(np.float64)
        mdl = lgb.train(base, lgb.Dataset(Xof(tr), y * 100, feature_name=feat), 300)
        raw = mdl.predict(Xof(te)) / 100
        # level: within each block, new and returning buyers' mean prediction is set to that class's realised mean
        # over the analysis period (LEVEL). The ranking inside a class is the time-respecting model's; the two class
        # levels are the one aggregate look-ahead (the data's short history makes early "new" customers impure).
        p = raw.copy()
        nte = z["is_new"][te]
        lv = {}
        for nm, cls_te in (("new", nte), ("returning", ~nte)):
            p[cls_te] = raw[cls_te] * LEVEL[nm] / max(float(raw[cls_te].mean()), 1e-9)
            lv[nm] = LEVEL[nm]
        pred[te] = p.astype(np.float32)
        raw_all[te] = raw.astype(np.float32)
        f = z["F182"][te]
        ok = np.isfinite(f)
        st = {"A": cp.date(A), "train_from": cp.date(lo), "train_to": cp.date(hi), "n_train": int(len(tr)),
              "n_test": int(len(te)), "mean_pred": float(p.mean()), "mean_raw": float(raw.mean()),
              "level_new": lv["new"], "level_returning": lv["returning"]}
        if ok.mean() > 0.99:
            nw = nte[ok]
            st.update({"mean_real": float(f[ok].mean()), "spearman": float(spearmanr(p[ok], f[ok]).statistic),
                       "spearman_raw": float(spearmanr(raw[ok], f[ok]).statistic),
                       "cal_new": float(p[ok][nw].sum() / f[ok][nw].sum()),
                       "cal_returning": float(p[ok][~nw].sum() / f[ok][~nw].sum()),
                       "raw_new": float(raw[ok][nw].sum() / f[ok][nw].sum()),
                       "raw_returning": float(raw[ok][~nw].sum() / f[ok][~nw].sum()),
                       "sp_new": float(spearmanr(p[ok][nw], f[ok][nw]).statistic)})
        stats[str(b)] = st
        imp = sorted(zip(feat, mdl.feature_importance("gain")), key=lambda q: -q[1])[:6]
        say(f"  block {b} {st['A']}: train {len(tr):,} ({st['train_from']}..{st['train_to']}), test {len(te):,}, "
            f"pred {st['mean_pred']:.4f} (raw {st['mean_raw']:.4f}) real {st.get('mean_real', float('nan')):.4f} sp "
            f"{st.get('spearman', float('nan')):.3f} cal new {st.get('cal_new', float('nan')):.2f} ret "
            f"{st.get('cal_returning', float('nan')):.2f} (raw {st.get('raw_new', float('nan')):.2f} / "
            f"{st.get('raw_returning', float('nan')):.2f}) | {', '.join(k for k, _ in imp)} | {time.time() - t0:.0f}s")
    np.save(pf, pred)
    np.save(rf, raw_all)
    json.dump(stats, open(sf, "w"), indent=1)
    say(f"score done, peak {cp._rss_gb():.2f} GB")


# ---------------------------------------------------------------------------------------------------------------
# launches

def launches(store):
    t0 = time.time()
    z = dict(np.load(os.path.join(store, "events.npz")))
    pred = np.load(os.path.join(store, "pred182.npy"))
    fa = np.load(os.path.join(store, "first_sale.npy")).astype(np.int32)
    meta = json.load(open(os.path.join(store, "events.json")))
    last = meta["last_day"]
    r = ratios(z)
    tx = cp._load("full")
    art, aid = articles_sorted()
    lo_i, hi_i = np.searchsorted(tx.day, [B0, LAUNCH_HI + 56], side="left")
    day = tx.day[lo_i:hi_i].astype(np.int32)
    ai = np.searchsorted(aid, tx.art[lo_i:hi_i]).astype(np.int32)
    f = fa[ai]
    age = day - f
    m = (f >= B0) & (f <= LAUNCH_HI) & (age >= 0) & (age <= 55)
    day, ai, age = day[m], ai[m], age[m]
    cid = tx.cid[lo_i:hi_i][m].astype(np.int64)
    price = tx.price[lo_i:hi_i][m].astype(np.float64)
    del tx, f, m
    e = np.searchsorted(z["key"], cid * KM + day)
    la = np.unique(ai)
    li = np.searchsorted(la, ai)                       # launch index 0..NL-1
    NL = len(la)
    say(f"{NL:,} launches, {len(ai):,} weeks 0-8 rows, {time.time() - t0:.0f}s")
    new_e = z["is_new"][e]
    p182 = pred[e].astype(np.float64)
    p365 = p182 * np.where(new_e, r["new"], r["returning"])
    F182, F365 = z["F182"][e].astype(np.float64), z["F365"][e].astype(np.float64)
    bsp = z["spend"][e].astype(np.float64)
    wk = (day - day.min()) // 7
    # buyer = (launch, customer); the buyer's first purchase day of the launch
    pair = li.astype(np.int64) * (1 << 22) + cid
    o = np.lexsort((age, pair))
    ps = pair[o]
    first = np.concatenate([[True], ps[1:] != ps[:-1]])
    fr = o[first]                                       # first row of each buyer
    bid = np.cumsum(first) - 1                          # buyer index of each row (in sorted order)
    nb = len(fr)
    fage = age[fr]
    sd = age[o] == fage[bid]                            # rows of the buyer's first purchase day of the launch
    bprice = np.bincount(bid[sd], weights=price[o][sd], minlength=nb)
    credit = np.minimum(bprice / np.maximum(bsp[fr], 1e-9), 1.0)   # the launch's share of the buyer's basket spend
    b_li, b_new = li[fr], new_e[fr]
    # weekly mean realised F182 of all new customers (seasonality reference for the value index)
    zd = z["day"].astype(np.int32)
    zm = z["is_new"] & (zd >= B0) & np.isfinite(z["F182"])
    w_all = (zd[zm] - day.min()) // 7
    wmean = np.bincount(w_all, weights=z["F182"][zm], minlength=200) / np.maximum(np.bincount(w_all, minlength=200), 1)
    pm_all = z["is_new"] & (zd >= B0) & np.isfinite(pred)
    wp = (zd[pm_all] - day.min()) // 7
    wpred = np.bincount(wp, weights=pred[pm_all], minlength=200) / np.maximum(np.bincount(wp, minlength=200), 1)

    def bc(idx, w=None):
        return np.bincount(idx, weights=w, minlength=NL).astype(np.float64)

    T = {"article_id": aid[la], "first_day": fa[la]}
    # C108: weeks 0-8
    T["units"], T["revenue"], T["buyers"] = bc(li), bc(li, price), bc(b_li)
    T["new_buyers"] = bc(b_li, b_new)
    T["new_credit"] = bc(b_li, credit * b_new)
    nb6 = b_new & np.isfinite(F182[fr])
    nb12 = b_new & np.isfinite(F365[fr])
    T["new_n6"], T["new_F182"] = bc(b_li, nb6), bc(b_li, np.where(nb6, F182[fr], 0))
    T["new_n12"], T["new_F365"] = bc(b_li, nb12), bc(b_li, np.where(nb12, F365[fr], 0))
    T["new_first"] = bc(b_li, np.where(b_new, bsp[fr], 0))
    T["new_ref182"] = bc(b_li, np.where(nb6, wmean[wk[fr]], 0))       # same-week new-customer F182
    T["new_pred182"] = bc(b_li, np.where(b_new, p182[fr], 0))
    T["new_refpred"] = bc(b_li, np.where(b_new, wpred[wk[fr]], 0))
    T["new_pred365"] = bc(b_li, np.where(b_new, p365[fr], 0))
    T["new_credit_pred365"] = bc(b_li, np.where(b_new, credit * p365[fr], 0))
    T["new_credit_F182"] = bc(b_li, np.where(nb6, credit * F182[fr], 0))
    T["new_credit_ref182"] = bc(b_li, np.where(nb6, credit * wmean[wk[fr]], 0))
    T["all_pred182"] = bc(b_li, p182[fr])
    T["all_pred365"] = bc(b_li, p365[fr])
    ab6 = np.isfinite(F182[fr])
    T["all_n6"], T["all_F182"] = bc(b_li, ab6), bc(b_li, np.where(ab6, F182[fr], 0))
    # split halves of new buyers (by customer hash) for reliability
    h = (cp._hash(cid[fr].astype(np.int32)) % 2).astype(bool)
    for k, sel in (("a", h), ("b", ~h)):
        s6 = nb6 & sel
        T[f"new_n6_{k}"], T[f"new_F182_{k}"] = bc(b_li, s6), bc(b_li, np.where(s6, F182[fr], 0))
        T[f"new_ref182_{k}"] = bc(b_li, np.where(s6, wmean[wk[fr]], 0))
        sp = b_new & sel
        T[f"new_np_{k}"], T[f"new_pred182_{k}"] = bc(b_li, sp), bc(b_li, np.where(sp, p182[fr], 0))
        T[f"new_refpred_{k}"] = bc(b_li, np.where(sp, wpred[wk[fr]], 0))
    # C109: weeks 2-8 (age 7..55)
    w2 = age >= 7
    T["units7"], T["revenue7"] = bc(li[w2]), bc(li[w2], price[w2])
    T["val365_7"] = bc(li[w2], p365[w2])                                # sum over units of the buyer's 12-month value
    ok6 = w2 & np.isfinite(F182)
    T["n6_7"], T["valF182_7"] = bc(li[ok6]), bc(li[ok6], F182[ok6])
    bw2 = b_new & (fage >= 7)
    T["new7"] = bc(b_li, bw2)
    T["new7_credit_pred365"] = bc(b_li, np.where(bw2, credit * p365[fr], 0))
    bw6 = bw2 & np.isfinite(F182[fr])
    T["new7_credit_F182"] = bc(b_li, np.where(bw6, credit * F182[fr], 0))
    # C110: decision after weeks 2-4 (age 7..27), outcome in weeks 5-8 (age 28..55)
    e4, l8 = (age >= 7) & (age <= 27), age >= 28
    T["units7_27"], T["val365_7_27"] = bc(li[e4]), bc(li[e4], p365[e4])
    T["revenue7_27"] = bc(li[e4], price[e4])
    bw4 = b_new & (fage >= 7) & (fage <= 27)
    T["new_7_27_credit_pred365"] = bc(b_li, np.where(bw4, credit * p365[fr], 0))
    T["units28"], T["revenue28"], T["val365_28"] = bc(li[l8]), bc(li[l8], price[l8]), bc(li[l8], p365[l8])
    ok8 = l8 & np.isfinite(F182)
    T["n6_28"], T["valF182_28"] = bc(li[ok8]), bc(li[ok8], F182[ok8])
    bw8 = b_new & (fage >= 28)
    T["new28"], T["new28_credit_pred365"] = bc(b_li, bw8), bc(b_li, np.where(bw8, credit * p365[fr], 0))
    bw8r = bw8 & np.isfinite(F182[fr])
    T["new28_n6"], T["new28_credit_F182"] = bc(b_li, bw8r), bc(b_li, np.where(bw8r, credit * F182[fr], 0))
    D = pd.DataFrame(T)
    a = art.iloc[la]
    for c in ("department_no", "department_name", "product_type_name", "product_group_name", "index_group_name",
              "garment_group_name", "colour_group_name"):
        if c in a.columns:
            D[c] = a[c].astype(str).values
    D.to_parquet(os.path.join(store, "launches.parquet"))
    json.dump({"ratios": r, "n_launches": int(NL), "n_rows": int(len(ai)), "n_buyers": int(nb), "last_day": last},
              open(os.path.join(store, "launches.json"), "w"), indent=1)
    say(f"launches done: {nb:,} buyers, ratios {r}, {time.time() - t0:.0f}s, peak {cp._rss_gb():.2f} GB")


# ---------------------------------------------------------------------------------------------------------------
# analysis helpers

def groups(D):
    """Winner groups: department x 13-week launch period from 2019-06-01; groups with >= MIN_GROUP launches."""
    per = (D.first_day.values - B0) // QUARTER
    g = D.department_no.astype(str).values + "|" + per.astype(str)
    cnt = pd.Series(g).map(pd.Series(g).value_counts()).values
    return g, cnt >= MIN_GROUP, per


def top_sets(score, g, sel):
    """Boolean: in the top 10% of its group by score (ties broken by launch order, k = max(1, int(0.1 n)))."""
    out = np.zeros(len(score), bool)
    s = pd.DataFrame({"s": score, "g": g, "i": np.arange(len(score))})[sel]
    for _, x in s.groupby("g"):
        k = max(1, int(len(x) * TOP))
        out[x.sort_values(["s", "i"], ascending=[False, True]).i.values[:k]] = True
    return out


def pct_rank(score, g, sel):
    s = pd.Series(score)[sel]
    return s.groupby(pd.Series(g)[sel]).rank(pct=True)


def price_band(D, sel):
    """Quintile of the launch's mean weeks 0-8 selling price within its department (all periods)."""
    p = D.revenue / np.maximum(D.units, 1)
    q = p[sel].groupby(D.department_no[sel]).rank(pct=True)
    b = np.full(len(D), -1)
    b[np.flatnonzero(sel)] = np.minimum((q.values * 5).astype(int), 4)
    return b


BANDS = ["lowest fifth", "second", "middle", "fourth", "highest fifth"]
QL = ["lowest fifth", "second fifth", "middle fifth", "fourth fifth", "highest fifth"]


def fmt(x, d=2):
    return f"{x:.{d}f}"


# ---------------------------------------------------------------------------------------------------------------
# report: C108 and C109 on full H&M

def report(store, out_md):
    D = pd.read_parquet(os.path.join(store, "launches.parquet"))
    meta = json.load(open(os.path.join(store, "launches.json")))
    blocks = json.load(open(os.path.join(store, "blocks.json")))
    r = meta["ratios"]
    eur = EUR_PER_UNIT
    say("# C108-C109: customer value per product (full H&M)")
    say()
    say(f"{len(D):,} launches with first sale 2019-06-01 .. 2020-07-28 (the early-winner eligibility); "
        f"{meta['n_buyers']:,} launch-buyer pairs in weeks 0-8. A new customer makes their first purchase in the data "
        "(from 2018-09-20) on that day. Forward value F = spend after the purchase day: 6 months (182 days) or 12 "
        f"months (365). Euros at EUR {eur:.0f} per data price unit (the replica scale), for orientation only.")
    say()
    say("## The value model (time-respecting)")
    say()
    b0 = blocks[min(blocks, key=int)]
    say("C50's new-customer value model extended to every buyer: the day's basket (items, spend, prices, online, "
        "new-arrival and index-group shares), the customer's history before that day (new or not, tenure, recency, "
        "purchase days and spend over 30-365 days) and age. Each 28-day block of purchases from 2019-06-01 is scored "
        "by a Tweedie LightGBM trained on purchases whose 6-month outcome ended before the block starts (from "
        "2018-11-01, so the first blocks learn from 6-10 weeks of history).")
    say()
    say("**One aggregate look-ahead.** The data starts in Sep 2018, so early \"new\" customers are impure: many are "
        "returning customers seen for the first time. Their realised 6-month value falls from 0.21 units (Nov 2018) "
        "to a stable 0.08-0.09 from Jun 2019, and the raw model over-predicts 1.2-2.3x where it learnt from those "
        "months. A retailer with full history would know the true levels, so within each block the predictions are "
        f"rescaled to the realised mean of their class over the analysis period: new {b0['level_new']:.4f}, "
        f"returning {b0['level_returning']:.4f} units. Rankings inside a class are the time-respecting model's. "
        f"12-month value = 6-month value x {r['new']:.2f} (new) or x {r['returning']:.2f} (returning), the realised "
        "ratios on Jun - Sep 2019 purchases.")
    say()
    say("| block | training purchases | scored | Spearman with realised F182 | predicted / realised, new | returning "
        "| raw model, new | returning |")
    say("|---|---|---|---|---|---|---|---|")
    for b in sorted(blocks, key=int):
        s = blocks[b]
        if "spearman" in s:
            say(f"| {s['A']} | {s['n_train']:,} ({s['train_from']} .. {s['train_to']}) | {s['n_test']:,} | "
                f"{s['spearman']:.3f} | {s['cal_new']:.2f} | {s['cal_returning']:.2f} | {s['raw_new']:.2f} | "
                f"{s['raw_returning']:.2f} |")
        else:
            say(f"| {s['A']} | {s['n_train']:,} ({s['train_from']} .. {s['train_to']}) | {s['n_test']:,} | "
                "not yet observed | | | | |")
    say()

    # ---------------- C108
    say("## C108: acquisition value per launch")
    say()
    nb, nn = D.buyers.sum(), D.new_buyers.sum()
    sh = D.new_buyers / np.maximum(D.buyers, 1)
    big = D.buyers >= 50
    say(f"- **(a) New-customer share.** {nn / nb:.1%} of weeks 0-8 buyers of a launch are new customers "
        f"({int(nn):,} of {int(nb):,}). Across launches with 50+ buyers ({int(big.sum()):,}): median "
        f"{sh[big].median():.1%}, 10th-90th percentile {sh[big].quantile(0.1):.1%} - {sh[big].quantile(0.9):.1%}. "
        f"A new customer's first basket holds {D.new_buyers.sum() / max(D.new_credit.sum(), 1e-9):.1f} launches' worth "
        "of credit on average (the launch's share of the first basket's spend).")
    c6 = D.new_n6.sum() > 0
    m6 = D.new_F182.sum() / D.new_n6.sum()
    m12 = D.new_F365.sum() / max(D.new_n12.sum(), 1)
    f6 = D.first_day <= last_launch(meta, H6)
    f12 = D.first_day <= last_launch(meta, H12)
    say(f"- **(b) Realised value of the new customers after their first order** (complete for launches up to "
        f"{cp.date(last_launch(meta, H6))} at 6 months and {cp.date(last_launch(meta, H12))} at 12): 6 months "
        f"{m6:.4f} units (EUR {m6 * eur:.0f}), 12 months {m12:.4f} (EUR {m12 * eur:.0f}; Jun-Jul 2019 launches only). "
        f"All buyers of the same launches: 6 months {D.all_F182[f6].sum() / D.all_n6[f6].sum():.4f} "
        f"(EUR {D.all_F182[f6].sum() / D.all_n6[f6].sum() * eur:.0f}).")
    pa = D.all_pred182.sum() / D.buyers.sum()
    pn = D.new_pred182.sum() / max(D.new_buyers.sum(), 1)
    say(f"- **(c) Predicted value of the early buyers** (all launches, time-respecting): 6-month forward value "
        f"{pa:.4f} for all buyers (EUR {pa * eur:.0f}), {pn:.4f} for the new ones (EUR {pn * eur:.0f}); 12 months x "
        f"{r['returning']:.2f} / x {r['new']:.2f}.")
    say()
    # value index: new buyers' realised F182 relative to all new customers acquired the same week
    say("### Which launches bring in high-value new customers?")
    say()
    say("Value index = the launch's new customers' realised 6-month forward value / that of all new customers "
        "acquired in the same weeks (1.00 = average; removes the season). Launches up to "
        f"{cp.date(last_launch(meta, H6))} with 20+ new customers whose 6 months are observed.")
    say()
    V = D[f6 & (D.new_n6 >= 20)].copy()
    V["vi"] = V.new_F182 / V.new_ref182
    say(f"- {len(V):,} launches. Value index median {V.vi.median():.2f}, 10th-90th percentile "
        f"{V.vi.quantile(0.1):.2f} - {V.vi.quantile(0.9):.2f}.")
    # reliability: halves
    va = V.new_F182_a / V.new_ref182_a
    vb = V.new_F182_b / V.new_ref182_b
    okh = (V.new_n6_a >= 10) & (V.new_n6_b >= 10)
    rho = spearmanr(np.log(va[okh] + 1e-3), np.log(vb[okh] + 1e-3)).statistic
    say(f"- **Is it a property of the launch?** Splitting each launch's new customers in two random halves, the two "
        f"halves' value indices correlate at Spearman {rho:.2f} ({int(okh.sum()):,} launches with 10+ per half); "
        f"the Spearman-Brown reliability of the full index is {2 * rho / (1 + rho):.2f}.")
    pv = D.new_pred182 / np.maximum(D.new_refpred, 1e-9)
    okp = f6 & (D.new_n6 >= 20)
    rp = spearmanr(pv[okp], V.vi).statistic
    say(f"- **Can it be known at week 8?** The predicted index (the model's value of the new buyers at their first "
        f"order / the same weeks' mean) correlates with the realised index at Spearman {rp:.2f}.")
    pa_ = D.new_pred182_a / np.maximum(D.new_refpred_a, 1e-9)
    pb_ = D.new_pred182_b / np.maximum(D.new_refpred_b, 1e-9)
    okq = (D.new_np_a >= 10) & (D.new_np_b >= 10)
    rq = spearmanr(pa_[okq], pb_[okq]).statistic
    say(f"  The predicted index is reliable across halves at Spearman {rq:.2f} ({int(okq.sum()):,} launches, all "
        "periods).")
    say()
    qv = pd.qcut(pv[okp].rank(method="first"), 5, labels=False)
    say("| launches by predicted index at week 8 | predicted index | realised index of their new customers | "
        "new customers |")
    say("|---|---|---|---|")
    quint = []
    for qq in range(5):
        x = V[qv.values == qq]
        pi = x.new_pred182.sum() / x.new_refpred.sum()
        ri = x.new_F182.sum() / x.new_ref182.sum()
        say(f"| {QL[qq]} | {pi:.2f} | {ri:.2f} | {int(x.new_buyers.sum()):,} |")
        quint.append({"q": qq, "pred_index": float(pi), "real_index": float(ri)})
    say()
    cw = V.new_credit_F182.sum() / V.new_credit_ref182.sum()
    c108 = {"launches": int(len(D)), "buyers": int(nb), "new_buyers": int(nn), "new_share": float(nn / nb),
            "new_share_median_50plus": float(sh[big].median()), "new_share_p10": float(sh[big].quantile(0.1)),
            "new_share_p90": float(sh[big].quantile(0.9)),
            "new_F182_units": float(m6), "new_F182_eur": float(m6 * eur), "new_F365_units": float(m12),
            "new_F365_eur": float(m12 * eur), "all_F182_units": float(D.all_F182[f6].sum() / D.all_n6[f6].sum()),
            "pred_all_F182_units": float(pa), "pred_new_F182_units": float(pn),
            "value_index_launches": int(len(V)), "value_index_median": float(V.vi.median()),
            "value_index_p10": float(V.vi.quantile(0.1)), "value_index_p90": float(V.vi.quantile(0.9)),
            "value_index_credit_weighted": float(cw), "split_half_realised": float(rho),
            "spearman_brown_realised": float(2 * rho / (1 + rho)), "pred_vs_real_spearman": float(rp),
            "split_half_predicted": float(rq), "quintiles": quint, "ratios": r, "levels": {
                "new": b0["level_new"], "returning": b0["level_returning"]}}
    say(f"New customers who buy a launch are worth more than the average new customer of the same weeks (median "
        f"index {V.vi.median():.2f}) because big first baskets touch several launches and are worth more (C50). "
        f"Credit-weighted (each new customer split across the launches in the first basket by spend) the index is "
        f"{cw:.2f}.")
    say()
    # by attributes
    sel_all = D.buyers > 0
    D["band"] = price_band(D, sel_all)
    V = V.join(D[["band"]])
    tbl = []
    for col, nm in (("index_group_name", "index group"), ("product_group_name", "product group"),
                    ("band", "price band within department")):
        say(f"| {nm} | launches | new-customer share of buyers | value index (realised, 6 m) | predicted index |")
        say("|---|---|---|---|---|")
        g = D.groupby(col)
        for k, x in g:
            if len(x) < 100:
                continue
            xv = V[V[col] == k] if col in V else V[V.index.isin(x.index)]
            vi = xv.new_F182.sum() / max(xv.new_ref182.sum(), 1e-9) if len(xv) else float("nan")
            pidx = x.new_pred182.sum() / max(x.new_refpred.sum(), 1e-9)
            lab = BANDS[int(k)] if col == "band" and int(k) >= 0 else k
            if col == "band" and int(k) < 0:
                continue
            say(f"| {lab} | {len(x):,} | {x.new_buyers.sum() / x.buyers.sum():.1%} | {vi:.2f} | {pidx:.2f} |")
            tbl.append({"by": nm, "group": str(lab), "launches": int(len(x)),
                        "new_share": float(x.new_buyers.sum() / x.buyers.sum()), "value_index": float(vi),
                        "pred_index": float(pidx)})
        say()
    # product types: top and bottom by predicted index, 150+ launches
    pt = D.groupby("product_type_name").agg(n=("buyers", "size"), nb=("new_buyers", "sum"), b=("buyers", "sum"),
                                            p=("new_pred182", "sum"), rp=("new_refpred", "sum"))
    pt = pt[pt.n >= 150]
    pt["idx"] = pt.p / pt.rp
    pt["share"] = pt.nb / pt.b
    pt = pt.sort_values("idx", ascending=False)
    say("Product types with 150+ launches, by the predicted value index of the new customers they bring:")
    say()
    say("| product type | launches | new-customer share | predicted index |")
    say("|---|---|---|---|")
    for k, x in list(pt.head(8).iterrows()) + [("...", None)] + list(pt.tail(6).iterrows()):
        if x is None:
            say("| ... | | | |")
            continue
        say(f"| {k} | {int(x.n):,} | {x.share:.1%} | {x.idx:.2f} |")
    say()

    # ---------------- C109
    say("## C109: does customer value change which products are winners?")
    say()
    g, sel, per = groups(D)
    say(f"Winner groups: department x 13-week launch period (from 2019-06-01), {len(set(g[sel])):,} groups with "
        f"{MIN_GROUP}+ launches, {int(sel.sum()):,} launches. Top 10% per group, as the early-winner case. All "
        "three rankings on weeks 2-8 (age 7-55):")
    say()
    say("- (i) units, the early-winner target;")
    say("- (ii) units x the mean predicted 12-month value of the customers who bought them (the sum over units of "
        "the buyer's value);")
    say("- (iii) gross margin on the units (50% of revenue) plus 50% of the predicted 12-month forward value of the "
        "new customers the launch acquired, credited by the launch's share of their first basket.")
    say()
    s1 = D.units7.values
    s2 = D.val365_7.values
    s3 = MARGIN * D.revenue7.values + MARGIN * D.new7_credit_pred365.values
    sm = MARGIN * D.revenue7.values
    T1, T2, T3, Tm = (top_sets(s, g, sel) for s in (s1, s2, s3, sm))
    k = T1.sum()
    say("| | top-10% sets overlap with (i) | Spearman with (i), within group | weeks 2-8 units in the top set, "
        "% of (i)'s | gross margin, % of (i)'s | buyers' 12-month value, % of (i)'s | new-customer value acquired, "
        "% of (i)'s |")
    say("|---|---|---|---|---|---|---|")
    res = {}
    nv = D.new7_credit_pred365.values
    r1 = pct_rank(s1, g, sel)
    for nm, s, T in (("(i) units", s1, T1), ("(ii) units x buyer value", s2, T2),
                     ("(iii) margin + new-customer value", s3, T3), ("for reference: margin alone", sm, Tm)):
        ov = (T & T1).sum() / k
        sp = spearmanr(pct_rank(s, g, sel), r1).statistic
        u, mg = s1[T].sum() / s1[T1].sum(), sm[T].sum() / sm[T1].sum()
        v, nvv = s2[T].sum() / s2[T1].sum(), nv[T].sum() / nv[T1].sum()
        say(f"| {nm} | {ov:.1%} | {sp:.3f} | {u:.1%} | {mg:.1%} | {v:.1%} | {nvv:.1%} |")
        res[nm] = {"overlap": float(ov), "spearman": float(sp), "units_vs_i": float(u), "margin_vs_i": float(mg),
                   "value_vs_i": float(v), "new_value_vs_i": float(nvv)}
    ov23, ov3m = (T2 & T3).sum() / k, (T3 & Tm).sum() / k
    nshare = (MARGIN * nv[sel]).sum() / s3[sel].sum()
    say()
    say(f"(ii) and (iii) share {ov23:.1%} of their top sets; (iii) and margin alone {ov3m:.1%}. New-customer value "
        f"is {nshare:.1%} of (iii) summed over launches: most of (iii)'s move away from units is price (margin), "
        "the rest the new customers.")
    res["overlap_ii_iii"], res["overlap_iii_margin"], res["new_share_of_iii"] = float(ov23), float(ov3m), float(nshare)
    # realised check: launches up to the 6-month horizon
    chk = sel & (D.first_day.values <= last_launch(meta, H6))
    s2r = (D.valF182_7.values / np.maximum(D.n6_7.values, 1)) * s1
    T1c, T2c, T2r = top_sets(s1, g, chk), top_sets(s2, g, chk), top_sets(s2r, g, chk)
    kc = T1c.sum()
    say(f"Check with realised value (launches up to {cp.date(last_launch(meta, H6))}, {int(chk.sum()):,} "
        f"launches): ranking (ii) on realised 6-month forward value overlaps (i) by {(T2r & T1c).sum() / kc:.1%} and "
        f"the predicted (ii) by {(T2r & T2c).sum() / kc:.1%}.")
    say()
    # who moves up: composition of top sets
    say("### What moves up when customer value counts")
    say()
    say("Share of each top-10% set, and the mean change in within-group percentile rank from (i) to (ii):")
    say()
    r1 = pct_rank(s1, g, sel)
    r2 = pct_rank(s2, g, sel)
    r3 = pct_rank(s3, g, sel)
    dlt = (r2 - r1)
    dlt3 = (r3 - r1)
    comp = []
    for col, nm in (("band", "price band within department"), ("product_group_name", "product group")):
        say(f"| {nm} | launches | share of (i) top | (ii) top | (iii) top | rank change (i) to (ii) | (i) to (iii) |")
        say("|---|---|---|---|---|---|---|")
        vals = D[col].values
        for kk in sorted(set(vals[sel]), key=lambda q: (str(q))):
            if col == "band" and int(kk) < 0:
                continue
            m = sel & (vals == kk)
            if m.sum() < 100:
                continue
            lab = BANDS[int(kk)] if col == "band" else kk
            a1, a2, a3 = (T1 & m).sum() / k, (T2 & m).sum() / k, (T3 & m).sum() / k
            d2, d3 = dlt.loc[np.flatnonzero(m)].mean(), dlt3.loc[np.flatnonzero(m)].mean()
            say(f"| {lab} | {int(m.sum()):,} | {a1:.1%} | {a2:.1%} | {a3:.1%} | {d2 * 100:+.1f} | {d3 * 100:+.1f} |")
            comp.append({"by": nm, "group": str(lab), "launches": int(m.sum()), "top_i": float(a1), "top_ii": float(a2),
                         "top_iii": float(a3), "drank_ii": float(d2), "drank_iii": float(d3)})
        say()
    ptm = pd.DataFrame({"pt": D.product_type_name.values[sel], "d2": dlt.values, "d3": dlt3.values,
                        "in1": T1[sel], "in2": T2[sel], "in3": T3[sel]})
    agg = ptm.groupby("pt").agg(n=("d2", "size"), d2=("d2", "mean"), d3=("d3", "mean"), i1=("in1", "sum"),
                                i2=("in2", "sum"), i3=("in3", "sum"))
    agg = agg[agg.n >= 150].sort_values("d2", ascending=False)
    say("### Value per unit, for the early-winner case's \"value per unit\" model")
    say()
    say("Per unit sold in weeks 2-8: the gross margin (50% of the price) and the credited 12-month margin of the new "
        "customers acquired, as a share of that unit margin; and the buyers' 12-month value per unit (reached, not "
        "created) against the department average.")
    say()
    vpu_tbl = []
    dsum = D[sel].groupby("department_no")[["val365_7", "units7"]].sum()
    dep_mean = D.department_no.map(dsum.val365_7 / dsum.units7.clip(lower=1))
    for col, nm in (("product_group_name", "product group"), ("band", "price band within department")):
        say(f"| {nm} | units | margin per unit, EUR | new-customer margin per unit, % of unit margin | buyers' "
            "12-month value per unit vs department |")
        say("|---|---|---|---|---|")
        for kk, x in D[sel].groupby(col):
            if col == "band" and int(kk) < 0:
                continue
            if len(x) < 100:
                continue
            u = x.units7.sum()
            mpu = MARGIN * x.revenue7.sum() / u
            nshare_g = x.new7_credit_pred365.sum() / x.revenue7.sum()
            rel = (x.val365_7.sum() / u) / ((dep_mean[x.index] * x.units7).sum() / u)
            lab = BANDS[int(kk)] if col == "band" else kk
            say(f"| {lab} | {int(u):,} | {mpu * eur:.2f} | {nshare_g:.1%} | {rel:.2f} |")
            vpu_tbl.append({"by": nm, "group": str(lab), "units": int(u), "margin_per_unit_eur": float(mpu * eur),
                            "new_value_share_of_margin": float(nshare_g), "buyer_value_vs_dept": float(rel)})
        say()
    res["value_per_unit"] = vpu_tbl
    # lookup for the early-winner case: product group x price band, aggregates only, in data price units
    lk = []
    for (pg, bd), x in D[sel & (D.band >= 0)].groupby(["product_group_name", "band"]):
        u = x.units7.sum()
        if len(x) < 30 or u <= 0:
            continue
        mpu = MARGIN * x.revenue7.sum() / u
        lk.append({"product_group": pg, "price_band": BANDS[int(bd)], "launches": int(len(x)), "units_w2_8": int(u),
                   "margin_per_unit": round(float(mpu), 6),
                   "new_customer_margin_per_unit": round(float(MARGIN * x.new7_credit_pred365.sum() / u), 6),
                   "new_customer_share_of_unit_margin": round(float(x.new7_credit_pred365.sum() / x.revenue7.sum()), 4),
                   "new_customers_per_unit": round(float(x.new7.sum() / u), 4),
                   "buyer_value_per_unit_vs_department": round(float((x.val365_7.sum() / u) /
                                                                      ((dep_mean[x.index] * x.units7).sum() / u)), 3)})
    pd.DataFrame(lk).to_csv(os.path.join(HERE, "product_value_per_unit.csv"), index=False)
    res["lookup_rows"] = len(lk)
    say("Product types (150+ launches in scored groups), mean within-group percentile change from (i) to (ii):")
    say()
    say("| product type | launches | rank change to (ii) | to (iii) | in (i) top | (ii) top | (iii) top |")
    say("|---|---|---|---|---|---|---|")
    for kk, x in list(agg.head(7).iterrows()) + [("...", None)] + list(agg.tail(5).iterrows()):
        if x is None:
            say("| ... | | | | | | |")
            continue
        say(f"| {kk} | {int(x.n):,} | {x.d2 * 100:+.1f} | {x.d3 * 100:+.1f} | {int(x.i1)} | {int(x.i2)} | {int(x.i3)} |")
    say()
    open(out_md, "w").write("\n".join(OUT) + "\n")
    pts = [{"product_type": kk, "launches": int(x.n), "new_share": float(x.share), "pred_index": float(x.idx)}
           for kk, x in pt.iterrows()]
    ptc = [{"product_type": kk, "launches": int(x.n), "drank_ii": float(x.d2), "drank_iii": float(x.d3),
            "top_i": int(x.i1), "top_ii": int(x.i2), "top_iii": int(x.i3)} for kk, x in agg.iterrows()]
    json.dump({"c108": c108, "c108_tables": tbl, "c108_product_types": pts, "c109": res, "c109_composition": comp,
               "c109_product_types": ptc, "ratios": r}, open(os.path.join(store, "report.json"), "w"), indent=1)
    print(f"wrote {out_md}")


def last_launch(meta, H):
    """Last launch whose weeks 0-8 buyers all have H days of follow-up."""
    return meta["last_day"] - 55 - H


# ---------------------------------------------------------------------------------------------------------------
# C110: money on a replica

def money(store, data):
    """C110. A buyer reorders the top 10% of each department x 13-week group, picked by (i) or (ii).
    Assumptions (stated in the report): the reorder is what lets the launch keep selling, so it brings the sales the
    launch actually had after the decision, to the same buyers; the incremental value of a reorder is the gross
    margin on those units plus the 12-month forward margin of the new customers it acquires (credited by the launch's
    share of their first basket); returning buyers' value is reached, not created."""
    D = pd.read_parquet(os.path.join(store, "launches.parquet"))
    meta = json.load(open(os.path.join(store, "launches.json")))
    r = meta["ratios"]
    g, sel, per = groups(D)
    months = (LAUNCH_HI - B0 + 1) / 30.44
    res = {"data": data, "launches": int(len(D)), "scored": int(sel.sum()), "groups": int(len(set(g[sel]))),
           "months": months, "yr": 12 / months, "ratios": r, "revenue_w08": float(D.revenue.sum())}
    chk = sel & (D.first_day.values <= last_launch(meta, H6))

    def metrics(T, u, rev, val, new, newv, valr=None, newr=None, n6=None):
        m = {"picks": int(T.sum()), "units": float(u[T].sum()), "margin": float(MARGIN * rev[T].sum()),
             "value_per_unit": float(val[T].sum() / max(u[T].sum(), 1)), "new": float(new[T].sum()),
             "new_margin": float(MARGIN * newv[T].sum())}
        m["incremental"] = m["margin"] + m["new_margin"]
        if valr is not None:
            m["real_value_per_unit_182"] = float(valr[T].sum() / max(n6[T].sum(), 1))
            m["real_new_margin"] = float(MARGIN * r["new"] * newr[T].sum())
            m["real_incremental"] = m["margin"] + m["real_new_margin"]
        return m

    # decision at day 28 on weeks 2-4 (age 7..27); the reorder sells weeks 5-8 (age 28..55)
    out = {}
    s3 = MARGIN * D.revenue7_27.values + MARGIN * D.new_7_27_credit_pred365.values
    for nm, s in (("i", D.units7_27.values), ("ii", D.val365_7_27.values), ("iii", s3),
                  ("margin", D.revenue7_27.values)):
        for key, mask in (("all", sel), ("observed", chk)):
            T = top_sets(s, g, mask)
            out[f"{nm}_{key}"] = metrics(T, D.units28.values, D.revenue28.values, D.val365_28.values, D.new28.values,
                                         D.new28_credit_pred365.values, D.valF182_28.values,
                                         D.new28_credit_F182.values, D.n6_28.values)
    # ex post: the C109 sets on weeks 2-8 (perfect foresight of the outcome)
    ex = {}
    for nm, s in (("i", D.units7.values), ("ii", D.val365_7.values)):
        T = top_sets(s, g, sel)
        ex[nm] = metrics(T, D.units7.values, D.revenue7.values, D.val365_7.values, D.new7.values,
                         D.new7_credit_pred365.values)
    res["decision"], res["expost"] = out, ex
    json.dump(res, open(os.path.join(store, "money.json"), "w"), indent=1)
    for k, a, b in (("decision", out["i_all"], out["ii_all"]), ("decision iii", out["i_all"], out["iii_all"]),
                    ("decision margin", out["i_all"], out["margin_all"]), ("expost", ex["i"], ex["ii"])):
        print(f"{data} {k}: units {a['units']:.0f} -> {b['units']:.0f}; margin {a['margin']:.2f} -> {b['margin']:.2f}; "
              f"buyer value per unit {a['value_per_unit']:.3f} -> {b['value_per_unit']:.3f}; new customers "
              f"{a['new']:.0f} -> {b['new']:.0f}, their margin {a['new_margin']:.2f} -> {b['new_margin']:.2f}; "
              f"incremental {a['incremental']:.2f} -> {b['incremental']:.2f} (data units, {months:.1f} months)")
    for nm in ("ii", "iii"):
        a, b = out["i_observed"], out[f"{nm}_observed"]
        print(f"{data} realised (launches to {cp.date(last_launch(meta, H6))}), (i) -> ({nm}): value per unit (6 m) "
              f"{a['real_value_per_unit_182']:.3f} -> {b['real_value_per_unit_182']:.3f}; incremental "
              f"{a['real_incremental']:.2f} -> {b['real_incremental']:.2f}")


def money_report(out_md):
    """C110 across the five replicas and full H&M scaled to the replica."""
    R = {}
    for d in ("villoid", "villoid_s1", "villoid_s2", "villoid_s3", "villoid_s4", "hm"):
        f = os.path.join(HERE, ".cache", "prodcust", d, "money.json")
        if os.path.exists(f):
            R[d] = json.load(open(f))
    v = R["villoid"]
    yr = v["yr"]
    k = NOK_PER_UNIT * yr

    def delta(x, kind="decision", a="i_all", b="ii_all", f="incremental"):
        return x[kind][b][f] - x[kind][a][f]

    say("# C110: what customer value adds to reorders (Villoid replica)")
    say()
    say("**Set-up.** A buyer reorders the top 10% of launches in each department x 13-week group (the early-winner "
        "case's winner rule), choosing by (i) weeks 2-4 units or (ii) weeks 2-4 units x the predicted 12-month value "
        "of their buyers, at day 28. Stated assumptions: the reorder is what lets the launch keep selling, so it "
        "brings the launch's actual weeks 5-8 sales, to the same buyers; the value it adds is the gross margin on "
        "those units (50%) plus the 12-month forward margin of the new customers it acquires (credited by the launch's "
        "share of their first basket); returning buyers' value is reached, not created. Scale C70 (the parent's "
        f"C63): 1 data unit = {NOK_PER_UNIT:,.0f} NOK = EUR {EUR_PER_UNIT:.0f}. Launches 2019-06-01 .. 2020-07-28 "
        f"({v['months']:.1f} months), scaled to a year.")
    say()
    RULES = [("i", "(i) weeks 2-4 units"), ("ii", "(ii) units x buyers' 12-month value"),
             ("iii", "(iii) margin + new-customer value"), ("margin", "for reference: margin alone")]
    say("**Sample 0 (the replica used so far), per year:**")
    say()
    say("| reorder rule (day 28) | weeks 5-8 units | buyers' 12-month value per unit, NOK | new customers acquired | "
        "gross margin, NOK | new customers' 12-month margin, NOK | incremental value, NOK | vs (i) |")
    say("|---|---|---|---|---|---|---|---|")
    a0 = v["decision"]["i_all"]
    for key, nm in RULES:
        b = v["decision"][f"{key}_all"]
        say(f"| {nm} | {b['units'] * yr:,.0f} | {b['value_per_unit'] * NOK_PER_UNIT:,.0f} | {b['new'] * yr:,.0f} | "
            f"{b['margin'] * k:,.0f} | {b['new_margin'] * k:,.0f} | {b['incremental'] * k:,.0f} | "
            f"{(b['incremental'] - a0['incremental']) * k:+,.0f} ({b['incremental'] / a0['incremental'] - 1:+.1%}) |")
    say()
    say("**Five samples** (C104 replicas), change against (i) in NOK a year, mean (min - max):")
    say()
    say("| rule | incremental value | the same with the new customers' realised value (launches to Jan 2020) | "
        "buyers' value per unit | weeks 5-8 units |")
    say("|---|---|---|---|---|")
    summ = {}
    samples = [d for d in ("villoid", "villoid_s1", "villoid_s2", "villoid_s3", "villoid_s4") if d in R]
    for key, nm in RULES[1:]:
        inc = [delta(R[d], b=f"{key}_all") * k for d in samples]
        rinc = [(R[d]["decision"][f"{key}_observed"]["real_incremental"] -
                 R[d]["decision"]["i_observed"]["real_incremental"]) * k for d in samples]
        vpu = [R[d]["decision"][f"{key}_all"]["value_per_unit"] / R[d]["decision"]["i_all"]["value_per_unit"] - 1
               for d in samples]
        un = [R[d]["decision"][f"{key}_all"]["units"] / R[d]["decision"]["i_all"]["units"] - 1 for d in samples]
        summ[key] = {"incremental_nok": inc, "realised_incremental_nok": rinc, "value_per_unit": vpu, "units": un}
        say(f"| {nm} | {np.mean(inc):+,.0f} ({min(inc):+,.0f} to {max(inc):+,.0f}) | {np.mean(rinc):+,.0f} "
            f"({min(rinc):+,.0f} to {max(rinc):+,.0f}) | {np.mean(vpu):+.1%} ({min(vpu):+.1%} to {max(vpu):+.1%}) | "
            f"{np.mean(un):+.1%} ({min(un):+.1%} to {max(un):+.1%}) |")
    say()
    i_inc = [R[d]["decision"]["i_all"]["incremental"] * k for d in samples]
    say(f"For scale: (i)'s reorders carry {np.mean(i_inc):,.0f} NOK a year of incremental value (EUR "
        f"{np.mean(i_inc) / NOK_PER_UNIT * EUR_PER_UNIT:,.0f}) across the five samples.")
    say()
    ea, eb = v["expost"]["i"], v["expost"]["ii"]
    say(f"**Perfect foresight** (the C109 sets on actual weeks 2-8, sample 0): (ii)'s buyers are worth "
        f"{eb['value_per_unit'] / ea['value_per_unit'] - 1:.0%} more per unit, but its launches sell "
        f"{1 - eb['units'] / ea['units']:.0%} fewer units and bring {1 - eb['new'] / ea['new']:.0%} fewer new "
        f"customers; incremental value {(eb['incremental'] - ea['incremental']) * k:+,.0f} NOK a year. At Villoid's "
        "size the top by buyer value is single-unit launches bought by one valuable customer.")
    say()
    if "hm" in R:
        h = R["hm"]
        sc = v["revenue_w08"] / h["revenue_w08"]
        ha = h["decision"]["i_all"]
        say(f"**Full H&M, the same rules** (no small-sample noise; money scaled to the replica's launch revenue, x "
            f"{sc:.4f}):")
        say()
        say("| rule | buyers' value per unit | weeks 5-8 units | new customers | incremental value | "
            "at Villoid's size, NOK a year | realised check |")
        say("|---|---|---|---|---|---|---|")
        for key, nm in RULES[1:]:
            hb = h["decision"][f"{key}_all"]
            ro = h["decision"][f"{key}_observed"]["real_incremental"] / h["decision"]["i_observed"]["real_incremental"] - 1
            say(f"| {nm} | {hb['value_per_unit'] / ha['value_per_unit'] - 1:+.1%} | {hb['units'] / ha['units'] - 1:+.1%}"
                f" | {hb['new'] / ha['new'] - 1:+.1%} | {hb['incremental'] / ha['incremental'] - 1:+.1%} | "
                f"{(hb['incremental'] - ha['incremental']) * k * sc:+,.0f} | {ro:+.1%} |")
        say()
    json.dump(summ, open(os.path.join(HERE, ".cache", "prodcust", "money_summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(OUT) + "\n")
    json.dump({k2: R[k2] for k2 in R}, open(os.path.join(HERE, ".cache", "prodcust", "money_all.json"), "w"), indent=1)
    print(f"wrote {out_md}")


def levels(store):
    """Realised 6-month forward value by 28-day purchase block, new and returning customers (diagnostic)."""
    z = dict(np.load(os.path.join(store, "events.npz")))
    d = z["day"].astype(np.int32)
    out = []
    for s in range(L0, int(d.max()) - H6, BLOCK):
        m = (d >= s) & (d < s + BLOCK)
        nw, rt = m & z["is_new"], m & ~z["is_new"]
        row = {"from": cp.date(s), "new_n": int(nw.sum()), "new_F182": float(z["F182"][nw].mean()),
               "ret_n": int(rt.sum()), "ret_F182": float(z["F182"][rt].mean()),
               "new_basket": float(z["spend"][nw].mean()), "ret_basket": float(z["spend"][rt].mean())}
        out.append(row)
        print(f"{row['from']}: new {row['new_n']:>7,} F182 {row['new_F182']:.4f} basket {row['new_basket']:.4f} | "
              f"returning {row['ret_n']:>8,} F182 {row['ret_F182']:.4f} basket {row['ret_basket']:.4f}")
    json.dump(out, open(os.path.join(store, "levels.json"), "w"), indent=1)


def case():
    """Aggregates for the case pages: case_data.json key c108_c110 (no customer ids, no article ids)."""
    base = os.path.join(HERE, ".cache", "prodcust")
    rep = json.load(open(os.path.join(base, "hm", "report.json")))
    summ = json.load(open(os.path.join(base, "money_summary.json")))
    allm = json.load(open(os.path.join(base, "money_all.json")))
    keep = ("picks", "units", "margin", "value_per_unit", "new", "new_margin", "incremental", "real_incremental")
    m = {d: {"yr": x["yr"], "revenue_w08": x["revenue_w08"],
             "decision": {k: {f: v for f, v in s.items() if f in keep} for k, s in x["decision"].items()},
             "expost": {k: {f: v for f, v in s.items() if f in keep} for k, s in x["expost"].items()}}
         for d, x in allm.items()}
    f = os.path.join(HERE, "case_data.json")
    cd = json.load(open(f))
    cd["c108_c110"] = {"c108": rep["c108"], "c108_tables": rep["c108_tables"],
                       "c108_product_types": rep["c108_product_types"], "c109": rep["c109"],
                       "c109_composition": rep["c109_composition"], "c109_product_types": rep["c109_product_types"],
                       "c110_summary_nok_per_year": summ, "c110_by_sample": m,
                       "scale": {"nok_per_unit": NOK_PER_UNIT, "eur_per_unit": EUR_PER_UNIT, "margin": MARGIN}}
    json.dump(cd, open(f, "w"), indent=1)
    print(f"case_data.json: c108_c110 saved ({len(json.dumps(cd['c108_c110'])):,} chars)")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["events", "score", "launches", "report", "money", "levels", "money_report", "case"])
    a.add_argument("--data", default="hm")
    a.add_argument("--blocks", nargs="*", type=int, default=None)
    a.add_argument("--out", default=os.path.join(HERE, "analysis_product_customer.md"))
    x = a.parse_args()
    cp._watchdog(585)
    store = setup(x.data)
    if x.cmd == "events":
        events(store)
    elif x.cmd == "score":
        nb = (cp.day("2020-09-22") - B0) // BLOCK + 1
        score(store, x.blocks if x.blocks is not None else list(range(nb)))
    elif x.cmd == "launches":
        launches(store)
    elif x.cmd == "report":
        report(store, x.out)
    elif x.cmd == "levels":
        levels(store)
    elif x.cmd == "money_report":
        money_report(os.path.join(HERE, "analysis_product_customer_villoid.md"))
    elif x.cmd == "case":
        case()
    else:
        money(store, x.data)


if __name__ == "__main__":
    main()
