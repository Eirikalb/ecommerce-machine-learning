"""C50: the value of a new customer from the first order, for value-based ad bidding.

New customer: first purchase in the data on day d >= 2018-12-20 (a 91-day burn-in after the data start, so most
existing customers have shown up first). Features at d, from data up to and including day d (the first basket is
the conversion the bid pays for):
  first basket : items, spend, mean / max price, markdown share (price < 0.9 x the article's max price in the
                 365 days before the 28-day block), departments, product groups, ladies / men / kids / divided /
                 sport shares, online
  customer     : age, FN / Active / club / newsletter (customers.parquet is a Sep-2020 snapshot: caveat)
  neighbours   : postal-code size; excess log value of earlier new customers at the same code (training cohorts,
                 out of fold for training rows; placeholder code hidden)
  products     : excess log value of earlier new customers whose first basket held the same product (same way)
  acquisition  : weekday, units sold on day d vs the median of the 28 days before (promotion days), the market's
                 online share in those 28 days
Targets: spend in [d, d + H) including the first basket, H = 182 (6 months) and 365 (12 months).
Time-respecting rolling test: the test cohort is acquired in [A, A + 28); the model trains on cohorts acquired in
[2018-12-20, A - 182), whose 6-month outcome ended before A. No 12-month outcome ends before a cohort whose own 12
months are in the data, so the 12-month test uses the 6-month-trained model and scores the ranking only.
Scores: Spearman, the share of actual value in the predicted top 10% (oracle), and the value bought per krone of
ad spend vs flat bidding: with bids proportional to predicted value, sum(v_hat V) / (sum(v_hat) mean(V)); with bids
only for the predicted top half, mean(V | top half) / mean(V). Baselines: first-basket spend, neighbours' value.

usage: newcust.py [--windows A ...] [--out analysis_newcust.md]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import lightgbm as lgb
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

BURN = cp.day("2018-12-20")
TESTS = {"2019-07-02": [365], "2019-08-27": [182, 365], "2019-10-22": [182], "2019-12-17": [182],
         "2020-02-11": [182]}
H_TRAIN = 182
TE_M = 20.0
SNAPSHOT = False             # include FN / Active / club / newsletter (snapshot from Sep 2020; age always in)
EXTRA = False                # C54: repeat-value TEs, article age at purchase, household activity at the postal code
STORE = os.path.join(HERE, ".cache", "newcust")
CUR_STORE = [STORE]
OUT = []


def pooled(store, H):
    """Metrics over all test cohorts of a horizon together (small cohorts at Villoid scale)."""
    zs = [np.load(os.path.join(store, f"{A}.npz")) for A in TESTS
          if os.path.exists(os.path.join(store, f"{A}.npz")) and f"V{H}" in np.load(os.path.join(store, f"{A}.npz"))]
    if not zs:
        return None
    c = {k: np.concatenate([z[k] for z in zs]) for k in ("s_log", "s_mon", "s_fb", "s_rep", "first", f"V{H}")}
    V = c[f"V{H}"]
    R = np.maximum(V - c["first"], 0)
    return {"n": len(V), "sp_model": float(spearmanr(c["s_log"], V).statistic),
            "sp_first": float(spearmanr(c["first"], V).statistic),
            "lift_model": lift_prop(V, c["s_mon"]), "lift_first": lift_prop(V, c["s_fb"]), "lift_oracle": lift_prop(V, V),
            "dim_model": lift_prop_dim(V, c["s_mon"]), "dim_first": lift_prop_dim(V, c["s_fb"]),
            "top20_model": lift_top(V, c["s_mon"], 0.2), "top20_first": lift_top(V, c["s_fb"], 0.2),
            "rsp_model": float(spearmanr(c["s_rep"], R).statistic), "rsp_first": float(spearmanr(c["first"], R).statistic),
            "first_share": float(c["first"].sum() / V.sum())}


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


class Data:
    def __init__(self):
        t0 = time.time()
        self.tx = tx = cp._load("full")
        cust = cp._customers("full")
        n = max(int(tx.cid.max()), int(cust.cid.max())) + 1      # the replica holds a subset of the customers
        first = np.full(n, 1 << 20, np.int32)
        for a in range(0, len(tx), 4_000_000):
            np.minimum.at(first, tx.cid[a:a + 4_000_000], tx.day[a:a + 4_000_000].astype(np.int32))
        self.first = first
        rows = np.nonzero((first[tx.cid] == tx.day) & (first[tx.cid] >= BURN))[0]   # first-basket rows
        self.b_cid, self.b_day = tx.cid[rows], tx.day[rows].astype(np.int32)
        self.b_price, self.b_ch = tx.price[rows].astype(np.float64), tx.ch[rows]
        art = cp._articles().sort_values("article_id")
        aid = art.article_id.values.astype(np.int64)
        ai = np.searchsorted(aid, tx.art[rows])
        self.b_ai = ai
        codes = {c: art[c].astype("category").cat.codes.values for c in
                 ("department_no", "product_group_name", "index_group_name", "product_code")}
        self.b_dept, self.b_pg = codes["department_no"][ai], codes["product_group_name"][ai]
        self.b_prod = codes["product_code"][ai].astype(np.int64)
        self.n_prod = int(codes["product_code"].max()) + 1
        self.n_dept, self.n_pg = int(codes["department_no"].max()) + 1, int(codes["product_group_name"].max()) + 1
        names = list(art.index_group_name.astype("category").cat.categories)
        self.b_ig, self.ig_names = codes["index_group_name"][ai], names
        # markdown: price vs the article's max price in the 365 days before the row's 28-day block
        rel = np.ones(len(rows))
        blk = (self.b_day - BURN) // 28
        for b in np.unique(blk):
            s = BURN + 28 * int(b)
            w = tx.between(max(0, s - 365), s)
            ref = np.zeros(len(aid), np.float32)
            for a in range(0, len(w), 4_000_000):
                np.maximum.at(ref, np.searchsorted(aid, w.art[a:a + 4_000_000]), w.price[a:a + 4_000_000])
            m = blk == b
            r = ref[ai[m]]
            rel[m] = np.where(r > 0, self.b_price[m] / np.maximum(r, 1e-9), 1.0)
        self.b_rel = rel
        if EXTRA:                          # article age at purchase: days since the article's first sale
            fa = np.full(len(aid), 1 << 20, np.int32)
            for a in range(0, len(tx), 4_000_000):
                np.minimum.at(fa, np.searchsorted(aid, tx.art[a:a + 4_000_000]),
                              tx.day[a:a + 4_000_000].astype(np.int32))
            self.b_age = (self.b_day - fa[ai]).astype(np.float64)
        # market by day
        self.vol = np.bincount(tx.day, minlength=int(tx.day.max()) + 1).astype(np.float64)
        self.vol_on = np.bincount(tx.day, weights=(tx.ch == 2).astype(np.float64), minlength=len(self.vol))
        self.age = np.full(n, np.nan)
        self.age[cust.cid.values] = cust.age.values
        self.attr = {}
        for c in ("FN", "Active"):
            a = np.full(n, np.nan)
            a[cust.cid.values] = cust[c].values
            self.attr[c] = a
        for c in ("club_member_status", "fashion_news_frequency"):
            a = np.full(n, -1.0)
            a[cust.cid.values] = cust[c].cat.codes.values
            self.attr[c] = a
        pc = np.full(n, -1, np.int64)
        pc[cust.cid.values] = cust.postal_code.cat.codes.values
        self.pc = pc
        seen = pc[np.unique(tx.cid)]                       # only customers in this data (the replica's own)
        self.pc_size = np.bincount(seen[seen >= 0], minlength=int(pc.max()) + 1).astype(np.float64)
        self.ph = int(np.argmax(self.pc_size))
        print(f"data ready: {len(np.unique(self.b_cid))} new customers since {cp.date(BURN)}, "
              f"{time.time() - t0:.0f}s", flush=True)

    def cohort(self, lo, hi):
        """Sorted cids of new customers acquired in [lo, hi)."""
        f = self.first
        return np.nonzero((f >= max(lo, BURN)) & (f < hi))[0].astype(np.int64)

    def value(self, ids, H):
        tx, f = self.tx, self.first
        d = f[ids].astype(np.int64)
        w = tx.between(int(d.min()), int(d.max()) + H)
        pos = np.full(len(f), -1, np.int64)
        pos[ids] = np.arange(len(ids))
        p = pos[w.cid]
        k = p >= 0
        p, dy, pr = p[k], w.day[k].astype(np.int64), w.price[k].astype(np.float64)
        k2 = dy < d[p] + H
        tot = np.bincount(p[k2], weights=pr[k2], minlength=len(ids))
        rep = np.bincount(p[k2 & (dy > d[p])], minlength=len(ids)) > 0
        return tot, rep

    def feats(self, ids):
        f = self.first
        pos = np.full(len(f), -1, np.int64)
        pos[ids] = np.arange(len(ids))
        p = pos[self.b_cid]
        k = p >= 0
        p = p[k]
        m = len(ids)
        price, rel, ch = self.b_price[k], self.b_rel[k], self.b_ch[k]
        items = np.bincount(p, minlength=m).astype(np.float64)
        spend = np.bincount(p, weights=price, minlength=m)
        mx = np.zeros(m)
        np.maximum.at(mx, p, price)
        cols = {"items": items, "spend": spend * 100, "mean_price": spend / np.maximum(items, 1) * 100,
                "max_price": mx * 100,
                "markdown_share": np.bincount(p, weights=(rel < 0.9).astype(np.float64), minlength=m) / items,
                "rel_price": np.bincount(p, weights=rel, minlength=m) / items,
                "online": np.bincount(p, weights=(ch == 2).astype(np.float64), minlength=m) / items}
        for key, arr, nc in (("n_depts", self.b_dept[k], self.n_dept), ("n_pgroups", self.b_pg[k], self.n_pg)):
            cols[key] = np.bincount(np.unique(p * nc + arr) // nc, minlength=m).astype(np.float64)
        ig = self.b_ig[k]
        for j, nm in enumerate(self.ig_names):
            cols["share_" + nm.lower().replace(" ", "_").replace("/", "_")] = \
                np.bincount(p, weights=(ig == j).astype(np.float64), minlength=m) / items
        d = f[ids].astype(np.int64)
        med = np.array([np.median(self.vol[max(0, x - 28):x]) for x in range(len(self.vol))])
        on28 = np.array([self.vol_on[max(0, x - 28):x].sum() / max(self.vol[max(0, x - 28):x].sum(), 1)
                         for x in range(len(self.vol))])
        cols["weekday"] = ((d + 3) % 7).astype(np.float64)
        cols["day_vol_ratio"] = self.vol[d] / np.maximum(med[d], 1)
        cols["mkt_online_28"] = on28[d]
        cols["age"] = self.age[ids]
        if SNAPSHOT:                       # Sep-2020 snapshot flags: for new customers they can encode the future
            for c, a in self.attr.items():
                cols[c] = a[ids]
        pc = self.pc[ids]
        if EXTRA:
            ag = self.b_age[k]
            cols["art_age_mean"] = np.bincount(p, weights=ag, minlength=m) / items
            cols["new_arrival_share"] = np.bincount(p, weights=(ag <= 14).astype(np.float64), minlength=m) / items
            hh = np.full(m, np.nan)
            blk = (d - BURN) // 28
            for b in np.unique(blk):
                cnt = self._household(int(b))
                sel = blk == b
                q = pc[sel]
                hh[sel] = np.where((q >= 0) & (q != self.ph), cnt[np.maximum(q, 0)], np.nan)
            cols["household_active"] = hh
        cols["pc_size"] = np.where(pc >= 0, self.pc_size[np.maximum(pc, 0)], np.nan)
        cols["pc_size"] = np.where(pc == self.ph, np.nanmedian(self.pc_size), cols["pc_size"])
        names = list(cols)
        return names, np.column_stack([np.asarray(cols[c], np.float64) for c in names]).astype(np.float32), p, k

    def _household(self, b):
        """Customers active in the 180 days before block b's start, per postal code (cached)."""
        if not hasattr(self, "_hh"):
            self._hh = {}
        if b not in self._hh:
            s = BURN + 28 * b
            act = np.unique(self.tx.between(max(0, s - 180), s).cid)
            q = self.pc[act]
            self._hh[b] = np.bincount(q[q >= 0], minlength=int(self.pc.max()) + 1).astype(np.float64)
        return self._hh[b]

    def te(self, ids_tr, e_tr, ids_te):
        """Out-of-fold (training) and full (test) excess log value by postal code and by first-basket product."""
        fold = ids_tr % 5
        out = {}
        pc_tr, pc_te = self.pc[ids_tr], self.pc[ids_te]
        npc = int(self.pc.max()) + 2
        k_tr = np.where(pc_tr >= 0, pc_tr, npc - 1)
        k_te = np.where(pc_te >= 0, pc_te, npc - 1)
        S, C = np.bincount(k_tr, weights=e_tr, minlength=npc), np.bincount(k_tr, minlength=npc).astype(np.float64)
        tr = np.empty(len(ids_tr))
        for fo in range(5):
            m = fold == fo
            Sf = S - np.bincount(k_tr[m], weights=e_tr[m], minlength=npc)
            Cf = C - np.bincount(k_tr[m], minlength=npc)
            tr[m] = (Sf / (Cf + TE_M))[k_tr[m]]
        te = (S / (C + TE_M))[k_te]
        tr[pc_tr == self.ph] = 0.0
        te[pc_te == self.ph] = 0.0
        out["pc_value_te"] = (tr, te)
        # products in the first basket
        res = []
        for ids, is_tr in ((ids_tr, True), (ids_te, False)):
            pos = np.full(len(self.first), -1, np.int64)
            pos[ids] = np.arange(len(ids))
            p = pos[self.b_cid]
            k = p >= 0
            res.append((p[k], self.b_prod[k]))
        (p_tr, pr_tr), (p_te, pr_te) = res
        ew = e_tr[p_tr]
        S = np.bincount(pr_tr, weights=ew, minlength=self.n_prod)
        C = np.bincount(pr_tr, minlength=self.n_prod).astype(np.float64)
        v_tr = np.empty(len(p_tr))
        fr = fold[p_tr]
        for fo in range(5):
            m = fr == fo
            Sf = S - np.bincount(pr_tr[m], weights=ew[m], minlength=self.n_prod)
            Cf = C - np.bincount(pr_tr[m], minlength=self.n_prod)
            v_tr[m] = (Sf / (Cf + TE_M))[pr_tr[m]]
        v_te = (S / (C + TE_M))[pr_te]
        cnt_tr = np.maximum(np.bincount(p_tr, minlength=len(ids_tr)), 1)
        cnt_te = np.maximum(np.bincount(p_te, minlength=len(ids_te)), 1)
        out["prod_value_te"] = (np.bincount(p_tr, weights=v_tr, minlength=len(ids_tr)) / cnt_tr,
                                np.bincount(p_te, weights=v_te, minlength=len(ids_te)) / cnt_te)
        return out


def top_share(V, s, q=0.10):
    k = int(np.ceil(q * len(V)))
    return float(V[np.argsort(-s, kind="mergesort")[:k]].sum() / V.sum())


def lift_prop(V, s):
    s = np.maximum(s, 0)
    return float((s * V).sum() / (s.sum() * V.mean()))


def lift_prop_dim(V, s, g=0.5):
    """Bids ∝ s with diminishing returns: acquisitions of a customer type grow with spend^g (same total spend)."""
    s = np.maximum(s, 1e-12)
    return float(((s / s.mean()) ** g * V).sum() / V.sum())


def lift_top(V, s, q=0.5):
    k = int(np.ceil(q * len(V)))
    return float(V[np.argsort(-s, kind="mergesort")[:k]].mean() / V.mean())


def run_window(D, A_date, horizons, seed=0):
    A = cp.day(A_date)
    t1 = time.time()
    ids_te = D.cohort(A, A + 28)
    ids_tr = D.cohort(BURN, A - H_TRAIN)
    y_tr, _ = D.value(ids_tr, H_TRAIN)
    ly = np.log1p(y_tr * 100)
    e_tr = ly - ly.mean()
    names, X_tr, _, _ = D.feats(ids_tr)
    _, X_te, _, _ = D.feats(ids_te)
    te = D.te(ids_tr, e_tr, ids_te)
    if EXTRA:                                                        # C54: the same encodings on repeat value
        f_tr = X_tr[:, names.index("spend")].astype(np.float64) / 100
        lr = np.log1p(np.maximum(y_tr - f_tr, 0) * 100)
        te.update({k.replace("_value_", "_repeat_"): v for k, v in D.te(ids_tr, lr - lr.mean(), ids_te).items()})
    for k, (a, b) in te.items():
        X_tr = np.hstack([X_tr, a[:, None].astype(np.float32)])
        X_te = np.hstack([X_te, b[:, None].astype(np.float32)])
        names = names + [k]
    base = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, num_threads=cp.NUM_THREADS, seed=seed, verbose=-1, deterministic=True,
                force_row_wise=True)
    j = names.index("spend")
    first_tr = X_tr[:, j].astype(np.float64) / 100
    rep_tr = np.maximum(y_tr - first_tr, 0)
    tw = {**base, "objective": "tweedie", "tweedie_variance_power": 1.5}
    reg = lgb.train({**base, "objective": "regression"}, lgb.Dataset(X_tr, ly, feature_name=names), 400)
    mon = lgb.train(tw, lgb.Dataset(X_tr, y_tr * 100, feature_name=names), 300)
    mon_fb = lgb.train(tw, lgb.Dataset(X_tr[:, [j]], y_tr * 100, feature_name=["spend"]), 300)   # E[V | 1st order]
    reg_rep = lgb.train({**base, "objective": "regression"},
                        lgb.Dataset(X_tr, np.log1p(rep_tr * 100), feature_name=names), 400)
    s_log, s_mon = reg.predict(X_te), mon.predict(X_te) / 100
    s_fb, s_rep = mon_fb.predict(X_te[:, [j]]) / 100, reg_rep.predict(X_te)
    imp = sorted(zip(names, reg.feature_importance("gain")), key=lambda z: -z[1])
    imp_rep = sorted(zip(names, reg_rep.feature_importance("gain")), key=lambda z: -z[1])
    first_spend = X_te[:, j].astype(np.float64) / 100
    pc_te = X_te[:, names.index("pc_value_te")].astype(np.float64)
    res = {"window": A_date, "n_test": int(len(ids_te)), "n_train": int(len(ids_tr)),
           "train_from": cp.date(BURN), "train_to": cp.date(A - H_TRAIN - 1), "snapshot": SNAPSHOT,
           "importance": [(k, float(v)) for k, v in imp[:12]],
           "importance_repeat": [(k, float(v)) for k, v in imp_rep[:12]], "wall_s": 0.0, "h": {}}
    arrays = {"s_log": s_log, "s_mon": s_mon, "s_fb": s_fb, "s_rep": s_rep, "first": first_spend}
    for H in horizons:
        arrays[f"V{H}"] = D.value(ids_te, H)[0]
    np.savez(os.path.join(CUR_STORE[0], f"{A_date}.npz"), **arrays)    # for pooled metrics over cohorts
    for H in horizons:
        V, rep = D.value(ids_te, H)
        R = np.maximum(V - first_spend, 0)                           # repeat value: after the first order
        r = {"repeat": float(rep.mean()), "mean_value": float(V.mean()),
             "first_share": float(first_spend.sum() / V.sum()),
             "money_ratio": float(s_mon.sum() / V.sum()) if H == H_TRAIN else float("nan")}
        for nm, s in (("model", s_log), ("first_basket", first_spend), ("neighbours", pc_te)):
            r[f"sp_{nm}"] = float(spearmanr(s, V).statistic)
            r[f"top10_{nm}"] = top_share(V, s)
        r["top10_oracle"] = top_share(V, V)
        for nm, s in (("model", s_mon), ("first_basket", s_fb), ("oracle", V)):
            r[f"lift_prop_{nm}"] = lift_prop(V, s)
            r[f"lift_dim_{nm}"] = lift_prop_dim(V, s)
            r[f"lift_top50_{nm}"] = lift_top(V, s)
            r[f"lift_top20_{nm}"] = lift_top(V, s, 0.2)
        for nm, s in (("model", s_rep), ("first_basket", first_spend)):
            r[f"rsp_{nm}"] = float(spearmanr(s, R).statistic)
            r[f"rtop10_{nm}"] = top_share(R, s)
            r[f"rtop50_{nm}"] = lift_top(R, s)
        r["rtop10_oracle"] = top_share(R, R)
        res["h"][str(H)] = r
        say(f"  {A_date} H={H}: test {len(ids_te)} (train {len(ids_tr)}), repeat buyers {r['repeat']:.3f}, first "
            f"basket {r['first_share']:.0%} of value | total: Spearman model {r['sp_model']:.3f} first "
            f"{r['sp_first_basket']:.3f}; top10 {r['top10_model']:.3f} / {r['top10_first_basket']:.3f} / oracle "
            f"{r['top10_oracle']:.3f}; per krone, bids ∝ E[V]: model {r['lift_prop_model']:.2f}x first-order model "
            f"{r['lift_prop_first_basket']:.2f}x oracle {r['lift_prop_oracle']:.2f}x; top half {r['lift_top50_model']:.2f}"
            f"x / {r['lift_top50_first_basket']:.2f}x | repeat value: Spearman {r['rsp_model']:.3f} / "
            f"{r['rsp_first_basket']:.3f}, top10 {r['rtop10_model']:.3f} / {r['rtop10_first_basket']:.3f} / "
            f"{r['rtop10_oracle']:.3f}")
    res["wall_s"] = time.time() - t1
    return res


def profile(D):
    """Descriptive: 6-month repeat rate and value of new customers by first-order traits (cohorts 2019-01..2020-03)."""
    ids = D.cohort(cp.day("2019-01-01"), cp.day("2020-03-25"))
    V, rep = D.value(ids, 182)
    names, X, _, _ = D.feats(ids)
    col = lambda k: X[:, names.index(k)].astype(np.float64)                   # noqa: E731
    first = col("spend") / 100
    R = np.maximum(V - first, 0)
    q = np.quantile(first, [0.25, 0.5, 0.75])
    kids = [k for k in names if k.startswith("share_baby")]
    groups = [("all new customers", np.ones(len(ids), bool)),
              ("first order online", col("online") >= 0.5), ("first order in store", col("online") < 0.5),
              ("all items on markdown", col("markdown_share") == 1), ("no item on markdown", col("markdown_share") == 0),
              ("kids' items in the first order", col(kids[0]) > 0) if kids else ("-", np.zeros(len(ids), bool)),
              ("first order: 1 item", col("items") == 1), ("first order: 5+ items", col("items") >= 5),
              ("first-order spend: bottom quarter", first <= q[0]), ("first-order spend: top quarter", first > q[2]),
              ("age < 25", col("age") < 25), ("age 25-39", (col("age") >= 25) & (col("age") < 40)),
              ("age 40+", col("age") >= 40),
              ("acquired on a peak day (2x the median day)", col("day_vol_ratio") >= 2)]
    if "household_active" in names:
        hh = col("household_active")
        groups += [("no other active customer at the postal code", hh == 0),
                   ("1-2 other active customers at the postal code", (hh >= 1) & (hh <= 2)),
                   ("3+ other active customers at the postal code", hh >= 3)]
    L = ["## Who becomes a valuable customer (descriptive, cohorts Jan 2019 – Mar 2020, 6 months)\n",
         "| first order | share of new customers | buys again in 6 months | 6-month value (index) | repeat value (index) |",
         "|---|---|---|---|---|"]
    for lab, m in groups:
        if m.sum() == 0:
            continue
        L.append(f"| {lab} | {m.mean():.1%} | {rep[m].mean():.1%} | {V[m].mean() / V.mean():.2f} | "
                 f"{R[m].mean() / R.mean():.2f} |")
    return L


def second(D):
    """C55: timing of the second purchase for new customers (cohorts 2019-01 .. 2020-03, followed 182 days)."""
    ids = D.cohort(cp.day("2019-01-01"), cp.day("2020-03-25"))
    f = D.first[ids].astype(np.int64)
    tx = D.tx
    nxt = np.full(len(ids), 1 << 20, np.int64)
    pos = np.full(len(D.first), -1, np.int64)
    pos[ids] = np.arange(len(ids))
    w = tx.between(int(f.min()) + 1, int(f.max()) + 183)
    p = pos[w.cid]
    k = p >= 0
    p, dy = p[k], w.day[k].astype(np.int64)
    later = (dy > f[p]) & (dy <= f[p] + 182)
    np.minimum.at(nxt, p[later], dy[later])
    gap = np.where(nxt < (1 << 20), nxt - f, 10_000)
    names, X, _, _ = D.feats(ids)
    col = lambda c: X[:, names.index(c)].astype(np.float64)                    # noqa: E731
    groups = [("all new customers", np.ones(len(ids), bool)), ("first order online", col("online") >= 0.5),
              ("first order in store", col("online") < 0.5), ("all items on markdown", col("markdown_share") == 1),
              ("first order 5+ items", col("items") >= 5), ("first order 1 item", col("items") == 1)]
    days = [7, 14, 28, 56, 91, 182]
    L = ["## C55. When do new customers buy a second time? (cohorts Jan 2019 – Mar 2020)\n",
         "| first order | " + " | ".join(f"2nd purchase by day {d}" for d in days) + " | median days to the 2nd "
         "purchase (among those within 182) |", "|---|" + "---|" * (len(days) + 1)]
    for lab, m in groups:
        g = gap[m]
        L.append(f"| {lab} | " + " | ".join(f"{(g <= d).mean():.1%}" for d in days) +
                 f" | {np.median(g[g <= 182]):.0f} |")
    L += ["", "Chance of a second purchase in the next 56 days for a new customer who has not bought again by day d:\n",
          "| day d | " + " | ".join(lab for lab, _ in groups) + " |", "|---|" + "---|" * len(groups)]
    for d in (14, 28, 42, 56, 84, 112):
        cells = []
        for _, m in groups:
            g = gap[m]
            still = g > d
            cells.append(f"{((g > d) & (g <= d + 56)).sum() / max(still.sum(), 1):.1%}" if d + 56 <= 182 else
                         f"{((g > d) & (g <= 182)).sum() / max(still.sum(), 1):.1%}*")
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    L.append("\n\\* the window is cut at day 182 (fewer than 56 days left).")
    return L


def _load(store):
    rows = []
    for A in TESTS:
        f = os.path.join(store, f"{A}.json")
        if os.path.exists(f):
            rows.append(json.load(open(f)))
    return rows


def report(out, prof=None):
    rows = _load(STORE + "_extra") or _load(STORE)                  # main: with the C54 features when run
    snap = {r["window"]: r for r in _load(STORE + "_snap")}
    extra = {r["window"]: r for r in _load(STORE)} if _load(STORE + "_extra") else {}   # then: without them
    L = ["# C50: the value of a new customer from the first order (value-based ad bidding)\n",
         "New customers: first purchase on or after 2018-12-20. Value = spend in the H days from the first purchase,"
         " first basket included; repeat value = the part after the first order. Models train on earlier cohorts' "
         "6-month value, using only outcomes that ended before the test cohort (28 days of acquisitions) was acquired."
         " Features: the first basket, age, postal-code neighbours, first-basket products (their buyers' total and "
         "repeat value), article age at purchase, active customers at the same postal code, acquisition day; the "
         "Sep-2020 snapshot flags (club, newsletter, FN, Active) are left out (see the sensitivity line, run without "
         "the C54 features).\n",
         "Value per krone of ad spend, relative to flat bidding (= 1.00): bids ∝ E[value] gives sum(E V) / "
         "(sum(E) mean(V)); 'top 20% / top half' = bid only for the customers predicted in the top 20% / half. The "
         "first-order model is E[value | first-basket spend] (what standard ROAS bidding on the order value knows).\n"]
    for H in ("182", "365"):
        rs = [r for r in rows if H in r["h"]]
        if not rs:
            continue
        mean = lambda k: np.mean([r["h"][H][k] for r in rs])                       # noqa: E731
        L += [f"## {'6' if H == '182' else '12'}-month value\n",
              "| cohort | new customers (trained on) | repeat buyers | first order's share of value | Spearman: model / "
              "first-order spend | top-10% capture: model / first order / oracle | per krone, bids ∝ E[V]: model / "
              "first-order model / oracle | top 20%: model / first order | top half: model / first order |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in rs + [None]:
            g = (lambda k: mean(k)) if r is None else (lambda k, r=r: r["h"][H][k])
            lab = "mean" if r is None else f"{r['window']} | {r['n_test']} ({r['n_train']})"
            L.append((f"| {lab} | " if r is not None else "| mean | | ") +
                     f"{g('repeat'):.1%} | {g('first_share'):.0%} | {g('sp_model'):.3f} / {g('sp_first_basket'):.3f} | "
                     f"{g('top10_model'):.1%} / {g('top10_first_basket'):.1%} / {g('top10_oracle'):.1%} | "
                     f"{g('lift_prop_model'):.2f}× / {g('lift_prop_first_basket'):.2f}× / {g('lift_prop_oracle'):.2f}× |"
                     f" {g('lift_top20_model'):.2f}× / {g('lift_top20_first_basket'):.2f}× | "
                     f"{g('lift_top50_model'):.2f}× / {g('lift_top50_first_basket'):.2f}× |")
        L += ["", f"Repeat value (after the first order), {'6' if H == '182' else '12'} months: Spearman model "
              f"{mean('rsp_model'):.3f} vs first-order spend {mean('rsp_first_basket'):.3f}; top-10% capture "
              f"{mean('rtop10_model'):.1%} vs {mean('rtop10_first_basket'):.1%} (oracle {mean('rtop10_oracle'):.1%}); "
              f"predicted top half holds {mean('rtop50_model'):.2f}× vs {mean('rtop50_first_basket'):.2f}× the average"
              f" repeat value. Neighbours' value alone: Spearman {mean('sp_neighbours'):.3f}.\n"]
        main_store = STORE + "_extra" if _load(STORE + "_extra") else STORE
        pl = pooled(main_store, H)
        if pl:
            L.append(f"Pooled over the {len(rs)} cohorts ({pl['n']:,} new customers): Spearman model {pl['sp_model']:.3f} / "
                     f"first-order spend {pl['sp_first']:.3f}; per krone, bids ∝ E[V] {pl['lift_model']:.2f}× / "
                     f"{pl['lift_first']:.2f}× (oracle {pl['lift_oracle']:.2f}×), with diminishing returns "
                     f"{pl['dim_model']:.2f}× / {pl['dim_first']:.2f}×; top 20% {pl['top20_model']:.2f}× / "
                     f"{pl['top20_first']:.2f}×; repeat Spearman {pl['rsp_model']:.3f} / {pl['rsp_first']:.3f}; first "
                     f"order {pl['first_share']:.0%} of value.\n")
        if rs and "lift_dim_model" in rs[0]["h"][H]:
            L.append(f"With diminishing returns (acquisitions of a customer type grow with spend^0.5), bids ∝ E[V] buy "
                     f"{mean('lift_dim_model'):.2f}× (model) / {mean('lift_dim_first_basket'):.2f}× (first-order "
                     f"model) / {mean('lift_dim_oracle'):.2f}× (perfect foresight) the value per krone of flat bids.\n")
        if H == "182":
            L.append("Money level (Tweedie, 6 months): sum predicted / actual " +
                     ", ".join(f"{r['window']} {r['h'][H]['money_ratio']:.2f}" for r in rs) + ".\n")
        ee = [extra[r["window"]]["h"][H] for r in rs if r["window"] in extra and H in extra[r["window"]]["h"]]
        if ee:
            L.append(f"Without the C54 features (repeat-value encodings, article age, household activity): Spearman "
                     f"{np.mean([s['sp_model'] for s in ee]):.3f}, repeat Spearman "
                     f"{np.mean([s['rsp_model'] for s in ee]):.3f}, per krone bids ∝ E[V] "
                     f"{np.mean([s['lift_prop_model'] for s in ee]):.2f}× (same cohorts).\n")
        ss = [snap[r["window"]]["h"][H] for r in rs if r["window"] in snap and H in snap[r["window"]]["h"]]
        if ss:
            L.append(f"Sensitivity, with the snapshot flags: Spearman {np.mean([s['sp_model'] for s in ss]):.3f}, "
                     f"repeat Spearman {np.mean([s['rsp_model'] for s in ss]):.3f}, per krone bids ∝ E[V] "
                     f"{np.mean([s['lift_prop_model'] for s in ss]):.2f}× (same cohorts).\n")
    pf = os.path.join(STORE, "profile.json")
    if prof is not None:
        json.dump(prof, open(pf, "w"))
    if os.path.exists(pf):
        L += json.load(open(pf)) + [""]
    if rows:
        L.append("## What drives a new customer's value (gain importance, last cohort)\n")
        L.append("Total value: " + ", ".join(k for k, _ in rows[-1]["importance"]) + ".\n")
        L.append("Repeat value: " + ", ".join(k for k, _ in rows[-1]["importance_repeat"]) + ".\n")
    text = "\n".join(L)
    print(text)
    if out:
        open(out, "w").write(text)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--windows", nargs="*", default=list(TESTS))
    a.add_argument("--out", default="")
    a.add_argument("--report-only", action="store_true")
    a.add_argument("--snapshot", action="store_true")
    a.add_argument("--profile", action="store_true")
    a.add_argument("--extra", action="store_true")
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    x = a.parse_args()
    global SNAPSHOT, EXTRA, STORE
    SNAPSHOT, EXTRA = x.snapshot, x.extra
    if x.data == "villoid":                # C61: the Villoid-scale replica (online only, 2% of customers)
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
        STORE = STORE + "_villoid"
    if x.profile:
        cp._watchdog(585)
        D = Data()
        report(x.out, profile(D) + [""] + second(D))
        return
    if not x.report_only:
        cp._watchdog(585)
        store = STORE + ("_snap" if SNAPSHOT else "") + ("_extra" if EXTRA else "")
        os.makedirs(store, exist_ok=True)
        CUR_STORE[0] = store
        D = Data()
        for A in x.windows:
            r = run_window(D, A, TESTS[A])
            json.dump(r, open(os.path.join(store, f"{A}.json"), "w"))
        print(f"peak {max(cp._PEAK[0], cp._rss_gb()):.2f} GB, {time.time() - cp._T0[0]:.0f}s", flush=True)
    report(x.out)


if __name__ == "__main__":
    main()
