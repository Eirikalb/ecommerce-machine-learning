"""C85: complete-the-look. Given the first item of an online basket, rank add-on candidates; score on later baskets.

Windows of 14 days starting at T. Everything a ranker uses comes from before T:
  co-purchase  baskets (customer x day, all channels on H&M) of the 365 days before T, distinct articles, baskets of
               2-20 distinct articles; n(a, b) = baskets holding both, n(a) = baskets holding a
  popularity   online units in the 7 and 28 days before T
  CLIP         ViT-B/32 image embeddings (cosine), pool = articles with an online sale in the 28 days before T
Candidates per anchor a: top 50 co-purchased, top 50 by CLIP among a different product type, the top 20 of a's
department and the top 20 overall by 7-day online units. Test baskets: online, 2+ distinct articles, first line in
[T, T + 14). Anchor = the first line, "the second item" = the first later line with a different article, "any" = any
other article of the basket. Complete-the-look variant: candidates and targets of a different product type than
the anchor.
Methods: department best sellers (the parent's baseline), best sellers overall, co-purchase count, co-purchase
normalised (n(a,b) / sqrt(n(a) n(b))), CLIP complementarity, and a LightGBM lambdarank blend of all signals trained
on earlier windows (with and without CLIP).

usage:
  crosssell.py --data hm --build 2019-09-10 [...]     build candidate files .cache/cs_<data>_<T>.npz
  crosssell.py --data hm --report --train T1,T2 --test T3,T4 [--out analysis_crosssell.md]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

EUR = 4700.0 / 11.5
WIN, LOOK, MAXK = 14, 365, 20
NCO, NCLIP, NDEPT, NTOP = 50, 50, 20, 20
FEATS = ["co", "cond", "lift", "co_norm", "n_b", "pop7", "pop28", "cos", "same_ptype", "same_dept", "same_group",
         "same_igroup", "same_pcode", "price_ratio", "price_b", "age_b", "dept_rank", "n_a", "pop7_a", "age_a"]
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


SAMPLE = [0]                         # C105: alternative replicas ~/.cache/hm_villoid_s<n> (0 = the original)


def sfx(data):
    return data + ("" if SAMPLE[0] == 0 else f"_s{SAMPLE[0]}")


def setup(data):
    if data == "villoid":
        s = "" if SAMPLE[0] == 0 else f"_s{SAMPLE[0]}"
        cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
        cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")
    tx = cp._load("full")
    art = cp._articles().sort_values("article_id").reset_index(drop=True)
    return tx, art, art.article_id.values.astype(np.int64)


def lines(tx, aid):
    """Basket start lines (baskets are contiguous runs of customer x day in the file) and article index per line."""
    new = np.r_[True, (np.diff(tx.day) != 0) | (np.diff(tx.cid) != 0)]
    return np.nonzero(new)[0], np.searchsorted(aid, tx.art).astype(np.int32)


def copurchase(new_flag_st, ai, s, e, na):
    """Directed co-purchase counts over lines [s, e) (s and e are basket starts)."""
    flag = np.zeros(e - s, np.int64)
    flag[new_flag_st[(new_flag_st >= s) & (new_flag_st < e)] - s] = 1
    b = np.cumsum(flag) - 1
    del flag
    u = np.unique(b * na + ai[s:e])
    del b
    b, a = u // na, (u % na).astype(np.int64)
    del u
    n_a = np.bincount(a, minlength=na).astype(np.float64)
    k = np.bincount(b)
    nbask = int((k > 0).sum())
    kk = k[b]
    keep = (kk >= 2) & (kk <= MAXK)
    b, a = b[keep], a[keep]
    del kk, keep
    keys = []
    for j in range(1, MAXK):
        m = b[:-j] == b[j:]
        if not m.any():
            break
        keys.append(a[:-j][m] * na + a[j:][m])                        # a sorted within a basket: x < y
    del b, a
    keys = np.concatenate(keys)
    keys.sort()
    st = np.r_[0, np.nonzero(np.diff(keys))[0] + 1]
    cnt = np.diff(np.r_[st, len(keys)]).astype(np.int32)
    und = keys[st]
    del keys, st
    x, y = und // na, und % na
    del und
    dkeys = np.r_[x * na + y, y * na + x]
    del x, y
    o = np.argsort(dkeys, kind="stable")
    dkeys = dkeys[o]
    cnt = np.r_[cnt, cnt][o]
    return dkeys, cnt, n_a, nbask


def lookup(keys, cnt, q):
    i = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    return np.where(keys[i] == q, cnt[i], 0).astype(np.float64)


def load_clip(aid):
    """CLIP ViT-B/32 image embeddings aligned with aid (zeros where there is no image), float16, memory-mapped."""
    path = os.path.join(HERE, ".cache", "clip_b32_f16.npy")
    if not os.path.exists(path):
        import pyarrow.parquet as pq
        t = pq.read_table(os.path.expanduser("~/.cache/hm/clip_vitb32.parquet"))
        ids = t.column("article_id").to_numpy().astype(np.int64)
        E = np.zeros((len(aid), 512), np.float16)
        idx = np.searchsorted(aid, ids)
        ok = (idx < len(aid)) & (aid[np.minimum(idx, len(aid) - 1)] == ids)
        for i in range(512):
            E[idx[ok], i] = t.column(f"e{i}").to_numpy()[ok]
        del t
        np.save(path, E)
        del E
    return np.load(path, mmap_mode="r")


def rowdot(E, a, b, chunk=50_000):
    out = np.zeros(len(a), np.float32)
    for s in range(0, len(a), chunk):
        out[s:s + chunk] = (np.asarray(E[a[s:s + chunk]], np.float32) *
                            np.asarray(E[b[s:s + chunk]], np.float32)).sum(1)
    return out


def build(data, T):
    t0 = time.time()
    tx, art, aid = setup(data)
    na = len(aid)
    st, ai = lines(tx, aid)
    online_all = data == "villoid"
    dy = tx.day
    ptype = art.product_type_no.values
    dept = art.department_no.astype("category").cat.codes.values.astype(np.int64)
    group = art.product_group_name.astype("category").cat.codes.values
    igroup = art.index_group_no.values
    pcode = art.product_code.values
    first = np.full(na, 1 << 20, np.int64)
    np.minimum.at(first, ai, dy.astype(np.int64))
    s0, sT, sE = np.searchsorted(dy, [T - LOOK, T, T + WIN])
    keys, cnt, n_a, nbask = copurchase(st, ai, s0, sT, na)
    print(f"  co-purchase: {len(keys):,} directed pairs, {nbask:,} baskets, {time.time() - t0:.0f}s", flush=True)

    def units(lo):
        s = np.searchsorted(dy, T - lo)
        m = np.ones(sT - s, bool) if online_all else tx.ch[s:sT] == 2
        return np.bincount(ai[s:sT][m], minlength=na).astype(np.float64)
    pop7, pop28 = units(7), units(28)
    s90 = np.searchsorted(dy, T - 90)
    pr = tx.price.astype(np.float64)
    c90 = np.bincount(ai[s90:sT], minlength=na)
    p90 = np.bincount(ai[s90:sT], weights=pr[s90:sT], minlength=na)
    call = np.bincount(ai[:sT], minlength=na)
    pall = np.bincount(ai[:sT], weights=pr[:sT], minlength=na)
    price = np.where(c90 > 0, p90 / np.maximum(c90, 1), pall / np.maximum(call, 1)) * EUR
    # department and overall best sellers (7-day online units, ties by 28-day)
    live = np.nonzero(pop28 > 0)[0]
    o = live[np.lexsort((-pop28[live], -pop7[live], dept[live]))]
    dstart = np.r_[0, np.nonzero(np.diff(dept[o]))[0] + 1]
    rank_in_dept = np.full(na, 999.0)
    dept_top = {}
    for s, e in zip(dstart, np.r_[dstart[1:], len(o)]):
        rank_in_dept[o[s:e]] = np.arange(e - s)
        dept_top[int(dept[o[s]])] = o[s:s + NDEPT]
    top_all = live[np.lexsort((-pop28[live], -pop7[live]))][:NTOP]
    # test baskets: online, 2+ distinct articles, starting in [T, T + WIN)
    b0, b1 = np.searchsorted(st, [sT, sE])
    bst = st[b0:b1]
    bend = np.r_[st[1:], len(tx)][b0:b1]
    onl = np.ones(len(bst), bool) if online_all else tx.ch[bst] == 2
    rng = np.random.default_rng(T)
    cand_b = np.nonzero(onl & (bend - bst >= 2))[0]
    groups = []
    for j in rng.permutation(cand_b):
        s, e = bst[j], bend[j]
        arts = ai[s:e]
        a = arts[0]
        oth = arts[arts != a]
        if len(oth) == 0:
            continue
        diff = oth[ptype[oth] != ptype[a]]
        groups.append((a, oth[0], diff[0] if len(diff) else -1, np.unique(oth)))
        if len(groups) >= (10_000 if data == "hm" else 10 ** 9):
            break
    anchors = np.unique([g[0] for g in groups]).astype(np.int64)
    print(f"  {len(groups):,} test baskets, {len(anchors):,} anchors, {time.time() - t0:.0f}s", flush=True)
    # CLIP neighbours among the pool, other product type
    E = load_clip(aid)
    pool = live
    Ep = np.asarray(E[pool], np.float32)
    clip_nb = {}
    for c in range(0, len(anchors), 1000):
        A = anchors[c:c + 1000]
        S = np.asarray(E[A], np.float32) @ Ep.T
        S[ptype[A][:, None] == ptype[pool][None, :]] = -9
        top = np.argpartition(-S, min(NCLIP, len(pool) - 1), axis=1)[:, :NCLIP]
        for r, a in enumerate(A):
            clip_nb[int(a)] = pool[top[r]]
    # candidate lists per anchor
    lo = np.searchsorted(keys, anchors * na)
    hi = np.searchsorted(keys, (anchors + 1) * na)
    cands = {}
    for a, s, e in zip(anchors, lo, hi):
        co_b = keys[s:e] % na
        co_top = co_b[np.argsort(-cnt[s:e], kind="stable")[:NCO]]
        c = np.unique(np.r_[co_top, clip_nb[int(a)], dept_top.get(int(dept[a]), []), top_all].astype(np.int64))
        cands[int(a)] = c[c != a]
    G, Bc, L_any, L2, L2c = [], [], [], [], []
    meta = []
    for gi, (a, t2, t2c, oth) in enumerate(groups):
        c = cands[int(a)]
        G.append(np.full(len(c), gi, np.int32))
        Bc.append(c)
        L_any.append(np.isin(c, oth))
        L2.append(c == t2)
        L2c.append(c == t2c)
        meta.append((a, t2, t2c, len(oth)))
    g = np.concatenate(G)
    b = np.concatenate(Bc)
    meta = np.array(meta, np.int64)
    a = meta[g, 0]
    co = lookup(keys, cnt, a * na + b)
    F = {"co": co, "cond": co / np.maximum(n_a[a], 1), "lift": co * nbask / np.maximum(n_a[a] * n_a[b], 1),
         "co_norm": co / np.sqrt(np.maximum(n_a[a] * n_a[b], 1)), "n_b": np.log1p(n_a[b]),
         "pop7": pop7[b], "pop28": pop28[b], "cos": rowdot(E, a, b),
         "same_ptype": ptype[a] == ptype[b], "same_dept": dept[a] == dept[b], "same_group": group[a] == group[b],
         "same_igroup": igroup[a] == igroup[b], "same_pcode": pcode[a] == pcode[b],
         "price_ratio": np.log(np.maximum(price[b], 0.01) / np.maximum(price[a], 0.01)), "price_b": price[b],
         "age_b": np.log1p(np.maximum(T - first[b], 0)), "dept_rank": np.where(dept[a] == dept[b], rank_in_dept[b], 999),
         "n_a": np.log1p(n_a[a]), "pop7_a": pop7[a], "age_a": np.log1p(np.maximum(T - first[a], 0))}
    X = np.column_stack([np.asarray(F[k], np.float64) for k in FEATS]).astype(np.float32)
    out = os.path.join(HERE, ".cache", f"cs_{sfx(data)}_{cp.date(T)}.npz")
    np.savez_compressed(out, X=X, g=g, b=b.astype(np.int32), l_any=np.concatenate(L_any), l2=np.concatenate(L2),
                        l2c=np.concatenate(L2c), meta=meta)
    print(f"  {len(g):,} candidate rows -> {out}, {time.time() - t0:.0f}s; recall of the candidate set: second item "
          f"{np.concatenate(L2).sum() / len(groups):.2f}", flush=True)


def load(data, T):
    z = np.load(os.path.join(HERE, ".cache", f"cs_{sfx(data)}_{T}.npz"))
    return {k: z[k] for k in z.files}


def hits(g, score, lab, k):
    """Share of groups (with a target) whose target is in the top k."""
    o = np.lexsort((-score, g))
    gs = g[o]
    start = np.r_[0, np.nonzero(np.diff(gs))[0] + 1]
    rank = np.arange(len(gs)) - np.repeat(start, np.diff(np.r_[start, len(gs)]))
    hit = np.bincount(gs[(rank < k) & lab[o]], minlength=int(g.max()) + 1) > 0
    return hit


def method_scores(D, model, model_nc):
    X = D["X"]
    f = {k: X[:, i].astype(np.float64) for i, k in enumerate(FEATS)}
    return {"department best sellers": f["same_dept"] * 1e9 + f["pop7"] * 1e3 + f["pop28"] * 1e-3,
            "best sellers overall": f["pop7"] + 1e-6 * f["pop28"],
            "co-purchase count": f["co"] * 1e9 + f["same_dept"] * (f["pop7"] + 1e-6 * f["pop28"]),
            "co-purchase normalised": f["co_norm"] * 1e9 + f["same_dept"] * (f["pop7"] + 1e-6 * f["pop28"]),
            "CLIP: other type, similar look": f["cos"] - 9 * f["same_ptype"] + 1e-9 * f["pop28"],
            "blend without CLIP": model_nc.predict(np.delete(X, FEATS.index("cos"), axis=1)),
            "blend (LightGBM ranker)": model.predict(X)}


def n_two_prop(p1, p2):
    """Per-arm sample size, two-sided 5%, 80% power."""
    pb = (p1 + p2) / 2
    return (1.96 * np.sqrt(2 * pb * (1 - pb)) + 0.84 * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p1 - p2) ** 2


def upside(data, p5, hit_blend, hit_dept):
    tx, art, aid = setup(data)
    st, _ = lines(tx, aid)
    val = np.add.reduceat(tx.price.astype(np.float64), st) * EUR
    m = (tx.ch[st] == 2) & (tx.day[st] > int(tx.day.max()) - 365)
    n_orders, mean_v = int(m.sum()), val[m].mean()
    cv = val[m].std() / mean_v
    price = float(p5.mean())
    say("## Order-value upside of a complete-the-look slot\n")
    say(f"Assumptions: the slot (the blend's top 5 of another product type) is seen once per online order; a conversion "
        f"adds one of its items at their mean price (€{price:.1f}); every conversion is extra (an upper bound: some "
        f"would have been bought anyway); gross margin 50%. Online orders in the last year of data: {n_orders:,}, mean "
        f"€{mean_v:.1f}.\n")
    say("| slot conversion (of views) | added per order | of the mean order | per year: revenue / gross margin |\n"
        "|---|---|---|---|")
    for c in (0.02, 0.05):
        add = c * price
        say(f"| {c:.0%} | €{add:.2f} | {add / mean_v:.1%} | €{add * n_orders:,.0f} / €{0.5 * add * n_orders:,.0f} |")
    r = hit_dept / hit_blend
    say(f"\nIf conversion follows how often the slot holds something the customer buys (complete-the-look, any item, "
        f"top 5: blend {hit_blend:.1%}, department best sellers {hit_dept:.1%}), a best-seller slot converts at "
        f"{r:.2f}× the blend's rate (2% → {0.02 * r:.2%}), so the ranking is worth "
        f"{1 - r:.0%} of the upside.\n")
    n_aov = 2 * (1.96 + 0.84) ** 2 * cv ** 2 / (0.02 * price / mean_v) ** 2
    say(f"Measuring it: at 2% the slot adds {0.02 * price / mean_v:.2%} to the mean order. Order values vary "
        f"{cv:.1f}× their mean, so an A/B test on order value needs about {n_aov:,.0f} orders per arm (5% two-sided, 80% "
        f"power), {2 * n_aov / n_orders:.1f} years of these orders. A test on the slot's own add-to-cart rate is cheap: "
        f"blend at 2% against best sellers at {0.02 * r:.2%} needs {n_two_prop(0.02, 0.02 * r):,.0f} slot views per "
        "arm.\n")
    return {"orders_per_year": n_orders, "mean_order_eur": float(mean_v), "slot_price_eur": price,
            "margin_per_year_2pct": 0.5 * 0.02 * price * n_orders, "margin_per_year_5pct": 0.5 * 0.05 * price * n_orders}


def report(data, train, test, out):
    cp._watchdog(585)
    tr = [load(data, T) for T in train]
    X = np.concatenate([d["X"] for d in tr])
    off = np.cumsum([0] + [int(d["g"].max()) + 1 for d in tr])
    g = np.concatenate([d["g"] + o for d, o in zip(tr, off)])
    y = np.concatenate([d["l_any"] for d in tr]).astype(np.int32)
    pos = np.bincount(g, weights=y) > 0
    keep = pos[g]
    X, g, y = X[keep], g[keep], y[keep]
    grp = np.bincount(g)
    grp = grp[grp > 0]
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[5, 10], learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                  num_threads=cp.NUM_THREADS, seed=0, verbose=-1, deterministic=True)
    rounds = 200 if data == "hm" else 150
    model = lgb.train(params, lgb.Dataset(X, y, group=grp, feature_name=FEATS), rounds)
    nc = [k for k in FEATS if k != "cos"]
    model_nc = lgb.train(params, lgb.Dataset(np.delete(X, FEATS.index("cos"), axis=1), y, group=grp,
                                             feature_name=nc), rounds)
    print(f"  trained on {len(grp):,} baskets, {len(X):,} rows", flush=True)
    lab = "Villoid replica" if data == "villoid" else "H&M online"
    say(f"# C85: complete-the-look, {lab}\n")
    say(f"Ranker trained on windows {', '.join(train)} ({len(grp):,} baskets with a bought candidate); tested on the "
        f"14-day windows starting {', '.join(test)}. Statistics frozen at each window's start.\n")
    res = {}
    per = {}                                                            # per-group top-5 hits for the slices
    price_top5, n_tot, n_ctl = [], 0, 0
    for T in test:
        D = load(data, T)
        S = method_scores(D, model, model_nc)
        g = D["g"]
        ng = int(g.max()) + 1
        n_tot += ng
        diff = D["X"][:, FEATS.index("same_ptype")] == 0
        has_c = D["meta"][:, 2] >= 0
        n_ctl += int(has_c.sum())
        first_row = np.r_[0, np.nonzero(np.diff(g))[0] + 1]
        n_anchor = np.expm1(D["X"][first_row, FEATS.index("n_a")])
        per.setdefault("cold", []).append(n_anchor < 10)
        per.setdefault("has_c", []).append(has_c)
        for nm, s in S.items():
            for k in (5, 10):
                r = res.setdefault((nm, k), {"2": 0, "any": 0, "2c": 0, "anyc": 0})
                h2 = hits(g, s, D["l2"], k)
                r["2"] += h2.sum()
                r["any"] += hits(g, s, D["l_any"], k).sum()
                sc = np.where(diff, s, -1e18)
                r["2c"] += hits(g, sc, D["l2c"] & diff, k).sum()
                hc = hits(g, sc, D["l_any"] & diff, k)
                r["anyc"] += hc.sum()
                if k == 5:
                    per.setdefault((nm, "2"), []).append(np.r_[h2, np.zeros(ng - len(h2), bool)])
                    per.setdefault((nm, "anyc"), []).append(np.r_[hc, np.zeros(ng - len(hc), bool)])
        # prices of the blend's complete-the-look top 5
        sc = np.where(diff, S["blend (LightGBM ranker)"], -1e18)
        o = np.lexsort((-sc, g))
        gs = g[o]
        start = np.r_[0, np.nonzero(np.diff(gs))[0] + 1]
        rank = np.arange(len(gs)) - np.repeat(start, np.diff(np.r_[start, len(gs)]))
        top = o[(rank < 5) & diff[o]]
        price_top5.append(D["X"][top, FEATS.index("price_b")])
    say(f"{n_tot:,} test baskets ({n_ctl:,} with an item of another product type than the first).\n")
    say("| method | second item in top 5 / top 10 | any other basket item in top 5 / 10 | complete-the-look: "
        "second item of another type, top 5 / 10 | complete-the-look: any, top 5 / 10 |")
    say("|---|---|---|---|---|")
    for nm in S:
        r5, r10 = res[(nm, 5)], res[(nm, 10)]
        say(f"| {nm} | {r5['2'] / n_tot:.1%} / {r10['2'] / n_tot:.1%} | {r5['any'] / n_tot:.1%} / "
            f"{r10['any'] / n_tot:.1%} | {r5['2c'] / n_ctl:.1%} / {r10['2c'] / n_ctl:.1%} | "
            f"{r5['anyc'] / n_ctl:.1%} / {r10['anyc'] / n_ctl:.1%} |")
    se = np.sqrt(0.1 * 0.9 / n_tot)
    say(f"\nStandard error of a 10% hit rate at this sample: ±{se:.2%}.\n")
    P = {k: np.concatenate(v) for k, v in per.items()}
    for v, nm in (("2", "second item, top 5"), ("anyc", "complete-the-look any, top 5")):
        m = np.ones(len(P["cold"]), bool) if v == "2" else P["has_c"]
        d = P[("blend (LightGBM ranker)", v)][m].astype(float) - P[("blend without CLIP", v)][m]
        say(f"- CLIP's contribution to the blend ({nm}): {d.mean():+.2%} (95% interval {d.mean() - 1.96 * d.std() / np.sqrt(len(d)):+.2%} "
            f"to {d.mean() + 1.96 * d.std() / np.sqrt(len(d)):+.2%}, paired over the same baskets)")
    cold = P["cold"]
    say(f"\nCold anchors (first item in fewer than 10 baskets in the year before): {cold.mean():.0%} of test baskets. "
        "Second item in the top 5:\n")
    say("| method | cold anchors | other anchors |\n|---|---|---|")
    for nm in S:
        h = P[(nm, "2")]
        say(f"| {nm} | {h[cold].mean():.1%} | {h[~cold].mean():.1%} |")
    imp = model.feature_importance("gain")
    order = np.argsort(-imp)
    say("\nBlend's most useful signals (share of split gain): " + ", ".join(
        f"{FEATS[i]} {imp[i] / imp.sum():.0%}" for i in order[:8]) + ".\n")
    p5 = np.concatenate(price_top5)
    best = res[("blend (LightGBM ranker)", 5)]["anyc"] / n_ctl
    base = res[("department best sellers", 5)]["anyc"] / n_ctl
    up = upside(data, p5, best, base)
    import json
    json.dump({"hit5_second_blend": res[("blend (LightGBM ranker)", 5)]["2"] / n_tot,
               "hit5_second_dept": res[("department best sellers", 5)]["2"] / n_tot,
               "hit5_second_copurchase": res[("co-purchase count", 5)]["2"] / n_tot,
               "hit5_ctl_blend": best, "hit5_ctl_dept": base, "test_baskets": n_tot, **up},
              open(os.path.join(HERE, ".cache", f"cs_{sfx(data)}_summary.json"), "w"))
    if out:
        open(out, "w").write("\n".join(OUT) + "\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    a.add_argument("--build", nargs="*", default=[])
    a.add_argument("--report", action="store_true")
    a.add_argument("--train", default="")
    a.add_argument("--test", default="")
    a.add_argument("--out", default="")
    a.add_argument("--sample", type=int, default=0, help="replica sample (C105): ~/.cache/hm_villoid_s<n>")
    x = a.parse_args()
    SAMPLE[0] = x.sample
    if x.build:
        cp._watchdog(585)
        for d in x.build:
            print(d, flush=True)
            build(x.data, cp.day(d))
    if x.report:
        report(x.data, x.train.split(","), x.test.split(","), x.out)


if __name__ == "__main__":
    main()
