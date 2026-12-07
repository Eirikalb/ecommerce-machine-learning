"""Does the ranker use what it is given? Three tests on the week of 19 August 2020 (an analysis week; the val and
check weeks are not touched).

The ranker sees, for each customer, about 230 candidates with 43 features each. If every candidate that was bought
were put first, the candidates would score MAP@12 0.224; the ranker scores 0.0345. The 0.224 assumes the purchases are
known. Whether the features carry enough to get there is a separate question, which these tests ask:

  1. Identical customers. Buyers whose whole purchase history before the week is identical (same products, same days,
     same channel, same price) and who have the same age get identical candidates and features, so any ranker must
     give them the same 12. How often do they buy the same thing? The best list for one of them, built from what the
     others bought that week (leave one out), is an oracle no real system has. Looser groupings follow.
  2. Identical candidates. Candidates are grouped by their input profile (the strongest features, binned). For each
     candidate, look at every other candidate with the same profile, from a different customer and a different
     product, and how often those were bought. Ranking by that rate is what a ranker could do if it knew this week's
     outcome for each profile.
  3. A ranker fitted on the week itself: the production LightGBM settings, trained with the week's own purchases on
     half the buyers (and, in the clean version, half the products), scored on the other buyers (and other products).
     This removes the drift between the training weeks and the week being predicted. The same ranker trained the same
     way on the week before is the control.

Reads the files ceiling_dump.py and loop R's r_dump.py saved. Aggregates only.
Usage: .venv/bin/python -I autoresearch/hm/ceiling_inputs.py [parts=123] > autoresearch/hm/ceiling_inputs_0819.txt
"""
import gc
import os
import sys
import time

import numpy as np
import pandas as pd

D = os.path.expanduser("~/.cache/hm")
C = os.path.join(D, "ceiling")
P = os.path.join(D, "rprobe")
W = pd.Timestamp("2020-08-19")
WE = W + pd.Timedelta(days=7)
K = 12
PARTS = sys.argv[1] if len(sys.argv) > 1 else "123"
THREADS = 8
T0 = time.time()
rng = np.random.default_rng(0)


def log(s):
    print(f"{s}  ({time.time() - T0:.0f}s)", flush=True)


def ap_list(lst, own, n):
    hits, s = 0, 0.0
    for r, a in enumerate(lst[:K]):
        if a in own:
            hits += 1
            s += hits / (r + 1)
    return s / min(n, K)


def map12(cid, y, s, n_true):
    """MAP@12 when each customer's candidates are ranked by s. n_true: Series, buyer -> number of purchases; buyers
    with no candidate rows count as 0."""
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


def prec_at1(cid, y, s):
    o = np.lexsort((-s, cid))
    c = cid[o]
    first = np.r_[True, c[1:] != c[:-1]]
    return float(y[o][first].mean())


# ====================================================================== 1. identical customers
def part1():
    print("\n" + "=" * 100 + "\n1. Identical customers: same history before the week, same inputs, same 12\n")
    tx = pd.read_parquet(os.path.join(D, "transactions.parquet"),
                         columns=["t_dat", "cid", "article_id", "price", "sales_channel_id"], filters=[("t_dat", "<", WE)])
    truth = tx.loc[tx["t_dat"] >= W, ["cid", "article_id"]].drop_duplicates().reset_index(drop=True)
    buyers = np.sort(truth["cid"].unique())
    lw = tx[(tx["t_dat"] >= W - pd.Timedelta(days=7)) & (tx["t_dat"] < W)]
    lw_rank = lw.groupby("article_id")["cid"].nunique().rank(ascending=False, method="first")
    h = tx[(tx["t_dat"] < W) & tx["cid"].isin(buyers)].copy()
    del tx
    gc.collect()
    h["d"] = (W - h["t_dat"]).dt.days.astype("int32")
    h["p"] = np.round(h["price"].to_numpy() * 1e7).astype("int64")
    h = h.sort_values("cid", kind="stable").reset_index(drop=True)
    cids = h["cid"].to_numpy()
    start = np.r_[0, np.flatnonzero(np.diff(cids)) + 1]
    hn = pd.Series(np.diff(np.r_[start, len(cids)]), index=cids[start]).reindex(buyers).fillna(0).astype(int)
    age = pd.read_parquet(os.path.join(D, "customers.parquet"), columns=["cid", "age"]).set_index("cid")["age"]
    age = age.reindex(buyers).fillna(-1).to_numpy()
    preds = pd.read_parquet(os.path.join(C, "preds_0819.parquet")).sort_values(["cid", "pos"])
    plist = preds.groupby("cid")["article_id"].apply(list)
    own = truth.groupby("cid")["article_id"].apply(set)
    nown = truth.groupby("cid").size()
    bucket = pd.cut(hn, [-1, 0, 1, 5, 20, 1e9], labels=["no history", "1 purchase", "2-5", "6-20", "21+"])
    print(f"week {W.date()}: {len(buyers):,} buyers, {len(truth):,} purchases")
    print("buyers by number of purchases before the week: " +
          ", ".join(f"{k} {v / len(buyers):.3f}" for k, v in bucket.value_counts(sort=False).items()))

    def multiset_key(cols, with_age):
        rh = pd.util.hash_pandas_object(h[cols], index=False).to_numpy()
        with np.errstate(over="ignore"):
            s1 = np.add.reduceat(rh, start)
            s2 = np.add.reduceat(rh * rh, start)
        f = pd.DataFrame({"s1": s1, "s2": s2}, index=cids[start]).reindex(buyers).fillna(0).astype("uint64")
        f["n"] = hn.to_numpy()
        if with_age:
            f["age"] = age
        return pd.Series(pd.util.hash_pandas_object(f, index=False).to_numpy(), index=buyers)

    levels = [("identical inputs: same products, days, channel, price and age", ["d", "article_id", "sales_channel_id", "p"], True),
              ("same products bought on the same days (any channel, price, age)", ["d", "article_id"], False),
              ("same products, any days (any channel, price, age)", ["article_id"], False)]
    for name, cols, with_age in levels:
        key = multiset_key(cols, with_age)
        size = key.map(key.value_counts())
        ing = buyers[(size >= 2).to_numpy()]
        g = key.reindex(ing)
        print(f"\n  {name}")
        print(f"    buyers who share their history with another buyer: {len(ing):,} ({len(ing) / len(buyers):.3f} of buyers), "
              f"in {g.nunique():,} groups; median group size {size.reindex(ing).groupby(g.to_numpy()).first().median():.0f}")
        bk = bucket.reindex(ing)
        print("    of those, by history: " + ", ".join(f"{k} {v:,}" for k, v in bk.value_counts(sort=False).items() if v))
        if with_age:
            same = pd.Series({c: tuple(plist.get(c, [])) for c in ing}).groupby(g.to_numpy()).nunique()
            print(f"    check: groups whose members all got the same 12 from the system: {(same == 1).mean():.3f}")

        T = truth[truth["cid"].isin(ing)].copy()
        T["g"] = g.reindex(T["cid"]).to_numpy()
        T["b"] = bk.reindex(T["cid"]).to_numpy()
        cnt = T.groupby(["g", "article_id"]).size().rename("n")
        T = T.join(cnt, on=["g", "article_id"])
        # shuffled control: same group sizes, members drawn at random from buyers with the same history length
        gs = g.copy()
        for b in bk.cat.categories:
            ix = np.flatnonzero((bk == b).to_numpy())
            gs.iloc[ix] = gs.iloc[rng.permutation(ix)].to_numpy()
        Ts = truth[truth["cid"].isin(ing)].copy()
        Ts["g"] = gs.reindex(Ts["cid"]).to_numpy()
        Ts["b"] = bk.reindex(Ts["cid"]).to_numpy()
        Ts = Ts.join(Ts.groupby(["g", "article_id"]).size().rename("n"), on=["g", "article_id"])

        # leave-one-out oracle list: what the other members bought this week, most common first
        top = cnt.reset_index()
        top["lw"] = top["article_id"].map(lw_rank).fillna(1e9).to_numpy()
        top = top.sort_values(["g", "n", "lw"], ascending=[True, False, True])
        top = top[top.groupby("g").cumcount() < 80]
        glist = {k: (v["article_id"].to_numpy(), v["n"].to_numpy()) for k, v in top.groupby("g")}
        rows = []
        for c in ing:
            items, n = glist.get(g[c], (np.array([], dtype=np.int32), np.array([])))
            o = own[c]
            loo = n - np.fromiter((i in o for i in items), dtype=float, count=len(items))
            keep = loo > 0
            lst = list(items[keep][np.argsort(-loo[keep], kind="stable")][:K])
            sysl = plist.get(c, [])
            lst += [a for a in sysl if a not in lst]
            rows.append((bk[c], ap_list(sysl, o, nown[c]), ap_list(lst, o, nown[c])))
        R = pd.DataFrame(rows, columns=["b", "sys", "oracle"])
        print("    by history | buyers | share of a buyer's purchases also bought by another member (shuffled groups) | "
              "MAP@12 system | MAP@12 leave-one-out oracle")
        for b in bk.cat.categories:
            m = R["b"] == b
            if m.sum() < 30:
                continue
            a = (T.loc[T["b"] == b, "n"] >= 2).mean()
            s = (Ts.loc[Ts["b"] == b, "n"] >= 2).mean()
            print(f"      {b:<11} | {m.sum():>7,} | {a:.3f} ({s:.3f}) | {R.loc[m, 'sys'].mean():.4f} | {R.loc[m, 'oracle'].mean():.4f}")
        print(f"      {'all':<11} | {len(R):>7,} | {(T['n'] >= 2).mean():.3f} ({(Ts['n'] >= 2).mean():.3f}) | "
              f"{R['sys'].mean():.4f} | {R['oracle'].mean():.4f}")
        g2 = size.reindex(ing) == 2
        if g2.sum():
            p2 = T[T["cid"].isin(ing[g2.to_numpy()])]
            anyc = (p2.groupby("g")["n"].max() >= 2).mean()
            lab2 = np.unique(g[g2.to_numpy()].to_numpy())
            anys = (Ts[Ts["g"].isin(lab2)].groupby("g")["n"].max() >= 2).mean()
            print(f"    pairs (groups of exactly two): {g2.sum() // 2:,}; pairs that bought at least one product in common: "
                  f"{anyc:.3f} (shuffled pairs {anys:.3f})")
        log("    done")


# ====================================================================== shared: the candidate frame with features
def load_inf():
    inf = pd.read_parquet(os.path.join(P, "inf_0819.parquet"))
    feats = [c for c in inf.columns if c not in ("cid", "article_id", "score", "y")]
    tx = pd.read_parquet(os.path.join(D, "transactions.parquet"), columns=["t_dat", "cid", "article_id"],
                         filters=[("t_dat", ">=", W), ("t_dat", "<", WE)])
    truth = tx[["cid", "article_id"]].drop_duplicates().reset_index(drop=True)
    return inf, feats, truth


# ====================================================================== 2. identical candidates
PROFILE_ORDER = ["seq_rel", "rep_days", "a_dec", "seq_score", "pc_n", "rep_rank", "cf", "a_age", "c_dep_share", "a_n4w",
                 "a_online", "pair_n", "seq_rank", "a_price", "c_col_share", "rep_n", "age_z"]


def part2(inf, feats, truth):
    print("\n" + "=" * 100 + "\n2. Identical candidates: rank each candidate by how often other candidates with the same "
          "input profile were bought\n   (others = a different customer and a different product, so neither the "
          "customer's basket nor the product's own sales that week leak in)\n")
    cid = inf["cid"].to_numpy()
    y = inf["y"].to_numpy().astype(np.float64)
    n_true = truth.groupby("cid").size()
    base = y.mean()
    ic = pd.factorize(inf["article_id"])[0].astype(np.int64)
    cc = pd.factorize(cid)[0].astype(np.int64)
    print(f"  {len(inf):,} candidates for {len(np.unique(cid)):,} buyers; {int(y.sum()):,} of them bought (rate {base:.4f})")
    print(f"  perfect ranking of these candidates: MAP@12 {map12(cid, y, y + 1e-6 * rng.random(len(y)), n_true):.4f}")
    s = inf["score"].to_numpy()
    print(f"  the production ranker:               MAP@12 {map12(cid, y, s, n_true):.4f}   "
          f"its first item is bought {prec_at1(cid, y, s):.3f} of the time\n")

    samp = rng.choice(len(inf), 2_000_000, replace=False)

    def binned(f, q):
        x = inf[f].to_numpy()
        nan = np.isnan(x)
        xs = x[samp]
        edges = np.unique(np.quantile(xs[~np.isnan(xs)], np.linspace(0, 1, q + 1)[1:-1]))
        b = np.searchsorted(edges, np.where(nan, 0, x), side="right").astype(np.int64)
        return np.where(nan, len(edges) + 1, b), len(edges) + 2

    def loo_rate(gid, a=20.0):
        g = pd.factorize(gid)[0].astype(np.int64)
        ng = np.bincount(g)
        pg = np.bincount(g, weights=y)
        gi = pd.factorize(g * (ic.max() + 1) + ic)[0]
        gc_ = pd.factorize(g * (cc.max() + 1) + cc)[0]
        n_o = ng[g] - np.bincount(gi)[gi] - np.bincount(gc_)[gc_] + 1
        p_o = pg[g] - np.bincount(gi, weights=y)[gi] - np.bincount(gc_, weights=y)[gc_] + y
        return (p_o + a * base) / (n_o + a), n_o, ng.size

    print("  features in the profile (bins each)            | profiles   | median others | MAP@12 | first item bought")
    levels = [(1, 50), (2, 25), (3, 12), (4, 8), (6, 6), (8, 5), (12, 4), (17, 3)]
    for k, q in levels:
        gid = np.zeros(len(inf), dtype=np.int64)
        for f in PROFILE_ORDER[:k]:
            b, nb = binned(f, q)
            gid = gid * nb + b
            if gid.max() > 2 ** 52:
                gid = pd.factorize(gid)[0].astype(np.int64)
        r, n_o, ng = loo_rate(gid)
        r = r + 1e-9 * rng.random(len(r))
        print(f"  {k:>2} strongest features, {q:>2} bins{'':<17}| {ng:>10,} | {np.median(n_o):>13,.0f} | "
              f"{map12(cid, y, r, n_true):.4f} | {prec_at1(cid, y, r):.3f}", flush=True)
    h = pd.util.hash_pandas_object(inf[feats], index=False).to_numpy()
    r, n_o, ng = loo_rate(h)
    shared = (n_o > 0).mean()
    print(f"  all 43 features, exact values{'':<19}| {ng:>10,} | {np.median(n_o):>13,.0f} | "
          f"{map12(cid, y, r + 1e-9 * rng.random(len(r)), n_true):.4f} | {prec_at1(cid, y, r + 1e-9 * rng.random(len(r))):.3f}")
    print(f"  share of candidates with an exact twin (identical 43 values, another customer, another product): {shared:.4f}")
    # exact twins allowing the same product: same item, same features, another customer
    g = pd.factorize(h)[0]
    ng = np.bincount(g)
    pg = np.bincount(g, weights=y)
    gc_ = pd.factorize(g.astype(np.int64) * (cc.max() + 1) + cc)[0]
    n_o = ng[g] - np.bincount(gc_)[gc_]
    p_o = pg[g] - np.bincount(gc_, weights=y)[gc_]
    m = n_o > 0
    print(f"  share with an exact twin from another customer (same product allowed): {m.mean():.4f}; among those, the twins "
          f"were bought {(p_o[m & (y == 1)] / n_o[m & (y == 1)]).mean():.4f} of the time when the candidate was bought and "
          f"{(p_o[m & (y == 0)] / n_o[m & (y == 0)]).mean():.4f} when it was not")
    log("  done")


# ====================================================================== 3. a ranker fitted on the week itself
def part3(inf, feats, truth):
    import lightgbm as lgb
    import pyarrow.parquet as pq
    print("\n" + "=" * 100 + "\n3. A ranker fitted on the week itself (production LightGBM settings, all candidates of "
          "buyers with a purchase among them)\n")

    def half_c(c):
        return ((c.astype(np.int64) * 2654435761) % 1000) < 500

    def half_i(a):
        return ((a.astype(np.int64) * 2246822519) % 1000) < 500

    def fit(Xf, yf, cf, mask):
        idx = np.flatnonzero(mask)
        idx = idx[np.isin(cf[idx], np.unique(cf[idx][yf[idx] == 1]))]
        idx = idx[np.argsort(cf[idx], kind="stable")]
        X, y, cid = Xf[idx], yf[idx], cf[idx]
        groups = np.diff(np.r_[np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]]), len(cid)])
        r = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=63,
                           min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, eval_at=[12],
                           num_threads=THREADS, seed=42, deterministic=True, verbose=-1)
        t = time.time()
        r.fit(X, y, group=groups)
        print(f"      fitted on {len(y):,} rows, {int(y.sum()):,} purchases, {len(groups):,} buyers ({time.time() - t:.0f}s)",
              flush=True)
        del X, y, cid
        return r

    def predict(r, Xf, mask):
        idx = np.flatnonzero(mask)
        out = np.empty(len(idx), dtype=np.float64)
        for st in range(0, len(idx), 1_000_000):
            out[st:st + 1_000_000] = r.predict(Xf[idx[st:st + 1_000_000]], num_threads=THREADS)
        return out

    cid = inf["cid"].to_numpy().copy()
    y = inf["y"].to_numpy().copy()
    s_prod = inf["score"].to_numpy().copy()
    hc, hi = half_c(cid), half_i(inf["article_id"].to_numpy())
    X = np.empty((len(inf), len(feats)), dtype=np.float32)
    for j, f in enumerate(feats):
        X[:, j] = inf[f].to_numpy(dtype=np.float32)
    inf.drop(columns=feats, inplace=True)
    gc.collect()

    # the week before as the control: candidates generated on 12 Aug, labelled with that week's purchases
    t0 = pd.Timestamp("2020-08-12")
    pf = pq.ParquetFile(os.path.join(P, f"full_{t0.date()}.parquet"))
    PX = np.empty((pf.metadata.num_rows, len(feats)), dtype=np.float32)
    pcid = np.empty(pf.metadata.num_rows, dtype=np.int64)
    part = np.empty(pf.metadata.num_rows, dtype=np.int64)
    st = 0
    for i in range(pf.num_row_groups):
        f = pf.read_row_group(i, columns=["cid", "article_id"] + feats).to_pandas()
        n = len(f)
        pcid[st:st + n] = f["cid"].to_numpy()
        part[st:st + n] = f["article_id"].to_numpy()
        for j, c in enumerate(feats):
            PX[st:st + n, j] = f[c].to_numpy(dtype=np.float32)
        st += n
        del f
    lab = pd.read_parquet(os.path.join(D, "transactions.parquet"), columns=["t_dat", "cid", "article_id"],
                          filters=[("t_dat", ">=", t0), ("t_dat", "<", t0 + pd.Timedelta(days=7))])
    lk = np.unique((lab["cid"].to_numpy().astype(np.int64) << 30) | lab["article_id"].to_numpy().astype(np.int64))
    py = np.isin((pcid << 30) | part, lk).astype("int8")
    phc, phi = half_c(pcid), half_i(part)
    del lab, lk, part
    gc.collect()
    log(f"  week before loaded: {len(py):,} candidates, {int(py.sum()):,} bought")
    tc, ti = half_c(truth["cid"].to_numpy()), half_i(truth["article_id"].to_numpy())

    designs = [("split by buyer only (the product's own sales that week can leak in)", False),
               ("split by buyer and by product (no leak from the product's own sales)", True)]
    out = []
    for name, by_item in designs:
        print(f"\n  {name}")
        res = []
        for fold in (0, 1):
            tr_c = hc if fold == 0 else ~hc
            tr = tr_c & (hi if by_item else True)
            ev = ~tr_c & ((~hi) if by_item else True)
            ptr = (phc if fold == 0 else ~phc) & (phi if by_item else True)
            tt = (~(tc if fold == 0 else ~tc)) & ((~ti) if by_item else True)
            n_true = truth[tt].groupby("cid").size()
            ce, ye = cid[ev], y[ev].astype(np.float64)
            r_week = fit(X, y, cid, tr)
            r_prev = fit(PX, py, pcid, ptr)
            row = {"perfect": map12(ce, ye, ye + 1e-6 * rng.random(len(ye)), n_true),
                   "production": map12(ce, ye, s_prod[ev], n_true),
                   "week before": map12(ce, ye, predict(r_prev, X, ev), n_true),
                   "same week": map12(ce, ye, predict(r_week, X, ev), n_true)}
            print("      fold " + str(fold) + ": " + "  ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)
            res.append(row)
            del r_week, r_prev
            gc.collect()
        mean = pd.DataFrame(res).mean()
        out.append((name, mean))
        print("    mean of the two folds: " + "  ".join(f"{k} {v:.4f}" for k, v in mean.items()))
        print(f"    share of the gap from production to perfect that the same-week ranker closes: "
              f"{(mean['same week'] - mean['production']) / (mean['perfect'] - mean['production']):.3f}")
    log("  done")


if __name__ == "__main__":
    print(f"ceiling_inputs.py, week {W.date()}, parts {PARTS}")
    if "1" in PARTS:
        part1()
        gc.collect()
    if "2" in PARTS or "3" in PARTS:
        inf, feats, truth = load_inf()
        log(f"candidate frame loaded: {len(inf):,} rows, {len(feats)} features")
        if "2" in PARTS:
            part2(inf, feats, truth)
            gc.collect()
        if "3" in PARTS:
            part3(inf, feats, truth)
