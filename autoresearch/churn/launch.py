"""C74: launch-audience targeting, and C75: does a launch email pay?

A launch = an article's first sale day f. For the launches of a 28-day window [R, R + 28), rank the customers active
at R (a purchase in the 180 days before R) by how likely they are to buy the article in [f, f + 14). Every feature
uses data before R only; the article side uses what is known at launch (department, product type, colour, its price
on the first sale day, its CLIP image embedding).
Rankers (scored on all active customers):
  department's frequent buyers   the baseline: the customer's items in the launch's department (365 days)
  product-type buyers            the same for the product type
  CLIP taste                     cosine between the customer's mean image embedding (PCA 64) and the launch's
  learned re-ranker              LightGBM on candidates (top customers by department, product type and CLIP):
                                 department / product-type / colour counts and shares, price gap (log launch price
                                 vs the customer's mean), CLIP cosine, recency, purchase days, trailing spend, online
                                 share, BG/NBD P(churn). Trained on the launches of [R - 56, R - 28) with features at
                                 R - 56 (their 14-day outcome ends before R).
Scores: buyers in the top N per launch (hit rate = buyers / N) and the share of the launch's first-14-day buyers
(among active customers) they hold, pooled over launches.
C75: a launch email to the top N lifting their purchase probability by 10% / 20% relative adds lift x (buyers in the
top N) early units; the effect on the day-1 count (the early-winner signal) is estimated from day-1 units per launch.

usage: launch.py [--data hm|villoid] [--launches 200] [--out analysis_launch.md]
"""
import argparse
import os
import sys
import time

import numpy as np
import lightgbm as lgb
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

OUT = []
FEATS = ["dept_cnt", "dept_share", "ptype_cnt", "ptype_share", "colour_share", "price_gap", "clip", "recency",
         "n_days", "trail", "online", "bg_p_churn", "items", "dept_90", "ptype_90"]


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


class Catalog:
    def __init__(self, tx):
        art = cp._articles().sort_values("article_id")
        self.aid = art.article_id.values.astype(np.int64)
        na = len(self.aid)
        self.dept = art.department_no.astype("category").cat.codes.values.astype(np.int64)
        self.ptype = art.product_type_no.astype("category").cat.codes.values.astype(np.int64)
        self.colour = art.perceived_colour_master_id.astype("category").cat.codes.values.astype(np.int64)
        self.nd, self.npt, self.nc = self.dept.max() + 1, self.ptype.max() + 1, self.colour.max() + 1
        ai = np.searchsorted(self.aid, tx.art)
        self.ai = ai
        first = np.full(na, 1 << 20, np.int64)
        for s in range(0, len(tx), 4_000_000):
            np.minimum.at(first, ai[s:s + 4_000_000], tx.day[s:s + 4_000_000].astype(np.int64))
        self.first = first
        # launch price: median price on the first sale day
        on_first = tx.day.astype(np.int64) == first[ai]
        r = np.nonzero(on_first)[0]
        o = np.lexsort((tx.price[r], ai[r]))
        ra, rp = ai[r][o], tx.price[r][o]
        st = np.r_[0, np.nonzero(np.diff(ra))[0] + 1]
        cnt = np.diff(np.r_[st, len(ra)])
        self.price0 = np.full(na, np.nan, np.float32)
        self.price0[ra[st]] = rp[st + (cnt - 1) // 2]
        import pyarrow.parquet as pq
        t = pq.read_table(os.path.expanduser("~/.cache/hm/clip_vitb32.parquet"))
        E = np.zeros((na, 512), np.float32)
        ci = np.searchsorted(self.aid, t.column("article_id").to_numpy().astype(np.int64))
        for j in range(512):
            E[ci, j] = t.column(f"e{j}").to_numpy()
        self.has = np.zeros(na, bool)
        self.has[ci] = True
        self.E = E

    def pca(self, tx, R, k=64):
        a0, a1 = np.searchsorted(tx.day, [R - 365, R])
        sold = np.zeros(len(self.aid), bool)
        sold[np.unique(self.ai[a0:a1])] = True
        m = sold & self.has
        mu = self.E[m].mean(0)
        Xc = self.E[m] - mu
        _, V = np.linalg.eigh(Xc.T @ Xc / len(Xc))
        V = V[:, ::-1][:, :k]
        P = ((self.E - mu) @ V).astype(np.float32)
        P[~self.has] = 0
        P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-6)
        return P


def state(tx, C, R, P):
    """Customer side at R for the customers active in the 180 days before R."""
    import churn_train as ct
    a0, a1 = np.searchsorted(tx.day, [R - 180, R])
    ids = np.unique(tx.cid[a0:a1])
    b0, b1 = np.searchsorted(tx.day, [R - 365, R])
    n = int(tx.cid.max()) + 1
    pos = np.full(n, -1, np.int64)
    pos[ids] = np.arange(len(ids))
    p = pos[tx.cid[b0:b1]]
    k = p >= 0
    p, ai = p[k], C.ai[b0:b1][k]
    dy, pr, ch = tx.day[b0:b1][k].astype(np.int64), tx.price[b0:b1][k].astype(np.float64), tx.ch[b0:b1][k]
    m = len(ids)
    one = np.ones(len(p), np.float32)
    rec = dy >= R - 90
    S = {"dept": sp.csc_matrix((one, (p, C.dept[ai])), shape=(m, C.nd)),
         "ptype": sp.csc_matrix((one, (p, C.ptype[ai])), shape=(m, C.npt)),
         "colour": sp.csc_matrix((one, (p, C.colour[ai])), shape=(m, C.nc)),
         "dept90": sp.csc_matrix((one[rec], (p[rec], C.dept[ai[rec]])), shape=(m, C.nd)),
         "ptype90": sp.csc_matrix((one[rec], (p[rec], C.ptype[ai[rec]])), shape=(m, C.npt))}
    items = np.bincount(p, minlength=m).astype(np.float64)
    last = np.full(m, -1, np.int64)
    np.maximum.at(last, p, dy)
    taste = np.zeros((m, P.shape[1]), np.float32)
    hi = np.nonzero(C.has[ai])[0]
    for s in range(0, len(hi), 200_000):
        sel = hi[s:s + 200_000]
        np.add.at(taste, p[sel], P[ai[sel]])
    taste /= np.maximum(np.linalg.norm(taste, axis=1, keepdims=True), 1e-6)
    c0, c1 = np.searchsorted(tx.day, [R - 180, R])
    trail = np.bincount(np.maximum(pos[tx.cid[c0:c1]], 0), weights=tx.price[c0:c1] * (pos[tx.cid[c0:c1]] >= 0),
                        minlength=m)
    nd = np.bincount(np.unique(p * 1024 + (dy - (R - 400))) // 1024, minlength=m).astype(np.float64)
    bg_names, bgX = ct.bg_features(tx, R, ids.astype(np.int32), np.random.default_rng(0))
    return dict(ids=ids, S=S, items=items, recency=(R - last).astype(np.float64), taste=taste, trail=trail, n_days=nd,
                online=np.bincount(p, weights=(ch == 2).astype(np.float64), minlength=m) / np.maximum(items, 1),
                logp=np.bincount(p, weights=np.log(np.maximum(pr, 1e-6)), minlength=m) / np.maximum(items, 1),
                bg=bgX[:, bg_names.index("bg_p_churn")].astype(np.float64), pos=pos)


def buyers(tx, C, st, a, f):
    """Positions (in st's active customers) of those who bought article a in [f, f + 14)."""
    b0, b1 = np.searchsorted(tx.day, [f, f + 14])
    rows = np.nonzero(C.ai[b0:b1] == a)[0] + b0
    q = st["pos"][tx.cid[rows]]
    return np.unique(q[q >= 0])


def buyers3(tx, C, st, a, f):
    """Active customers who bought article a in its first 3 days [f, f + 3)."""
    b0, b1 = np.searchsorted(tx.day, [f, f + 3])
    rows = np.nonzero(C.ai[b0:b1] == a)[0] + b0
    q = st["pos"][tx.cid[rows]]
    return np.unique(q[q >= 0])


def launch_scores(C, st, a, P):
    col = lambda nm, j: np.asarray(st["S"][nm][:, j].todense()).ravel()      # noqa: E731
    dc, pc_, cc = col("dept", C.dept[a]), col("ptype", C.ptype[a]), col("colour", C.colour[a])
    d90, p90 = col("dept90", C.dept[a]), col("ptype90", C.ptype[a])
    clip = st["taste"] @ P[a] if C.has[a] else np.zeros(len(st["ids"]))
    tie = 1e-4 * st["n_days"] / (1 + st["n_days"].max())
    return {"department's frequent buyers": dc + tie, "product-type buyers": pc_ + tie, "CLIP taste": clip,
            "department, last 90 days": d90 + 0.01 * dc + tie}, (dc, pc_, cc, clip, d90, p90)


def pair_feats(C, st, a, idx, raw):
    dc, pc_, cc, clip, d90, p90 = raw
    it = np.maximum(st["items"][idx], 1)
    gap = np.abs(np.log(max(float(C.price0[a]), 1e-6)) - st["logp"][idx])
    return np.column_stack([dc[idx], dc[idx] / it, pc_[idx], pc_[idx] / it, cc[idx] / it, gap, clip[idx],
                            st["recency"][idx], st["n_days"][idx], st["trail"][idx], st["online"][idx],
                            st["bg"][idx], st["items"][idx], d90[idx], p90[idx]]).astype(np.float32)


def candidates(scores, n_each):
    return np.unique(np.concatenate([np.argpartition(-s, min(n_each, len(s) - 1))[:n_each] for s in scores.values()]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    a.add_argument("--launches", type=int, default=200)
    a.add_argument("--dates", nargs="*", default=cp.TEST_DATES)
    a.add_argument("--out", default="")
    a.add_argument("--report", action="store_true")
    x = a.parse_args()
    cp._watchdog(585)
    t0 = time.time()
    Ns = (1000, 5000)
    if x.data == "villoid":
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
        Ns = (100, 500)
    n_cand = 4 * Ns[1] // 2
    store = os.path.join(HERE, ".cache", f"launch_{x.data}")
    os.makedirs(store, exist_ok=True)
    if x.report:
        return report(store, Ns, x)
    tx = cp._load("full")
    C = Catalog(tx)
    print(f"catalog ready, {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(0)
    names = NAMES
    for d in x.dates:
        res = {nm: {N: [0, 0] for N in Ns} for nm in names}         # hits, N x launches
        tot_buyers, nl, day1, email = 0, 0, [], {N: [] for N in Ns}
        R = cp.day(d)
        P = C.pca(tx, R)
        st_tr, st_te = state(tx, C, R - 56, P), state(tx, C, R, P)
        # training launches [R - 56, R - 28)
        L_tr = np.nonzero((C.first >= R - 56) & (C.first < R - 28))[0]
        L_tr = rng.choice(L_tr, min(len(L_tr), x.launches), replace=False)
        Xs, ys = [], []
        for art_ in L_tr:
            sc, raw = launch_scores(C, st_tr, art_, P)
            cand = candidates(sc, n_cand)
            b = buyers(tx, C, st_tr, art_, int(C.first[art_]))
            yy = np.isin(cand, b)
            keep = np.r_[np.nonzero(yy)[0], rng.choice(np.nonzero(~yy)[0], min(3000, int((~yy).sum())), replace=False)]
            Xs.append(pair_feats(C, st_tr, art_, cand[keep], raw))     # all buyers + 3,000 sampled non-buyers
            ys.append(yy[keep].astype(np.int8))
        model = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                               feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=cp.NUM_THREADS,
                               seed=0, verbose=-1, deterministic=True, force_row_wise=True),
                          lgb.Dataset(np.vstack(Xs), np.concatenate(ys), feature_name=FEATS), 300)
        del Xs, ys
        L_te = np.nonzero((C.first >= R) & (C.first < R + 28))[0]
        L_te = rng.choice(L_te, min(len(L_te), x.launches), replace=False)
        for art_ in L_te:
            f = int(C.first[art_])
            b = buyers(tx, C, st_te, art_, f)
            sc, raw = launch_scores(C, st_te, art_, P)
            cand = candidates(sc, n_cand)
            s_l = np.full(len(st_te["ids"]), -np.inf)
            s_l[cand] = model.predict(pair_feats(C, st_te, art_, cand, raw))
            s_l = np.where(np.isfinite(s_l), s_l, -1e9 + sc["department's frequent buyers"])
            sc["learned re-ranker"] = s_l
            bset = np.zeros(len(st_te["ids"]), bool)
            bset[b] = True
            for nm in names:
                for N in Ns:
                    top = np.argpartition(-sc[nm], min(N, len(bset) - 1))[:N]
                    res[nm][N][0] += int(bset[top].sum())
                    res[nm][N][1] += N
            tot_buyers += len(b)
            nl += 1
            # C75: units in days 1-3 (all customers; the early-winner loop's signal) and the email audience's buyers
            r0, r1 = np.searchsorted(tx.day, [f, f + 3])
            n3 = int((C.ai[r0:r1] == art_).sum())
            b3 = np.zeros(len(bset), bool)
            b3[buyers3(tx, C, st_te, art_, f)] = True
            day1.append(n3)
            for N in Ns:
                topN = np.argpartition(-sc["learned re-ranker"], min(N, len(bset) - 1))[:N]
                email[N].append((n3, int(bset[topN].sum()), len(b), int(b3[topN].sum())))
        import json
        json.dump({"res": {nm: {str(N): v for N, v in r.items()} for nm, r in res.items()}, "buyers": tot_buyers,
                   "launches": nl, "day1": day1, "email": {str(N): v for N, v in email.items()},
                   "active": int(len(st_te["ids"]))}, open(os.path.join(store, f"{d}.json"), "w"))
        print(f"  {d}: {len(st_te['ids']):,} active customers, {len(L_te)} launches, {time.time() - t0:.0f}s",
              flush=True)
    print(f"done in {time.time() - t0:.0f}s, peak {max(cp._PEAK[0], cp._rss_gb()):.2f} GB")


NAMES = ["department's frequent buyers", "department, last 90 days", "product-type buyers", "CLIP taste",
         "learned re-ranker"]


def report(store, Ns, x):
    import json
    runs = [json.load(open(os.path.join(store, f"{d}.json"))) for d in cp.TEST_DATES
            if os.path.exists(os.path.join(store, f"{d}.json"))]
    names = NAMES
    res = {nm: {N: [sum(r["res"][nm][str(N)][0] for r in runs), sum(r["res"][nm][str(N)][1] for r in runs)]
                for N in Ns} for nm in names}
    tot_buyers, nl = sum(r["buyers"] for r in runs), sum(r["launches"] for r in runs)
    day1 = [v for r in runs for v in r["day1"]]
    email = {N: [v for r in runs for v in r["email"][str(N)]] for N in Ns}
    active = np.mean([r["active"] for r in runs])
    label = "Villoid replica" if x.data == "villoid" else "H&M"
    say(f"# C74: launch-audience targeting ({label})\n")
    say(f"{nl} launches ({len(runs)} 28-day windows, up to {x.launches} each); {active:,.0f} active customers per "
        f"window; {tot_buyers:,} first-14-day buyers among them ({tot_buyers / max(nl, 1):.1f} per launch). A random "
        f"top {Ns[0]:,} would hold {Ns[0] / active:.2%} of the buyers.\n")
    say("| ranker | " + " | ".join(f"hit rate, top {N:,}" for N in Ns) + " | " +
        " | ".join(f"share of the launch's buyers in the top {N:,}" for N in Ns) + " |")
    say("|---|" + "---|" * (2 * len(Ns)))
    for nm in names:
        say(f"| {nm} | " + " | ".join(f"{res[nm][N][0] / res[nm][N][1]:.2%}" for N in Ns) + " | " +
            " | ".join(f"{res[nm][N][0] / max(tot_buyers, 1):.1%}" for N in Ns) + " |")
    say("\n# C75: does a launch email pay?\n")
    d1 = np.array(day1)
    say(f"Units in a launch's first 3 days (all customers; the early-winner signal): median {np.median(d1):.0f}, "
        f"mean {d1.mean():.1f}; {(d1 <= 1).mean():.0%} of launches sell one unit or none in that time.\n")
    say("Email to the top N of the learned ranker on launch day; the lift raises their purchase probability by 10% "
        "or 20% relative. Extra early units = lift × the audience's own buyers. Noise of the 3-day count = 1/√n "
        "(median over launches that sold in days 1–3).\n")
    say("| email audience | lift | extra buyers in 14 days per launch | as a share of the launch's 14-day buyers | "
        "extra units in days 1–3 per launch | 3-day count noise: before → after |")
    say("|---|---|---|---|---|---|")
    for N in Ns:
        e = np.array(email[N], dtype=np.float64)
        for lift in (0.10, 0.20):
            extra, extra3 = lift * e[:, 1], lift * e[:, 3]
            ok = e[:, 0] > 0
            se0 = np.median(1 / np.sqrt(e[ok, 0])) if ok.any() else float("nan")
            se1 = np.median(1 / np.sqrt(e[ok, 0] + extra3[ok])) if ok.any() else float("nan")
            say(f"| top {N:,} | {lift:.0%} | {extra.mean():.2f} | {extra.sum() / max(e[:, 2].sum(), 1):.1%} | "
                f"{extra3.mean():.2f} | {se0:.3f} → {se1:.3f} |")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
