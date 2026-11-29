"""E102: pooled reorders for small departments on the Villoid replica.

Usage: python pool_sim.py <plan dump dir> <data dir (articles.parquet)> <out markdown>
All test launches of departments with >= 3 launches. Each department buys its weeks 2-8 demand (budget fixed per
department, as in E47); pre-buy 70% per department by the W=0 forecast. Small departments (3-14 launches in the
window) with the same product group form a pool if it has >= 30 launches; the pool's reorder budget (the sum of its
departments' 30%) is split across all its launches by the Poisson shortfall (CR 0.6 around the W=2 forecast scaled
to each department's volume, minus the pre-buy), so budget can cross department lines. Other departments reorder as
before. Naive rules unchanged (90% even pre-buy, reorder by 2-day units). 2- and 4-week lead times.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

D, DATA, OUT = sys.argv[1:4]
COST, SALV = 0.40, 0.20
pg = pd.read_parquet(os.path.join(os.path.expanduser(DATA), "articles.parquet"),
                     columns=["article_id", "product_group_name"]).set_index("article_id")["product_group_name"]


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def season(y, I, R, arrive):
    rem, val = I.copy(), np.zeros(len(y))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        s = np.minimum(rem, y / 7); val += s; rem -= s
    return (val + SALV * rem) - COST * (I + R)


res = []
for w in range(7):
    z = np.load(os.path.join(D, f"plan{w}.npz"), allow_pickle=True)
    grp, y = z["grp"], z["y"]
    n_d = pd.Series(grp).map(pd.Series(grp).value_counts()).values
    keep = n_d >= 3
    idx_all = np.where(keep)[0]
    gname = pg.reindex(z["ids"]).fillna("Other").values
    I = np.zeros(len(y)); short = np.zeros(len(y)); Rdept = np.zeros(len(y)); In = np.zeros(len(y)); Rn = np.zeros(len(y))
    dept_pg = {}
    for d, ix in pd.Series(idx_all).groupby(grp[idx_all]).groups.items():
        ix = np.asarray(pd.Series(idx_all).loc[ix]); V = y[ix].sum()
        I[ix] = split(0.7 * V, np.expm1(z["p0"][ix]))
        mu = split(V, np.exp(z["p2"][ix]))
        short[ix] = np.maximum(poisson.ppf(0.6, np.maximum(mu, 1e-6)) - I[ix], 0)
        Rdept[ix] = split(0.3 * V, short[ix] if short[ix].sum() > 0 else np.exp(z["p2"][ix]))
        In[ix], Rn[ix] = split(0.9 * V, np.ones(len(ix))), split(0.1 * V, z["naive2"][ix])
        dept_pg[d] = pd.Series(gname[ix]).mode().iloc[0]
    small = keep & (n_d <= 14)
    Rpool = Rdept.copy()
    pooled = np.zeros(len(y), bool)
    sd = pd.Series({d: p for d, p in dept_pg.items() if (grp == d).sum() <= 14})
    for p, ds in sd.groupby(sd).groups.items():
        m = np.isin(grp, list(ds)) & keep
        if m.sum() < 30:
            continue
        ix = np.where(m)[0]
        Rpool[ix] = split(Rdept[ix].sum(), short[ix] if short[ix].sum() > 0 else np.exp(z["p2"][ix]))
        pooled[ix] = True
    for L in (2, 4):
        a = 1 + L
        for name, (II, RR) in (("naive", (In, Rn)), ("model, per department", (I, Rdept)), ("model, pooled small", (I, Rpool))):
            v = np.zeros(len(y)); v[keep] = season(y[keep], II[keep], RR[keep], a)
            for seg, m in (("small departments", small), ("pooled launches", pooled), ("all departments", keep)):
                res.append({"window": w, "L": L, "rule": name, "seg": seg, "margin": v[m].sum(), "max": 0.6 * y[m].sum()})
R = pd.DataFrame(res).groupby(["L", "seg", "rule"], sort=False)[["margin", "max"]].sum()
R["pct"] = 100 * R["margin"] / R["max"]
lines = ["# E102: pooling small departments' reorders (Villoid replica, seed 0, 7 windows)", "",
         "| lead time | segment | naive | model per department | model pooled | pooling adds (points) |",
         "|---|---|---|---|---|---|"]
for L in (2, 4):
    for seg in ("small departments", "pooled launches", "all departments"):
        r = R.loc[(L, seg)]["pct"]
        lines.append(f"| {L} weeks | {seg} | {r['naive']:.1f}% | {r['model, per department']:.1f}% | "
                     f"{r['model, pooled small']:.1f}% | {r['model, pooled small'] - r['model, per department']:+.2f} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
