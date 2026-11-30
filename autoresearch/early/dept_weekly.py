"""E112: margin gain by department size (E98) on real weekly sales, over replica samples.

Usage: python dept_weekly.py <out markdown> <plan dir>:<data dir> [<plan dir>:<data dir> ...]
All test launches of departments with >= 3 launches in the window (as dept_size.py). Two set-ups:
  even weeks, E47 shares (rule of thumb 90%, model 70%), 2-week reorders - reproduces E98;
  each launch's own weekly sales at the E108 best shares: both 90% with 2-week reorders, both 100% with 4-week.
Flat valuation (price 1, cost 0.40, outlet 0.20). Ranges: min-max over samples of the per-sample gain.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

OUT = sys.argv[1]
PAIRS = [a.split(":") for a in sys.argv[2:]]
SETUPS = [("even weeks, 90% / 70%, 2 weeks", "even", 0.9, 0.7, 3),
          ("own weeks, 90% / 90%, 2 weeks", "own", 0.9, 0.9, 3),
          ("own weeks, 100% / 100%, 4 weeks", "own", 1.0, 1.0, 5)]


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def season(Dw, I, R, arrive):
    rem, val = I.copy(), np.zeros(len(I))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, Dw[:, wk - 1]); val += x; rem -= x
    return (val + 0.2 * rem).sum() - 0.4 * (I.sum() + R.sum())


rows = []
for si, (D, DATA) in enumerate(PAIRS):
    tx = pd.read_parquet(os.path.join(os.path.expanduser(DATA), "transactions.parquet"), columns=["t_dat", "article_id"])
    tx["day"] = (pd.to_datetime(tx["t_dat"]) - pd.to_datetime(tx["t_dat"]).min()).dt.days
    fd = tx.groupby("article_id")["day"].min()
    tx["aw"] = (tx["day"] - tx["article_id"].map(fd)) // 7
    wkc = (tx[(tx["aw"] >= 1) & (tx["aw"] <= 7)].groupby(["article_id", "aw"]).size().unstack(fill_value=0)
           .reindex(columns=range(1, 8), fill_value=0))
    for w in range(7):
        f = os.path.join(D, f"plan{w}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        grp = z["grp"]
        for g, ix in pd.Series(np.arange(len(grp))).groupby(grp).groups.items():
            ix = np.asarray(ix)
            n = len(ix)
            y = z["y"][ix].astype(float); V = y.sum()
            if n < 3 or V <= 0:
                continue
            Yw = wkc.reindex(z["ids"][ix]).fillna(0).values.astype(float)
            tot = Yw.sum(1)
            shapes = {"even": np.repeat(y[:, None] / 7, 7, axis=1),
                      "own": np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / 7)}
            for lab, shp, fn, fm, arr in SETUPS:
                In, Rn = split(fn * V, np.ones(n)), split((1 - fn) * V, z["naive2"][ix])
                Im = split(fm * V, np.expm1(z["p0"][ix]))
                short = np.maximum(poisson.ppf(0.6, np.maximum(split(V, np.exp(z["p2"][ix])), 1e-6)) - Im, 0)
                Rm = split((1 - fm) * V, short if short.sum() > 0 else np.exp(z["p2"][ix]))
                rows.append({"sample": si, "window": w, "setup": lab, "n": n, "max": 0.6 * V,
                             "naive": season(shapes[shp], In, Rn, arr), "model": season(shapes[shp], Im, Rm, arr)})
R = pd.DataFrame(rows)
R["bucket"] = pd.cut(R["n"], [2, 14, 29, 10000], labels=["3-14 launches", "15-29", "30+"])
S = R.groupby(["setup", "bucket", "sample"], observed=True)[["max", "naive", "model"]].sum()
S["gain"] = 100 * (S["model"] - S["naive"]) / S["max"]
share = R[R["setup"] == SETUPS[0][0]].groupby("bucket", observed=True)["max"].sum() / R[R["setup"] == SETUPS[0][0]]["max"].sum()
lines = [f"# E112: margin gain by department size on real weekly sales (Villoid replica, {len(PAIRS)} samples x 7 windows)",
         "", "| department size | share of demand | " + " | ".join(s[0] for s in SETUPS) + " |",
         "|---|---|" + "---|" * len(SETUPS)]
for b in ["3-14 launches", "15-29", "30+"]:
    cells = []
    for lab, *_ in SETUPS:
        v = S.loc[(lab, b)]["gain"]
        cells.append(f"{v.mean():+.1f} ({v.min():+.1f} to {v.max():+.1f})")
    lines.append(f"| {b} | {share[b]:.0%} | " + " | ".join(cells) + " |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
