"""E98: where the margin gain sits by department size, on the Villoid replica plan dumps.

Usage: python dept_size.py <plan dump dir> <out markdown>
All test launches of departments with >= 3 launches in the window (not only the scored >= 15). E47 set-up: naive
pre-buys 90% evenly and reorders by units sold in 2 days; the model pre-buys 70% by the W=0 forecast and reorders by a
Poisson newsvendor (CR 0.6) around the W=2 forecast; reorders arrive 2 weeks later. Margin as % of max, per size bucket.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

D, OUT = sys.argv[1:3]
COST, SALV = 0.40, 0.20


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
    return (val + SALV * rem).sum() - COST * (I.sum() + R.sum())


rows = []
for w in range(7):
    z = np.load(os.path.join(D, f"plan{w}.npz"), allow_pickle=True)
    grp = z["grp"]
    for g, ix in pd.Series(np.arange(len(grp))).groupby(grp).groups.items():
        ix = np.asarray(ix)
        n = len(ix)
        if n < 3:
            continue
        y = z["y"][ix]; V = y.sum()
        if V <= 0:
            continue
        In, Rn = split(0.9 * V, np.ones(n)), split(0.1 * V, z["naive2"][ix])
        Im = split(0.7 * V, np.expm1(z["p0"][ix]))
        short = np.maximum(poisson.ppf(0.6, np.maximum(split(V, np.exp(z["p2"][ix])), 1e-6)) - Im, 0)
        Rm = split(0.3 * V, short if short.sum() > 0 else np.exp(z["p2"][ix]))
        rows.append({"window": w, "n": n, "max": (1 - COST) * V, "naive": season(y, In, Rn, 3), "model": season(y, Im, Rm, 3)})
R = pd.DataFrame(rows)
R["bucket"] = pd.cut(R["n"], [2, 14, 29, 10000], labels=["3-14 launches", "15-29", "30+"])
lines = ["# E98: margin gain by department size (Villoid replica, 2-week reorders, seed 0, 7 windows)", "",
         "| department size (launches per window) | departments | share of demand | naive | model | gain (points) |",
         "|---|---|---|---|---|---|"]
for b, g in R.groupby("bucket", observed=True):
    lines.append(f"| {b} | {len(g) / 7:.0f} per window | {g['max'].sum() / R['max'].sum():.0%} | "
                 f"{100 * g['naive'].sum() / g['max'].sum():.1f}% | {100 * g['model'].sum() / g['max'].sum():.1f}% | "
                 f"{100 * (g['model'].sum() - g['naive'].sum()) / g['max'].sum():+.1f} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
