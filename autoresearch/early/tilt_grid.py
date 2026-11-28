"""E12 offline: score p_W + b * log1p(naive_W) on diag_dump.py outputs (I1 predictions, seed 0) for a grid of b,
optionally per product-type group. Leave-one-window-out: pick b on 6 windows, score the 7th, so the tuned number
is honest.

Usage: python tilt_grid.py <dump dir> [by]   by = none | ptype (separate b for dresses vs the rest)
"""
import os
import sys

import numpy as np
import pandas as pd

D = sys.argv[1]
BY = sys.argv[2] if len(sys.argv) > 2 else "none"
GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0]
DRESS = 265   # product_type_no of "Dress"


def uc(p, y, grp):
    num = den = 0.0
    for _, idx in pd.Series(y).groupby(grp).groups.items():
        idx = np.asarray(idx)
        k = max(1, int(len(idx) * 0.1))
        yi, pi = y[idx], p[idx]
        den += np.sort(yi)[::-1][:k].sum()
        num += yi[np.argsort(-pi, kind="stable")[:k]].sum()
    return num / den


wins = []
for wi in range(7):
    z = np.load(os.path.join(D, f"win{wi}.npz"), allow_pickle=True)
    s = z["scored"]
    wins.append({k: z[k][s] for k in ("y", "grp", "product_type", "p1", "p2", "p3", "naive1", "naive2", "naive3")})


def score(w, b, bd):
    tot = 0.0
    for W in (1, 2, 3):
        bb = np.where(w["product_type"] == DRESS, bd, b)
        tot += uc(w[f"p{W}"] + bb * np.log1p(w[f"naive{W}"]), w["y"], w["grp"])
    return tot / 3


pairs = [(b, b) for b in GRID] if BY == "none" else [(b, bd) for b in GRID for bd in GRID]
S = np.array([[score(w, b, bd) for w in wins] for b, bd in pairs])   # pairs x windows
print("grid (mean over 7 windows, falls vs b=0):")
base = S[0]
for (b, bd), row in zip(pairs, S):
    if BY == "none" or bd in (0.0, 0.25, 0.5, 1.0):
        print(f"  b={b:.2f} dress={bd:.2f}: {row.mean():.4f}  d={row.mean() - base.mean():+.4f}  falls {(row < base).sum()}/7")
loo = []
for k in range(7):
    keep = [i for i in range(7) if i != k]
    j = int(np.argmax(S[:, keep].mean(1)))
    loo.append((k, pairs[j], S[j, k] - base[k]))
print("leave-one-window-out: " + "  ".join(f"w{k} b={p[0]}/{p[1]} {d:+.4f}" for k, p, d in loo))
print(f"LOO mean gain {np.mean([d for *_, d in loo]):+.4f}, falls {sum(d < 0 for *_, d in loo)}/7")
