"""Offline ensemble of two models' diag_dump outputs (same windows, same seed): rank-level and log-level blends.

Usage: python ens_grid.py <dump dir A> <dump dir B>
Blend per department: rank = w * pct_rank(A) + (1 - w) * pct_rank(B); log = w * A + (1 - w) * B (log predictions).
Score = mean over W=1..3 of units_captured, per window. Leave-one-window-out picks w on 6 windows, scores the 7th.
"""
import os
import sys

import numpy as np
import pandas as pd

DA, DB = sys.argv[1], sys.argv[2]
GRID = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def uc(p, y, grp):
    num = den = 0.0
    for _, idx in pd.Series(y).groupby(grp).groups.items():
        idx = np.asarray(idx)
        k = max(1, int(len(idx) * 0.1))
        num += y[idx][np.argsort(-p[idx], kind="stable")[:k]].sum()
        den += np.sort(y[idx])[::-1][:k].sum()
    return num / den


wins = []
for wi in range(7):
    a, b = (np.load(os.path.join(d, f"win{wi}.npz"), allow_pickle=True) for d in (DA, DB))
    s = a["scored"]
    w = {"y": a["y"][s], "grp": a["grp"][s]}
    for W in (1, 2, 3):
        pa, pb = a[f"p{W}"][s], b[f"p{W}"][s]
        w[f"a{W}"], w[f"b{W}"] = pa, pb
        w[f"ra{W}"] = pd.Series(pa).groupby(w["grp"]).rank(pct=True).values
        w[f"rb{W}"] = pd.Series(pb).groupby(w["grp"]).rank(pct=True).values
    wins.append(w)

for kind in ("rank", "log"):
    S = np.array([[np.mean([uc(wt * (w[f"ra{W}"] if kind == "rank" else w[f"a{W}"])
                               + (1 - wt) * (w[f"rb{W}"] if kind == "rank" else w[f"b{W}"]), w["y"], w["grp"])
                            for W in (1, 2, 3)]) for w in wins] for wt in GRID])
    base = S[GRID.index(1.0)]   # model A alone
    print(f"{kind} blend, w = weight on A (A alone = {base.mean():.4f}):")
    for wt, row in zip(GRID, S):
        print(f"  w={wt:.1f}: {row.mean():.4f}  vs A {row.mean() - base.mean():+.4f}  falls {(row < base).sum()}/7  "
              + " ".join(f"{x - y:+.3f}" for x, y in zip(row, base)))
    loo = []
    for k in range(7):
        j = int(np.argmax(S[:, [i for i in range(7) if i != k]].mean(1)))
        loo.append((GRID[j], S[j, k] - base[k]))
    print(f"  LOO: " + " ".join(f"w={g} {d:+.4f}" for g, d in loo)
          + f"  mean {np.mean([d for _, d in loo]):+.4f}, falls {sum(d < 0 for _, d in loo)}/7")
