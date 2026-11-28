"""E33: do brand-relative features help a new brand? Held-out group at k = 0 and 12 weeks, with (E33a) and without
(E29 / E32 dumps) the brand-relative features, windows 1/3/5/6, the group's departments.

Usage: python brel_compare.py <E33 dir> <E32 onboard dir> <E29 brand dir> <out md>
"""
import os
import sys

import numpy as np
import pandas as pd

DN, DO, DB, OUT = sys.argv[1:5]
WINS = [1, 3, 5, 6]


def uc(y, grp, p):
    num = den = 0.0
    for _, idx in pd.Series(y).groupby(grp).groups.items():
        idx = np.asarray(idx)
        k = max(1, int(len(idx) * 0.1))
        num += y[idx][np.argsort(-p[idx], kind="stable")[:k]].sum(); den += np.sort(y[idx])[::-1][:k].sum()
    return num / den


lines = ["# E33: brand-relative features for a new brand (windows 1/3/5/6, seed 0)", "",
         "| brand | weeks of brand history | without brand-relative features | with (E33a) | change | windows up |",
         "|---|---|---|---|---|---|"]
for G in ("Ladieswear", "Divided"):
    for k in (0, 12):
        a, b = [], []
        for w in WINS:
            old = np.load(os.path.join(DB, f"{G.lower()}_w{w}.npz") if k == 0 else
                          os.path.join(DO, f"{G.lower()}_k{k}_w{w}.npz"), allow_pickle=True)
            new = np.load(os.path.join(DN, f"{G.lower()}_k{k}_w{w}.npz"), allow_pickle=True)
            m = old["scored"] & (old["index_group_name"] == G)
            y, grp = old["y"][m], old["grp"][m]
            a.append(np.mean([uc(y, grp, old[f"p{W}"][m]) for W in (1, 2, 3)]))
            b.append(np.mean([uc(y, grp, new[f"p{W}"][m]) for W in (1, 2, 3)]))
        a, b = np.array(a), np.array(b)
        lines.append(f"| {G} | {k} | {a.mean():.3f} | {b.mean():.3f} | {b.mean() - a.mean():+.3f} | {(b > a).sum()}/4 |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
