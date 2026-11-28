"""E29: new-brand cold start. Score the held-out index group's departments, 7 windows.

Usage: python brand_eval.py <held-out dump dir (<group>_w<i>.npz)> <normal E18a dump dir (win<i>.npz)> <out md> G1 G2 ...
For each held-out group G: the model trained without G (no train launches, no transactions, no launch history of G),
the normal model that saw G, and the naive sort, on G's departments (harness rule, >= 30 test launches).
Score = mean units captured W=1..3; W0 = units captured before launch.
"""
import os
import sys

import numpy as np
import pandas as pd

DH, DN, OUT, groups = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
A = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"), columns=["index_group_no", "index_group_name"])
GN = A.drop_duplicates("index_group_no").set_index("index_group_no")["index_group_name"]


def uc(y, grp, p):
    num = den = 0.0
    for _, idx in pd.Series(y).groupby(grp).groups.items():
        idx = np.asarray(idx)
        k = max(1, int(len(idx) * 0.1))
        num += y[idx][np.argsort(-p[idx], kind="stable")[:k]].sum(); den += np.sort(y[idx])[::-1][:k].sum()
    return num / den


lines = ["# E29: new-brand cold start (index group held out of training; E18a recipe, seed 0, 7 windows)", "",
         "| held-out group | departments scored / window | winners / window | naive | model, group never seen | "
         "model, group seen | unseen - naive (windows up) | unseen - seen | W=0 unseen | W=0 seen |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for G in groups:
    rows = []
    for wi in range(7):
        h = np.load(os.path.join(DH, f"{G.lower()}_w{wi}.npz"), allow_pickle=True)
        n = np.load(os.path.join(DN, f"win{wi}.npz"), allow_pickle=True)
        assert (h["ids"] == n["ids"]).all()
        m = h["scored"] & (h["index_group_name"] == G)
        y, grp = h["y"][m], h["grp"][m]
        r = {"depts": len(np.unique(grp)), "winners": sum(max(1, int((grp == g).sum() * 0.1)) for g in np.unique(grp))}
        for name, z in (("unseen", h), ("seen", n)):
            r[name] = np.mean([uc(y, grp, z[f"p{W}"][m]) for W in (1, 2, 3)])
            r[f"w0_{name}"] = uc(y, grp, z["p0"][m])
        r["naive"] = np.mean([uc(y, grp, h[f"naive{W}"][m]) for W in (1, 2, 3)])
        rows.append(r)
    R = pd.DataFrame(rows)
    M = R.mean()
    lines.append(f"| {G} | {M['depts']:.0f} | {M['winners']:.0f} | {M['naive']:.3f} | {M['unseen']:.3f} | "
                 f"{M['seen']:.3f} | {M['unseen'] - M['naive']:+.3f} ({int((R['unseen'] > R['naive']).sum())}/7) | "
                 f"{M['unseen'] - M['seen']:+.3f} ({int((R['unseen'] > R['seen']).sum())}/7 up) | "
                 f"{M['w0_unseen']:.3f} | {M['w0_seen']:.3f} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
