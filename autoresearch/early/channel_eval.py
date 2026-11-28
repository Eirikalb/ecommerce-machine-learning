"""E88 / E89: how much of the edge is H&M's own store rollout? On window_dump.py --rollout outputs (normal target).

Usage: python channel_eval.py <dump dir> <pattern e.g. ch_k0_w{}.npz> <out markdown>
E88: strata of the scored test launches: in stores already (a store sale in days 1-3) vs online-only in days 1-3.
     Within each stratum, products are ranked within their department (departments with >= 10 launches in the
     stratum); units captured (mean of days 1-3), model vs naive.
E89: rollout = online-only in days 1-3 and a first store sale in days 7-20. AUC of a classifier trained on train
     launches (day 1-3 features). Then the edge (all scored launches) with rolled-out launches excluded, and with
     their weeks 2-8 store units removed from the outcome.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

D, PAT, OUT = sys.argv[1:4]


def score(z, mask, y, min_n=10):
    grp = z["grp"]
    vc = pd.Series(grp[mask]).value_counts()
    m = mask & (pd.Series(grp).map(vc).fillna(0).values >= min_n)
    res = {}
    for src in ("p", "naive"):
        v = []
        for W in (1, 2, 3):
            num = den = 0.0
            for _, ix in pd.Series(np.where(m)[0]).groupby(grp[m]).groups.items():
                ix = np.where(m)[0][np.asarray(ix)] if False else np.asarray(pd.Series(np.where(m)[0]).loc[ix])
                k = max(1, int(len(ix) * 0.1))
                num += y[ix][np.argsort(-z[f"{src}{W}"][ix], kind="stable")[:k]].sum()
                den += np.sort(y[ix])[::-1][:k].sum()
            v.append(num / den)
        res[src] = np.mean(v)
    return res["p"], res["naive"], int(m.sum())


rows, aucs = [], []
for w in range(7):
    z = dict(np.load(os.path.join(D, PAT.format(w)), allow_pickle=True))
    s = z["scored"]
    y = z["y"]
    instore = z["store_early"] > 0
    rolled = (~instore) & (z["y_store_7_20"] > 0)
    r = {"window": w, "share_instore": instore[s].mean(), "share_rolled": rolled[s].mean(),
         "units_instore": y[s & instore].sum() / y[s].sum()}
    r["all_m"], r["all_n"], _ = score(z, s, y)
    r["in_m"], r["in_n"], r["in_n_launch"] = score(z, s & instore, y)
    r["on_m"], r["on_n"], r["on_n_launch"] = score(z, s & ~instore, y)
    r["excl_m"], r["excl_n"], _ = score(z, s & ~rolled, y)
    y2 = np.where(rolled, z["y_online"], y)
    r["strip_m"], r["strip_n"], _ = score(z, s, y2)
    b = s & ~instore
    if b.sum() > 50 and 0 < (z["y_store_7_20"][b] > 0).mean() < 1:
        aucs.append(roc_auc_score(z["y_store_7_20"][b] > 0, z["p_rollout"][b]))
    win = np.zeros(len(y), bool)
    for _, ix in pd.Series(np.where(s)[0]).groupby(z["grp"][s]).groups.items():
        ix = np.asarray(pd.Series(np.where(s)[0]).loc[ix])
        win[ix[np.argsort(-y[ix], kind="stable")[:max(1, int(len(ix) * 0.1))]]] = True
    r["rolled_among_winners"] = rolled[win].mean()
    r["rolled_among_rest"] = rolled[s & ~win].mean()
    rows.append(r)
R = pd.DataFrame(rows)
M = R.mean()
f = lambda a, b: f"{M[a]:.3f} | {M[b]:.3f} | {M[a] - M[b]:+.3f} ({int((R[a] > R[b]).sum())}/7)"  # noqa: E731
lines = ["# E88 / E89: the model's edge and H&M's store rollout (full H&M, seed 0, 7 windows)", "",
         f"Scored launches with a store sale in days 1-3: {M['share_instore']:.0%} (holding {M['units_instore']:.0%} of "
         f"weeks 2-8 units). Online-only in days 1-3 and then a first store sale in days 7-20 ('rolled out'): "
         f"{M['share_rolled']:.0%} of launches; among department winners {M['rolled_among_winners']:.0%}, among the "
         f"rest {M['rolled_among_rest']:.0%}.", "",
         "| set | model | naive | edge (windows up) |", "|---|---|---|---|",
         f"| all scored launches | {f('all_m', 'all_n')} |",
         f"| E88: already in stores in days 1-3 (ranked among themselves) | {f('in_m', 'in_n')} |",
         f"| E88: online-only in days 1-3 (ranked among themselves) | {f('on_m', 'on_n')} |",
         f"| E89: excluding launches later rolled out to stores | {f('excl_m', 'excl_n')} |",
         f"| E89: rolled-out launches' store units removed from the outcome | {f('strip_m', 'strip_n')} |", "",
         f"E89 rollout classifier (online-only in days 1-3 -> first store sale in days 7-20), AUC on test launches: "
         f"{np.mean(aucs):.3f} (per window {', '.join(f'{x:.2f}' for x in aucs)})."]
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
