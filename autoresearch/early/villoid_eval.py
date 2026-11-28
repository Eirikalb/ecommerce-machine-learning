"""E69: score plan_dump.py outputs (any data folder): model vs naive per window, 7-window means.

Usage: python villoid_eval.py <plan dump dir> [label]
Score = mean units captured W=1..3 within department (the dumps' scored departments); W=0 = pre-launch model.
"""
import os
import sys

import numpy as np
import pandas as pd

D = sys.argv[1]
LAB = sys.argv[2] if len(sys.argv) > 2 else D
PAT = sys.argv[3] if len(sys.argv) > 3 else "plan{}.npz"     # e.g. noimg_k0_w{}.npz for batch_dump outputs


def uc_wc(p, y, G):
    num = den = c = nw = 0.0
    for idx in G:
        k = max(1, int(len(idx) * 0.1))
        tt = idx[np.argsort(-y[idx], kind="stable")[:k]]
        pt = idx[np.argsort(-p[idx], kind="stable")[:k]]
        num += y[pt].sum(); den += y[tt].sum(); c += len(np.intersect1d(tt, pt)); nw += k
    return num / den, c / nw


rows = []
for w in range(7):
    if not os.path.exists(os.path.join(D, PAT.format(w))):
        continue
    z = np.load(os.path.join(D, PAT.format(w)), allow_pickle=True)
    s = z["scored"]
    y, grp = z["y"][s], z["grp"][s]
    G = [np.asarray(ix) for ix in pd.Series(grp).groupby(grp).groups.values()]
    r = {"window": w, "launches": int(s.sum()), "depts": len(G), "med_units3": float(np.median(z["naive3"][s])),
         "med_y": float(np.median(y))}
    r["model"] = np.mean([uc_wc(z[f"p{W}"][s], y, G)[0] for W in (1, 2, 3)])
    r["naive"] = np.mean([uc_wc(z[f"naive{W}"][s], y, G)[0] for W in (1, 2, 3)])
    r["w0"], r["w0_wc"] = uc_wc(z["p0"][s], y, G)
    r["wc1"], r["naive_wc1"] = uc_wc(z["p1"][s], y, G)[1], uc_wc(z["naive1"][s], y, G)[1]
    rows.append(r)
R = pd.DataFrame(rows)
print(R.round(3).to_string(index=False))
M = R.mean(numeric_only=True)
print(f"{LAB}: model {M['model']:.4f} naive {M['naive']:.4f} edge {M['model'] - M['naive']:+.4f} "
      f"({int((R['model'] > R['naive']).sum())}/7 up); W0 {M['w0']:.4f} (winner rate {M['w0_wc']:.3f}); "
      f"day-1 winners caught {M['wc1']:.3f} vs naive {M['naive_wc1']:.3f}; scored launches/window {M['launches']:.0f}, "
      f"departments {M['depts']:.0f}; median day 1-3 units {M['med_units3']:.1f}, weeks 2-8 {M['med_y']:.1f}")
