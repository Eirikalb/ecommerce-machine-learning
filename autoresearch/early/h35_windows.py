"""E131b: the holdout's design on the 7 windows. Does a change still win when scored the way the August holdout is?

Usage: python h35_windows.py <out markdown> <label A> <dir A> <label B> <dir B> [<label C> <dir C> ...]
Each dir holds window_dump.py outputs w0.npz .. w6.npz for the 7 rolling windows, made with --horizon 35 (outcome
days 7-34, as on the holdout; the training launches are those whose 35-day outcome had finished). Scoring as
holdout_compare.py / score_npz.py with 10+ articles per department: per W, units captured = weeks 2-5 units of the
model's top 10% per department / those of the true top 10%, pooled over departments; score = mean over W = 1..3.
W=0 the same with p0. Reported: per-window scores, and each model minus the first (A): mean, 95% t-interval over the
7 windows, windows up. No holdout data is read.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

OUT = sys.argv[1]
SPEC = [(sys.argv[i], sys.argv[i + 1]) for i in range(2, len(sys.argv) - 1, 2)]
MIN = 10
WLAB = ["Jun-Jul 2019", "Aug-Sep 2019", "Oct-Nov 2019", "Dec 2019-Jan 2020", "Feb-Mar 2020", "Apr-May 2020",
        "Jun-Jul 2020"]


def score(path):
    z = np.load(path, allow_pickle=True)
    grp = z["grp"]
    vc = pd.Series(grp).value_counts()
    keep = pd.Series(grp).map(vc).fillna(0).values >= MIN
    y, grp = z["y"][keep].astype(float), grp[keep]
    G = [np.asarray(ix) for ix in pd.Series(np.arange(len(y))).groupby(grp).groups.values()]
    out = {}
    for W in (0, 1, 2, 3):
        p = z[f"p{W}"][keep]
        cap = best = 0.0
        for i in G:
            k = max(1, int(len(i) * 0.1))
            cap += y[i[np.argsort(-p[i], kind="stable")[:k]]].sum()
            best += y[i[np.argsort(-y[i], kind="stable")[:k]]].sum()
        out[W] = cap / best
    return (out[1] + out[2] + out[3]) / 3, out[0], int(keep.sum()), len(G), z["ids"][keep]


R = {}
for lab, d in SPEC:
    R[lab] = [score(os.path.join(d, f"w{w}.npz")) for w in range(7)]
base = SPEC[0][0]
for lab in R:
    for w in range(7):
        assert len(R[lab][w][4]) == len(R[base][w][4]) and (R[lab][w][4] == R[base][w][4]).all(), (lab, w)
lines = ["# E131b: the holdout's scoring design on the 7 windows (outcome weeks 2-5, departments with 10+ launches)", "",
         "| window | launches / departments | " + " | ".join(f"{lab}: W1-3 / W0" for lab, _ in SPEC) + " |",
         "|---|---|" + "---|" * len(SPEC)]
for w in range(7):
    lines.append(f"| {WLAB[w]} | {R[base][w][2]} / {R[base][w][3]} | "
                 + " | ".join(f"{R[lab][w][0]:.4f} / {R[lab][w][1]:.4f}" for lab, _ in SPEC) + " |")
lines.append("| **mean** | | " + " | ".join(f"**{np.mean([r[0] for r in R[lab]]):.4f}** / "
                                          f"{np.mean([r[1] for r in R[lab]]):.4f}" for lab, _ in SPEC) + " |")
lines += ["", f"Differences against {base} (95% t-interval over the 7 windows):", "",
          "| model | W1-3 difference | windows up | last two windows | W0 difference | W0 windows up |",
          "|---|---|---|---|---|---|"]
for lab, _ in SPEC[1:]:
    d = np.array([R[lab][w][0] - R[base][w][0] for w in range(7)])
    d0 = np.array([R[lab][w][1] - R[base][w][1] for w in range(7)])
    h, h0 = (stats.t.ppf(0.975, 6) * x.std(ddof=1) / np.sqrt(7) for x in (d, d0))
    lines.append(f"| {lab} | {d.mean():+.4f} [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}] | {(d > 0).sum()}/7 | "
                 f"{d[5:].mean():+.4f} | {d0.mean():+.4f} [{d0.mean() - h0:+.4f}, {d0.mean() + h0:+.4f}] | "
                 f"{(d0 > 0).sum()}/7 |")
lines += ["", "Per-window W1-3 differences:", "", "| model | " + " | ".join(WLAB) + " |", "|---|" + "---|" * 7]
for lab, _ in SPEC[1:]:
    lines.append(f"| {lab} | " + " | ".join(f"{R[lab][w][0] - R[base][w][0]:+.3f}" for w in range(7)) + " |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
