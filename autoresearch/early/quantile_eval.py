"""E30: coverage and pinball loss of the P10/P50/P90 forecasts from quantile_dump.py, 7 windows, scored articles.

Usage: python quantile_eval.py <dump dir> <out markdown>
Baseline = per-department quantiles of the train outcomes (no model). Pinball loss in units, mean per article.
"""
import os
import sys

import numpy as np
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]


def pin(y, q, a):
    d = y - q
    return np.mean(np.maximum(a * d, (a - 1) * d))


rows = []
for wi in range(7):
    z = np.load(os.path.join(D, f"q{wi}.npz"), allow_pickle=True)
    s = z["scored"]
    y = z["y"][s]
    for name, cols in (("W=1", ("q10_1", "q50_1", "q90_1")), ("W=2", ("q10_2", "q50_2", "q90_2")),
                       ("no model (dept range)", ("bq10", "bq50", "bq90"))):
        q10, q50, q90 = (np.maximum(z[c][s], 0) for c in cols)
        q10, q90 = np.minimum(q10, q50), np.maximum(q90, q50)      # non-crossing
        rows.append({"window": wi, "forecast": name, "below_p10": np.mean(y < q10), "below_p50": np.mean(y < q50),
                     "below_p90": np.mean(y < q90), "in_80": np.mean((y >= q10) & (y <= q90)),
                     "pin10": pin(y, q10, 0.1), "pin50": pin(y, q50, 0.5), "pin90": pin(y, q90, 0.9),
                     "width_ratio": np.median((q90 + 1) / (q10 + 1)),
                     "rel_width": np.median((q90 - q10) / np.maximum(q50, 1))})
R = pd.DataFrame(rows)
M = R.groupby("forecast").mean(numeric_only=True).reindex(["W=1", "W=2", "no model (dept range)"])
base = M.loc["no model (dept range)"]
lines = ["# E30: forecast ranges for weeks 2-8 units (E18a features, LightGBM quantile, seed 0, 7 windows)", "",
         "| forecast | share below P10 (target 10%) | below P50 (50%) | below P90 (90%) | inside P10-P90 (80%) | "
         "pinball P10 | P50 | P90 | mean pinball vs no model | median P90/P10 (units+1) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for f, r in M.iterrows():
    tot, btot = r[["pin10", "pin50", "pin90"]].sum(), base[["pin10", "pin50", "pin90"]].sum()
    lines.append(f"| {f} | {r['below_p10']:.1%} | {r['below_p50']:.1%} | {r['below_p90']:.1%} | {r['in_80']:.1%} | "
                 f"{r['pin10']:.1f} | {r['pin50']:.1f} | {r['pin90']:.1f} | {100 * (tot / btot - 1):+.0f}% | "
                 f"{r['width_ratio']:.1f}x |")
cov = R[R["forecast"] == "W=1"]["in_80"]
lines += ["", f"P10-P90 coverage at W=1 per window: " + ", ".join(f"{v:.0%}" for v in cov)]

# calibration: in log1p space move P10 down by a and P90 up by b, a and b chosen on 6 windows (so that 10% / 90% of
# outcomes fall below them), applied to the 7th (leave-one-window-out)
Z = []
for wi in range(7):
    z = np.load(os.path.join(D, f"q{wi}.npz"), allow_pickle=True)
    s = z["scored"]
    Z.append({W: (z["y"][s], np.log1p(np.maximum(z[f"q10_{W}"][s], 0)), np.log1p(np.maximum(z[f"q90_{W}"][s], 0)),
                  np.maximum(z[f"q50_{W}"][s], 0)) for W in (1, 2)})
lines += ["", "Calibrated (leave-one-window-out shift of P10 down / P90 up in log space):", "",
          "| forecast | a (P10 down) | b (P90 up) | below P10 | below P90 | inside P10-P90 | pinball P10 | P90 | "
          "median P90/P10 |", "|---|---|---|---|---|---|---|---|---|"]
for W in (1, 2):
    res = []
    for k in range(7):
        ys = np.concatenate([Z[i][W][0] for i in range(7) if i != k])
        r10 = np.concatenate([np.log1p(Z[i][W][0]) - Z[i][W][1] for i in range(7) if i != k])
        r90 = np.concatenate([np.log1p(Z[i][W][0]) - Z[i][W][2] for i in range(7) if i != k])
        a = -np.quantile(r10, 0.10)          # shift so 10% of residuals fall below the moved P10
        b = np.quantile(r90, 0.90)
        y, l10, l90, q50 = Z[k][W]
        q10c, q90c = np.minimum(np.expm1(l10 - a), q50), np.maximum(np.expm1(l90 + b), q50)
        res.append({"a": a, "b": b, "b10": np.mean(y < q10c), "b90": np.mean(y < q90c),
                    "in80": np.mean((y >= q10c) & (y <= q90c)), "p10": pin(y, q10c, 0.1), "p90": pin(y, q90c, 0.9),
                    "wr": np.median((q90c + 1) / (q10c + 1))})
    m = pd.DataFrame(res).mean()
    lines.append(f"| W={W} calibrated | {m['a']:+.2f} | {m['b']:+.2f} | {m['b10']:.1%} | {m['b90']:.1%} | "
                 f"{m['in80']:.1%} | {m['p10']:.1f} | {m['p90']:.1f} | {m['wr']:.1f}x |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
