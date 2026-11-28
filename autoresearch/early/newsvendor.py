"""E34: newsvendor value of the calibrated E30 ranges (decision after W=2 days of sales: stock for weeks 2-8).

Usage: python newsvendor.py <quantile dump dir (q<i>.npz)> <E18a diag dump dir (win<i>.npz)> <out markdown>
Economics per unit: margin m = 1 when sold, cost c = (1 - CR) / CR when left over (markdown / write-off), so the
critical ratio CR = m / (m + c). Profit = m * min(D, Q) - c * max(Q - D, 0); reported as % of the best possible
(m * total demand, every unit stocked exactly).
Policies (all on the scored articles, per department):
  newsvendor   Q = calibrated quantile at CR: log-normal through log1p(P50) with the upper spread from the calibrated
               P90 (P10/P90 calibration chosen on the other 6 windows, as in quantile_eval.py)
  p50          Q = P50 (order the median)
  naive_prop   the newsvendor's total for the department, split in proportion to units sold in the first 2 days
  model_prop   the same total, split in proportion to the E18a W=2 point forecast (E26's best reorder rule)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

DQ, DD, OUT = sys.argv[1:4]
Z = []
for wi in range(7):
    q = np.load(os.path.join(DQ, f"q{wi}.npz"), allow_pickle=True)
    d = np.load(os.path.join(DD, f"win{wi}.npz"), allow_pickle=True)
    assert len(q["y"]) == len(d["y"]) and np.allclose(q["y"], d["y"])
    s = q["scored"]
    Z.append(dict(y=q["y"][s], grp=q["grp"][s], l10=np.log1p(np.maximum(q["q10_2"][s], 0)),
                  l50=np.log1p(np.maximum(q["q50_2"][s], 0)), l90=np.log1p(np.maximum(q["q90_2"][s], 0)),
                  naive=d["naive2"][s], p2=np.exp(d["p2"][s])))
rows = []
for k in range(7):
    oth = [i for i in range(7) if i != k]
    b = np.quantile(np.concatenate([np.log1p(Z[i]["y"]) - Z[i]["l90"] for i in oth]), 0.90)   # P90 shift up
    z = Z[k]
    y = z["y"]
    sig_u = np.maximum((z["l90"] + b - z["l50"]) / norm.ppf(0.9), 1e-3)
    for CR in (0.5, 0.6, 0.7):
        c = (1 - CR) / CR
        Qnv = np.expm1(z["l50"] + norm.ppf(CR) * sig_u)
        pol = {"newsvendor": Qnv, "p50": np.expm1(z["l50"])}
        for name, w in (("naive_prop", z["naive"]), ("model_prop", z["p2"])):
            Q = np.zeros(len(y))
            for _, idx in pd.Series(y).groupby(z["grp"]).groups.items():
                idx = np.asarray(idx)
                Q[idx] = Qnv[idx].sum() * w[idx] / w[idx].sum()
            pol[name] = Q
        for name, Q in pol.items():
            prof = np.minimum(y, Q).sum() - c * np.maximum(Q - y, 0).sum()
            rows.append({"window": k, "CR": CR, "policy": name, "profit": prof, "best": y.sum(),
                         "stock": Q.sum(), "sold": np.minimum(y, Q).sum(), "left": np.maximum(Q - y, 0).sum()})
R = pd.DataFrame(rows)
R["pct"] = 100 * R["profit"] / R["best"]
P = R.groupby(["CR", "policy"])[["profit", "best", "stock", "sold", "left"]].sum()
P["pct_of_max"] = 100 * P["profit"] / P["best"]
P["sell_through"] = 100 * P["sold"] / P["stock"]
P["fill_rate"] = 100 * P["sold"] / P["best"]
order = ["newsvendor", "model_prop", "naive_prop", "p50"]
lines = ["# E34: newsvendor value of the calibrated forecast ranges (decision after 2 days of sales; 7 windows, seed 0)",
         "", "Profit as % of the maximum gross margin (every unit of weeks 2-8 demand stocked exactly). Margin 1 per "
         "unit sold, cost (1 - CR) / CR per unit left over.", "",
         "| critical ratio | policy | profit, % of max | sell-through | demand served | windows ahead of naive_prop |",
         "|---|---|---|---|---|---|"]
for CR in (0.5, 0.6, 0.7):
    nv = R[(R["CR"] == CR) & (R["policy"] == "naive_prop")].set_index("window")["pct"]
    for p in order:
        r = P.loc[(CR, p)]
        pw = R[(R["CR"] == CR) & (R["policy"] == p)].set_index("window")["pct"]
        ahead = "–" if p == "naive_prop" else f"{int((pw > nv).sum())}/7"
        lines.append(f"| {CR} | {p} | {r['pct_of_max']:.1f}% | {r['sell_through']:.0f}% | {r['fill_rate']:.0f}% | {ahead} |")
lines += ["", "Per window, profit % of max at CR 0.6:", "",
          "| policy | " + " | ".join(f"w{w}" for w in range(7)) + " |", "|---|" + "---|" * 7]
for p in order:
    pw = R[(R["CR"] == 0.6) & (R["policy"] == p)].set_index("window")["pct"]
    lines.append(f"| {p} | " + " | ".join(f"{pw[w]:.1f}" for w in range(7)) + " |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
