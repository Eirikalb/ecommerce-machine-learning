"""E26: the buying simulation of buying_sim.py (claude/images-v3-f88f7c, f6260eb), run on diag_dump.py outputs.

Per department and window: the buyer's volume = the department's total demand (units in days 7-55). 70% is bought
before launch (split equally: no pre-launch model here), 30% is reordered after W=2 days of sales. Stock = initial +
reorder; units sold = min(demand, stock). Policies for the reorder:
  equal        equal split (no information)
  naive_top    equally over the top 10% by units sold in the first 2 days
  purch_top    equally over the purchases-only model's (32857a7) predicted top 10% at W=2
  final_top    equally over the final model's (E18a) predicted top 10% at W=2
  naive_prop   in proportion to units sold in the first 2 days
  final_prop   in proportion to the final model's predicted units at W=2
Measures pooled over departments and windows: sold (units sold / demand), unmet demand on winners (% of winners'
demand), overstock on losers (bottom half by demand, % of total stock), reorder landing on winners.
Usage: python buying_sim_dumps.py <final dump dir> <purchases-only dump dir> <out markdown> [initial share]
"""
import os
import sys

import numpy as np
import pandas as pd

DF, DP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
INITIAL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.7
POL = ["equal", "naive_top", "purch_top", "final_top", "naive_prop", "final_prop"]
rows = []
for wi in range(7):
    a, b = (np.load(os.path.join(d, f"win{wi}.npz"), allow_pickle=True) for d in (DF, DP))
    s = a["scored"]
    y, grp = a["y"][s], a["grp"][s]
    sig = {"naive": a["naive2"][s], "purch": b["p2"][s], "final": a["p2"][s]}
    for _, idx in pd.Series(y).groupby(grp).groups.items():
        idx = np.asarray(idx)
        D = y[idx]
        n, T = len(idx), D.sum()
        if T <= 0:
            continue
        k = max(1, int(n * 0.1))
        win = np.zeros(n, bool); win[np.argsort(-D, kind="stable")[:k]] = True
        lose = np.zeros(n, bool); lose[np.argsort(D, kind="stable")[:n // 2]] = True
        b0, b1 = INITIAL * T, (1 - INITIAL) * T
        s0 = np.full(n, b0 / n)

        def top(v):
            m = np.zeros(n); m[np.argsort(-v[idx], kind="stable")[:k]] = 1
            return b1 * m / m.sum()

        def prop(v):
            v = np.clip(v, 0, None)
            return b1 * v / v.sum() if v.sum() > 0 else np.full(n, b1 / n)
        re = {"equal": np.full(n, b1 / n), "naive_top": top(sig["naive"]), "purch_top": top(sig["purch"]),
              "final_top": top(sig["final"]), "naive_prop": prop(sig["naive"][idx]),
              "final_prop": prop(np.exp(sig["final"][idx]))}
        for pol, s1 in re.items():
            S = s0 + s1
            rows.append({"window": wi, "policy": pol, "demand": T, "win_demand": D[win].sum(),
                         "unmet_win": np.maximum(D - S, 0)[win].sum(), "over_lose": np.maximum(S - D, 0)[lose].sum(),
                         "reorder": s1.sum(), "reorder_win": s1[win].sum(), "sold": np.minimum(D, S).sum()})
r = pd.DataFrame(rows)


def summ(x):
    return pd.Series({"sold_%": 100 * x["sold"].sum() / x["demand"].sum(),
                      "unmet_win_%": 100 * x["unmet_win"].sum() / x["win_demand"].sum(),
                      "over_lose_%": 100 * x["over_lose"].sum() / x["demand"].sum(),
                      "reorder_on_winners_%": 100 * x["reorder_win"].sum() / x["reorder"].sum(),
                      "sold_units": x["sold"].sum()})


tot = r.groupby("policy").apply(summ).reindex(POL)
pw = r.groupby(["window", "policy"]).apply(summ)
lines = [f"# E26 buying simulation on the final model (E18a) and purchases-only (32857a7), seed 0, 7 windows",
         "", f"Initial buy {INITIAL:.0%} split equally before launch; reorder {1 - INITIAL:.0%} after 2 days of sales.",
         f"Total demand {r.loc[r['policy'] == 'equal', 'demand'].sum():,.0f} units.", "",
         "| reorder policy | sold % of demand | unmet demand on winners % | overstock on losers % | reorder on winners % | extra units sold vs equal |",
         "|---|---|---|---|---|---|"]
for pol, x in tot.iterrows():
    lines.append(f"| {pol} | {x['sold_%']:.1f} | {x['unmet_win_%']:.1f} | {x['over_lose_%']:.1f} | "
                 f"{x['reorder_on_winners_%']:.1f} | {x['sold_units'] - tot.loc['equal', 'sold_units']:+,.0f} |")
lines.append("")
for p, q in (("final_top", "naive_top"), ("final_top", "purch_top"), ("final_prop", "naive_prop")):
    A, B = pw.xs(p, level="policy"), pw.xs(q, level="policy")
    lines.append(f"- {p} vs {q}: more sold in {(A['sold_%'] > B['sold_%']).sum()}/7 windows, "
                 f"{A['sold_units'].sum() - B['sold_units'].sum():+,.0f} units "
                 f"({100 * (A['sold_units'].sum() - B['sold_units'].sum()) / B['sold_units'].sum():+.2f}%)")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
