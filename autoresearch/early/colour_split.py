"""E38: split a fixed style-level quantity across the colours of a launch wave (E18a, seed 0, 7 windows).

Usage: python colour_split.py <E18a diag dump dir (win<i>.npz)> <out markdown>
Wave = colours of one product_code launched within 7 days of the wave's first colour (as eval_v2's style metric);
only waves with 2+ scored colours. The style total is set perfectly (= the wave's weeks 2-8 demand) so that only the
split is tested. Two set-ups: (a) the whole quantity is split after 2 days of sales; (b) 70% was split equally
before launch and the 30% reorder is split after 2 days. Splits: equal, naive (units sold in the first 2 days),
model (E18a W=2 forecast). Scored as units sold / demand and newsvendor profit at CR 0.6 (margin 1 per unit sold,
0.667 per unit left), % of the best possible.
"""
import os
import sys

import numpy as np
import pandas as pd

DD, OUT = sys.argv[1:3]
pc = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"), columns=["article_id", "product_code"]) \
    .set_index("article_id")["product_code"]
C = 0.4 / 0.6
rows = []
for wi in range(7):
    z = np.load(os.path.join(DD, f"win{wi}.npz"), allow_pickle=True)
    s = z["scored"]
    d = pd.DataFrame({"pc": pc.reindex(z["ids"][s]).values, "fd": z["fday"][s], "y": z["y"][s],
                      "naive": z["naive2"][s], "model": np.exp(z["p2"][s])}).sort_values(["pc", "fd"])
    wave, k, prev, start = [], -1, None, 0
    for p, f in zip(d["pc"].values, d["fd"].values):
        if p != prev or f > start + 7:
            k += 1; prev = p; start = f
        wave.append(k)
    d["wave"] = wave
    d = d[d.groupby("wave")["y"].transform("size") >= 2]
    for setup, init in (("whole quantity split after 2 days", 0.0), ("70% equal before launch + 30% reorder", 0.7)):
        for rule in ("equal", "naive", "model"):
            sold = prof = dem = 0.0
            for _, g in d.groupby("wave"):
                T = g["y"].sum()
                n = len(g)
                w = np.ones(n) if rule == "equal" else g[rule].values.astype(float)
                Q = init * T / n + (1 - init) * T * w / w.sum()
                D = g["y"].values
                sold += np.minimum(D, Q).sum(); prof += np.minimum(D, Q).sum() - C * np.maximum(Q - D, 0).sum()
                dem += T
            rows.append({"window": wi, "setup": setup, "rule": rule, "sold": sold, "profit": prof, "demand": dem,
                         "waves": d["wave"].nunique(), "colours": len(d)})
R = pd.DataFrame(rows)
T = R.groupby(["setup", "rule"], sort=False)[["sold", "profit", "demand"]].sum()
nw = R.groupby("window")[["waves", "colours"]].first().sum()
lines = ["# E38: splitting a style's quantity across its colours (E18a, seed 0, 7 windows)", "",
         f"{int(nw['waves'])} multi-colour launch waves, {int(nw['colours'])} colours, style total set perfectly.", "",
         "| set-up | split by | units sold, % of demand | profit at CR 0.6, % of max | windows ahead of naive (profit) |",
         "|---|---|---|---|---|"]
for (setup, rule), r in T.iterrows():
    a = R[(R["setup"] == setup) & (R["rule"] == rule)].set_index("window")["profit"]
    b = R[(R["setup"] == setup) & (R["rule"] == "naive")].set_index("window")["profit"]
    lines.append(f"| {setup} | {rule} | {100 * r['sold'] / r['demand']:.1f}% | {100 * r['profit'] / r['demand']:.1f}% | "
                 f"{'–' if rule == 'naive' else f'{int((a > b).sum())}/7'} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
