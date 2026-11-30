"""E114: what the photos are worth in margin once the pre-buy is the main decision, from shape_sim.py --csv outputs.

Usage: python photo_margin.py <out markdown> <label>=<shape_sim csv> [<label>=<csv> ...]
For each model variant: per sample, model minus counting at the best shares (chosen on the mean over samples, as in
shape_sim.py), own weekly sales and even, 2- and 4-week reorders, flat and lookup valuation. The first label is the
reference; every other variant's gain is also shown as a difference to it, with its range over samples.
"""
import sys

import pandas as pd

OUT = sys.argv[1]
V = [a.split("=", 1) for a in sys.argv[2:]]


def gains(df):
    out = {}
    for (val, shp, L), g in df.groupby(["val", "shape", "L"]):
        best = {}
        for rule in ("naive", "model"):
            m = g[g["rule"] == rule].groupby("f")["pct"].mean()
            best[rule] = (m.idxmax(), g[(g["rule"] == rule) & (g["f"] == m.idxmax())].set_index("sample")["pct"])
        out[(val, shp, L)] = (best["model"][1] - best["naive"][1], best["naive"][0], best["model"][0])
    return out


G = {lab: gains(pd.read_csv(p)) for lab, p in V}
ref = V[0][0]
lines = [f"# E114: margin gain over counting by pre-launch model, best pre-buy shares (reference: {ref})", "",
         "| valuation | weekly demand | lead time | " + " | ".join(lab for lab, _ in V) + " | " +
         " | ".join(f"{lab} minus {ref}" for lab, _ in V[1:]) + " |",
         "|---|---|---|" + "---|" * (2 * len(V) - 1)]
for key in sorted(G[ref]):
    val, shp, L = key
    cells = [f"{G[lab][key][0].mean():+.2f} ({G[lab][key][0].min():+.2f} to {G[lab][key][0].max():+.2f}), "
             f"f {G[lab][key][1]:.0%}/{G[lab][key][2]:.0%}" for lab, _ in V]
    diffs = []
    for lab, _ in V[1:]:
        d = G[lab][key][0] - G[ref][key][0]
        diffs.append(f"{d.mean():+.2f} ({d.min():+.2f} to {d.max():+.2f})")
    lines.append(f"| {val} | {shp} | {L} weeks | " + " | ".join(cells + diffs) + " |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
