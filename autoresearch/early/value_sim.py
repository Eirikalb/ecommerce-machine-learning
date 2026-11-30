"""E100: season margin with each unit valued by the churn loop's lookup (product_value_per_unit.csv, C111) instead
of a flat 1.0, on the Villoid replica plan dumps.

Usage: python value_sim.py <plan dump dir> <data dir with transactions.parquet> <out markdown>
Per product i: margin per unit m_i from the lookup (product group x price band; band = quintile of the first-3-day
paid price within the product group and window), new-customer share s_i. A unit sold is worth m_i (1 + s_i); each
stocked unit costs m_i x 0.4 / 0.6; a leftover returns m_i x 0.2 / 0.6 (price 1, cost 0.40, outlet 0.20 in margin
units). Stock decisions are unchanged (E47: naive 90% even pre-buy + reorder by 2-day units; model 70% pre-buy by
the W=0 forecast + Poisson reorder at CR 0.6), so only the valuation differs from plan_sim.py. Groups missing from
the lookup get its median m and s. Also: each rule's stock share by product group, model minus naive.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

D, DATA, OUT = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__))
LK = pd.read_csv(os.path.join(HERE, "product_value_per_unit.csv"))
BANDS = ["lowest fifth", "second", "middle", "fourth", "highest fifth"]
art = pd.read_parquet(os.path.join(os.path.expanduser(DATA), "articles.parquet"),
                      columns=["article_id", "product_group_name"]).set_index("article_id")["product_group_name"]
tx = pd.read_parquet(os.path.join(os.path.expanduser(DATA), "transactions.parquet"), columns=["t_dat", "article_id", "price"])
tx["day"] = (pd.to_datetime(tx["t_dat"]) - pd.to_datetime(tx["t_dat"]).min()).dt.days
fd = tx.groupby("article_id")["day"].min()
tx = tx[tx["day"] < tx["article_id"].map(fd) + 3]
p3 = tx.groupby("article_id")["price"].mean()
m_med, s_med = LK["margin_per_unit"].median(), LK["new_customer_share_of_unit_margin"].median()
LKi = LK.set_index(["product_group", "price_band"])


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def season(y, I, R, arrive, m, s, flat):
    rem, sold = I.copy(), np.zeros(len(y))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, y / 7); sold += x; rem -= x
    if flat:
        m, s = np.ones(len(y)) * 0.6, np.zeros(len(y))
    # a sold unit earns its price (m / 0.6) plus the new-customer value m * s; stock costs m * 0.4 / 0.6 per unit
    return ((m / 0.6 + m * s) * sold + m * (0.2 / 0.6) * rem - m * (0.4 / 0.6) * (I + R)).sum(), (m * (1 + s) * y).sum()


res, stock = {}, []
for w in range(7):
    z = np.load(os.path.join(D, f"plan{w}.npz"), allow_pickle=True)
    sc = z["scored"]
    ids = z["ids"][sc]
    g = art.reindex(ids).fillna("Other").values
    pr = p3.reindex(ids).values
    band = np.minimum((pd.Series(pr).groupby(g).rank(pct=True).fillna(0.5).values * 5).astype(int), 4)
    m = np.array([LKi["margin_per_unit"].get((gg, BANDS[b]), m_med) for gg, b in zip(g, band)])
    s = np.array([LKi["new_customer_share_of_unit_margin"].get((gg, BANDS[b]), s_med) for gg, b in zip(g, band)])
    y, grp = z["y"][sc], z["grp"][sc]
    p0, p2, n2 = z["p0"][sc], z["p2"][sc], z["naive2"][sc]
    for L in (2, 4):
        for rule in ("naive", "model"):
            for flat in (True, False):
                tot = mx = 0.0
                for _, ix in pd.Series(np.arange(len(y))).groupby(grp).groups.items():
                    ix = np.asarray(ix); V = y[ix].sum()
                    if rule == "naive":
                        I, R = split(0.9 * V, np.ones(len(ix))), split(0.1 * V, n2[ix])
                    else:
                        I = split(0.7 * V, np.expm1(p0[ix]))
                        sh = np.maximum(poisson.ppf(0.6, np.maximum(split(V, np.exp(p2[ix])), 1e-6)) - I, 0)
                        R = split(0.3 * V, sh if sh.sum() > 0 else np.exp(p2[ix]))
                    a, b = season(y[ix], I, R, 1 + L, m[ix], s[ix], flat)
                    tot += a; mx += b
                    if L == 2 and not flat:
                        stock.append(pd.DataFrame({"rule": rule, "group": g[ix], "stock": I + R}))
                res.setdefault((L, rule, flat), []).append(100 * tot / mx)
lines = ["# E100: margin with units valued by the churn loop's lookup (Villoid replica, seed 0, 7 windows)", "",
         "| lead time | valuation | naive | model | gain (points) | windows model ahead |", "|---|---|---|---|---|---|"]
for L in (2, 4):
    for flat, lab in ((True, "flat (every unit = 1)"), (False, "lookup: margin x (1 + new-customer share)")):
        n, mo = np.array(res[(L, "naive", flat)]), np.array(res[(L, "model", flat)])
        lines.append(f"| {L} weeks | {lab} | {n.mean():.1f}% | {mo.mean():.1f}% | {(mo - n).mean():+.1f} | {int((mo > n).sum())}/7 |")
S = pd.concat(stock).groupby(["rule", "group"])["stock"].sum()
sh = (S / S.groupby(level=0).transform("sum")).unstack(0)
sh["shift"] = sh["model"] - sh["naive"]
lines += ["", "Stock share by product group (2-week reorders), model minus naive:", "",
          "| product group | naive share | model share | shift (points) |", "|---|---|---|---|"]
for gname, r in sh.sort_values("shift", ascending=False).iterrows():
    lines.append(f"| {gname} | {100 * r['naive']:.1f}% | {100 * r['model']:.1f}% | {100 * r['shift']:+.1f} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
