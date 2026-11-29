"""E106 input: the E52 drop-ship / consignment mix on the Villoid replica samples, even vs real weekly demand.

Usage: python dropship_sim.py <out markdown> <plan dir>:<data dir> [<plan dir>:<data dir> ...]
As plan_sim2.py E52: a random share of departments (fixed seed per sample and window) is on drop-ship terms: no
pre-buy, the whole buy placed after 2 days of sales and on hand for week 2, unsold units returned at 0.8 of cost
(0.32). Other departments pre-buy a share f (90% as in E52, or 100%, the E108 best at a 4-week lead) with the rest
reordered after 2 days, arriving 4 weeks later; outlet 0.20. Rules and valuation as shape_sim.py (pre-buy by the
W=0 forecast p0; plan_sim2.py used the v_both variant). Demand even over weeks 2-8 or by each launch's own weekly
sales (drop-ship departments do not depend on the shape: their stock is all there from week 2).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

OUT = sys.argv[1]
CSV = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None   # E115: per-sample levels
PAIRS = [a.split(":") for a in sys.argv[2:] if ":" in a]
HERE = os.path.dirname(os.path.abspath(__file__))
LK = pd.read_csv(os.path.join(HERE, "product_value_per_unit.csv"))
BANDS = ["lowest fifth", "second", "middle", "fourth", "highest fifth"]
m_med, s_med = LK["margin_per_unit"].median(), LK["new_customer_share_of_unit_margin"].median()
LKi = LK.set_index(["product_group", "price_band"])
SHARES, FND = (0.0, 0.2, 0.4, 0.6, 1.0), (0.9, 1.0)


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def buy(rule, f, y, p0, p2, n2):
    V = y.sum()
    if rule == "naive":
        return split(f * V, np.ones(len(y))), split((1 - f) * V, n2)
    I = split(f * V, np.expm1(p0))
    sh = np.maximum(poisson.ppf(0.6, np.maximum(split(V, np.exp(p2)), 1e-6)) - I, 0)
    return I, split((1 - f) * V, sh if sh.sum() > 0 else np.exp(p2))


def season(Dw, I, R, arrive, salv, P, nc):
    rem, val = I.copy(), np.zeros(len(I))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, Dw[:, wk - 1])
        val += x * (P + nc)
        rem -= x
    return (val + salv * P * rem - 0.4 * P * (I + R)).sum()


rows = []
for si, (D, DATA) in enumerate(PAIRS):
    DATA = os.path.expanduser(DATA)
    art = pd.read_parquet(os.path.join(DATA, "articles.parquet"),
                          columns=["article_id", "product_group_name"]).set_index("article_id")["product_group_name"]
    tx = pd.read_parquet(os.path.join(DATA, "transactions.parquet"), columns=["t_dat", "article_id", "price"])
    tx["day"] = (pd.to_datetime(tx["t_dat"]) - pd.to_datetime(tx["t_dat"]).min()).dt.days
    fd = tx.groupby("article_id")["day"].min()
    tx["aw"] = (tx["day"] - tx["article_id"].map(fd)) // 7
    wkc = (tx[(tx["aw"] >= 1) & (tx["aw"] <= 7)].groupby(["article_id", "aw"]).size().unstack(fill_value=0)
           .reindex(columns=range(1, 8), fill_value=0))
    p3d = tx[tx["day"] < tx["article_id"].map(fd) + 3].groupby("article_id")["price"].mean()
    for w in range(7):
        f = os.path.join(D, f"plan{w}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        sc = z["scored"]
        ids, y, grp = z["ids"][sc], z["y"][sc].astype(float), z["grp"][sc]
        p0, p2, n2 = z["p0"][sc], z["p2"][sc], z["naive2"][sc].astype(float)
        G = [np.asarray(ix) for ix in pd.Series(np.arange(len(y))).groupby(grp).groups.values()]
        g = art.reindex(ids).fillna("Other").values
        band = np.minimum((pd.Series(p3d.reindex(ids).values).groupby(g).rank(pct=True).fillna(0.5).values * 5)
                          .astype(int), 4)
        m = np.array([LKi["margin_per_unit"].get((gg, BANDS[b]), m_med) for gg, b in zip(g, band)])
        s = np.array([LKi["new_customer_share_of_unit_margin"].get((gg, BANDS[b]), s_med) for gg, b in zip(g, band)])
        Yw = wkc.reindex(ids).fillna(0).values.astype(float)
        tot = Yw.sum(1)
        shapes = {"even": np.repeat(y[:, None] / 7, 7, axis=1),
                  "own": np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / 7)}
        rng = np.random.default_rng(100 * si + w)
        draws = {sh: (rng.random(len(G)) < sh) if 0 < sh < 1 else np.full(len(G), sh == 1.0) for sh in SHARES}
        for val in ("flat", "lookup"):
            P, nc = (np.ones(len(y)), np.zeros(len(y))) if val == "flat" else (m / 0.6, m * s)
            mx = ((0.6 * P + nc) * y).sum()
            for shp, Dw in shapes.items():
                for fnd in FND:
                    for share, drop in draws.items():
                        for rule in ("naive", "model"):
                            tot_m = 0.0
                            for gi, ix in enumerate(G):
                                if drop[gi]:
                                    I, R = buy(rule, 0.0, y[ix], p0[ix], p2[ix], n2[ix])
                                    tot_m += season(Dw[ix], I, R, 1, 0.32, P[ix], nc[ix])
                                else:
                                    I, R = buy(rule, fnd, y[ix], p0[ix], p2[ix], n2[ix])
                                    tot_m += season(Dw[ix], I, R, 5, 0.20, P[ix], nc[ix])
                            rows.append({"sample": si, "window": w, "val": val, "shape": shp, "f": fnd, "share": share,
                                         "rule": rule, "pct": 100 * tot_m / mx})
T = pd.DataFrame(rows)
Wp = T.pivot_table(index=["val", "shape", "f", "share", "sample", "window"], columns="rule", values="pct")
Wp["gain"] = Wp["model"] - Wp["naive"]
A = Wp.groupby(level=["val", "shape", "f", "share", "sample"]).mean()
if CSV:
    A.reset_index().to_csv(CSV, index=False)
lines = [f"# Drop-ship / consignment mix (E52 set-up) on the Villoid replica ({len(PAIRS)} samples x 7 windows)", "",
         "Gain = model minus naive, points of margin (% of max); range = min-max of the per-sample 7-window means; "
         "windows = model ahead, out of all sample-windows. Non-drop-ship departments: pre-buy f, 4-week reorders.", "",
         "| valuation | demand shape | pre-buy f (other departments) | " +
         " | ".join(f"{s_:.0%} drop-ship" for s_ in SHARES) + " |", "|---|---|---|" + "---|" * len(SHARES)]
for val in ("flat", "lookup"):
    for shp in ("even", "own"):
        for fnd in FND:
            cells = []
            for share in SHARES:
                a = A.loc[(val, shp, fnd, share)]["gain"]
                wv = Wp.loc[(val, shp, fnd, share)]["gain"]
                cells.append(f"{a.mean():+.1f} ({a.min():+.1f} to {a.max():+.1f}), {int((wv > 0).sum())}/{len(wv)}")
            lines.append(f"| {val} | {shp} | {fnd:.0%} | " + " | ".join(cells) + " |")
lines += ["", "Margin levels (flat, own weekly sales, f = 100%), mean of samples:", "",
          "| rule | " + " | ".join(f"{s_:.0%}" for s_ in SHARES) + " |", "|---|" + "---|" * len(SHARES)]
for rule in ("naive", "model"):
    lines.append(f"| {rule} | " + " | ".join(f"{A.loc[('flat', 'own', 1.0, s_)][rule].mean():.1f}%" for s_ in SHARES)
                 + " |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
