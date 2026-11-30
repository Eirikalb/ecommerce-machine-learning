"""E107: E50 open-to-buy across departments on the Villoid replica samples.

Usage: python otb_sim.py <out markdown> <plan dir>:<data dir> [<plan dir>:<data dir> ...]
As plan_sim.py E50: windows 2-6 (the ones with a same-period last year), everything bought before launch (no
reorder, so the weekly demand shape does not matter), budget = the scored departments' total weeks 2-8 demand. The
budget is split across departments by last year's department units, the W=0 forecast, a 50/50 blend of the two,
launch counts (no department plan) or actual demand (perfect); within a department always by the W=0 forecast.
Price 1, cost 0.40, outlet 0.20 (flat) or the churn lookup's value per unit (value_sim.py). Gross margin as % of
max; ranges are min-max over samples of the 5-window means.
"""
import os
import sys

import numpy as np
import pandas as pd

OUT = sys.argv[1]
PAIRS = [a.split(":") for a in sys.argv[2:]]
HERE = os.path.dirname(os.path.abspath(__file__))
LK = pd.read_csv(os.path.join(HERE, "product_value_per_unit.csv"))
BANDS = ["lowest fifth", "second", "middle", "fourth", "highest fifth"]
m_med, s_med = LK["margin_per_unit"].median(), LK["new_customer_share_of_unit_margin"].median()
LKi = LK.set_index(["product_group", "price_band"])
RULES = ["last year's department shares", "W=0 forecast", "half last year, half forecast",
         "launch counts (no department plan)", "perfect (actual demand)"]


def split(total, w):
    w = np.clip(np.asarray(w, float), 0, None)
    return total * w / w.sum() if w.sum() > 0 else np.full(len(w), total / len(w))


rows, info = [], []
for si, (D, DATA) in enumerate(PAIRS):
    DATA = os.path.expanduser(DATA)
    art = pd.read_parquet(os.path.join(DATA, "articles.parquet"),
                          columns=["article_id", "product_group_name"]).set_index("article_id")["product_group_name"]
    tx = pd.read_parquet(os.path.join(DATA, "transactions.parquet"), columns=["t_dat", "article_id", "price"])
    tx["day"] = (pd.to_datetime(tx["t_dat"]) - pd.to_datetime(tx["t_dat"]).min()).dt.days
    fd = tx.groupby("article_id")["day"].min()
    p3d = tx[tx["day"] < tx["article_id"].map(fd) + 3].groupby("article_id")["price"].mean()
    for w in range(2, 7):
        f = os.path.join(D, f"plan{w}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        sc = z["scored"]
        ids, y, dep, p0 = z["ids"][sc], z["y"][sc].astype(float), z["dept"][sc], z["p0"][sc]
        g = art.reindex(ids).fillna("Other").values
        band = np.minimum((pd.Series(p3d.reindex(ids).values).groupby(g).rank(pct=True).fillna(0.5).values * 5)
                          .astype(int), 4)
        m = np.array([LKi["margin_per_unit"].get((gg, BANDS[b]), m_med) for gg, b in zip(g, band)])
        s = np.array([LKi["new_customer_share_of_unit_margin"].get((gg, BANDS[b]), s_med) for gg, b in zip(g, band)])
        deps = np.unique(dep)
        B = y.sum()
        ly = pd.Series(z["ly_units"], index=z["ly_dept"]).groupby(level=0).sum().reindex(deps)
        info.append({"sample": si, "window": w, "deps": len(deps), "ly_missing": int(ly.isna().sum()),
                     "launches": len(y), "units": B})
        ly = ly.fillna(ly.mean() if ly.notna().any() else 1.0)
        fc = pd.Series(np.expm1(p0)).groupby(dep).sum().reindex(deps)
        act = pd.Series(y).groupby(dep).sum().reindex(deps)
        cnt = pd.Series(dep).value_counts().reindex(deps)
        shares = {RULES[0]: ly / ly.sum(), RULES[1]: fc / fc.sum(), RULES[2]: 0.5 * ly / ly.sum() + 0.5 * fc / fc.sum(),
                  RULES[3]: cnt / cnt.sum(), RULES[4]: act / act.sum()}
        err = {k: 0.5 * np.abs(v - act / act.sum()).sum() for k, v in shares.items()}
        for name, sh in shares.items():
            I = np.zeros(len(y))
            for d_, v in sh.items():
                ix = np.where(dep == d_)[0]
                I[ix] = split(B * v, np.expm1(p0[ix]))
            sold = np.minimum(I, y)
            for val in ("flat", "lookup"):
                P, nc = (np.ones(len(y)), np.zeros(len(y))) if val == "flat" else (m / 0.6, m * s)
                mg = ((P + nc) * sold + 0.2 * P * (I - sold) - 0.4 * P * I).sum()
                rows.append({"sample": si, "window": w, "val": val, "rule": name,
                             "pct": 100 * mg / ((0.6 * P + nc) * y).sum(), "misplaced": 100 * err[name]})
T = pd.DataFrame(rows)
A = T.groupby(["val", "rule", "sample"])[["pct", "misplaced"]].mean()
Wd = T.pivot_table(index=["val", "sample", "window"], columns="rule", values="pct")
I_ = pd.DataFrame(info)
lines = [f"# E107: open-to-buy across departments (E50) on the Villoid replica ({len(PAIRS)} samples, windows 2-6)", "",
         f"Per window: {I_['deps'].mean():.0f} departments, {I_['launches'].mean():.0f} scored launches, "
         f"{I_['units'].mean():.0f} weeks 2-8 units; departments with no same-period last year: "
         f"{I_['ly_missing'].mean():.1f} on average (given the mean of the others). All stock bought before launch; "
         "within a department always split by the W=0 forecast. Budget misplaced = half the sum of absolute "
         "department-share errors against actual demand.", ""]
for val in ("flat", "lookup"):
    lines += [f"## {val} valuation", "",
              "| department budget split | gross margin, % of max | vs last year's shares (points) | windows ahead | "
              "budget misplaced |", "|---|---|---|---|---|"]
    base = A.loc[(val, RULES[0]), "pct"]
    for name in RULES:
        a = A.loc[(val, name)]
        d = a["pct"] - base
        wins = "" if name == RULES[0] else f"{int((Wd.loc[val][name] > Wd.loc[val][RULES[0]]).sum())}/{len(Wd.loc[val])}"
        lines.append(f"| {name} | {a['pct'].mean():.1f}% ({a['pct'].min():.1f}-{a['pct'].max():.1f}) | "
                     f"{'' if name == RULES[0] else f'{d.mean():+.2f} ({d.min():+.2f} to {d.max():+.2f})'} | {wins} | "
                     f"{a['misplaced'].mean():.1f}% |")
    lines.append("")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
