"""E136: run the model only where it pays; the counting rule handles the segments E124 found gain about nothing.

Usage: python scope_sim.py <out markdown> <plan dir>:<data dir> [...]
Set-up A (department totals right), each launch's own weekly sales, 7 windows, Villoid's calibrated cost (price 1,
cost 0.365, outlet 0.20); 2-week supplier 90% pre-buy (reorder at day 2 lands in week 3), 4-week 100% pre-buy.
Within each department:
  counting    even pre-buy, reorder by 2-day units (reference)
  model       the model rule on every launch (pre-buy by the W=0 forecast, Poisson CR 0.6 reorder)
  scoped      the excluded launches get exactly the counting rule's quantities; the model splits the rest of the
              department's pre-buy and reorder budget over the other launches
Excluded (E124): the most expensive fifth of the department by launch price (mean price of the first 3 days, the
nearest stand-in for the list price) and the Underwear, Nightwear and Accessories product groups.
scoped-LOWO: excluded = product group x price-fifth cells whose model gain was <= 0 on the other 6 windows of the same
sample (no in-sample choice).
Gains in points of the best possible margin (0.635 x units); ranges are min-max over samples.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

OUT = sys.argv[1]
PAIRS = [a.split(":") for a in sys.argv[2:]]
COST, SALV, CR = 0.365, 0.20, 0.6
LEADS = [("2 weeks", 0.9, 3), ("4 weeks", 1.0, 99)]
WEAK_PG = {"Underwear", "Nightwear", "Accessories"}


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def margin(D, I, R, arrive):
    rem, sold = I.copy(), np.zeros(len(I))
    for wk in range(1, D.shape[1] + 1):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, D[:, wk - 1])
        sold += x
        rem -= x
    return sold + SALV * rem - COST * (I + R)


def policy(D, y, p0, p2, n2, ex, fv, arr):
    """per-launch margins for counting, model and scoped (ex = excluded launches) in one department"""
    V = y.sum()
    P, Q = fv * V, (1 - fv) * V
    In, Rn = split(P, np.ones(len(y))), split(Q, n2)
    Im = split(P, np.expm1(p0))
    sh = np.maximum(poisson.ppf(CR, np.maximum(split(V, np.exp(p2)), 1e-6)) - Im, 0)
    Rm = split(Q, sh if sh.sum() > 0 else np.exp(p2))
    Is, Rs = In.copy(), Rn.copy()
    k = ~ex
    if k.any():
        Is[k] = split(P - In[ex].sum(), np.expm1(p0[k]))
        sh_k = np.maximum(poisson.ppf(CR, np.maximum(split(V - In[ex].sum() - Rn[ex].sum(), np.exp(p2[k])), 1e-6))
                          - Is[k], 0)
        Rs[k] = split(Q - Rn[ex].sum(), sh_k if sh_k.sum() > 0 else np.exp(p2[k]))
    # model budget for the excluded segment, split inside it by the counting rule
    Ib, Rb = Im.copy(), Rm.copy()
    if ex.any():
        Ib[ex] = split(Im[ex].sum(), np.ones(ex.sum()))
        Rb[ex] = split(Rm[ex].sum(), n2[ex])
    return margin(D, In, Rn, arr), margin(D, Im, Rm, arr), margin(D, Is, Rs, arr), margin(D, Ib, Rb, arr)


rows = []
for si, (Dd, data) in enumerate(PAIRS):
    data = os.path.expanduser(data)
    art = pd.read_parquet(os.path.join(data, "articles.parquet"), columns=["article_id", "product_group_name"]
                          ).set_index("article_id")["product_group_name"]
    tx = pd.read_parquet(os.path.join(data, "transactions.parquet"), columns=["t_dat", "article_id", "price"])
    tx["day"] = (pd.to_datetime(tx["t_dat"]) - pd.Timestamp("2018-09-20")).dt.days
    fd = tx.groupby("article_id")["day"].min()
    tx["aw"] = (tx["day"] - tx["article_id"].map(fd)) // 7
    wkc = (tx[(tx["aw"] >= 1) & (tx["aw"] <= 7)].groupby(["article_id", "aw"]).size().unstack(fill_value=0)
           .reindex(columns=range(1, 8), fill_value=0))
    p3d = tx[tx["day"] < tx["article_id"].map(fd) + 3].groupby("article_id")["price"].mean()
    for w in range(7):
        z = np.load(os.path.join(Dd, f"plan{w}.npz"), allow_pickle=True)
        sc = z["scored"]
        ids, y, grp = z["ids"][sc], z["y"][sc].astype(float), z["grp"][sc]
        p0, p2, n2 = z["p0"][sc], z["p2"][sc], z["naive2"][sc].astype(float)
        Yw = wkc.reindex(ids).fillna(0).values.astype(float)
        tot = Yw.sum(1)
        Dw = np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / 7)
        band = pd.Series(p3d.reindex(ids).values).groupby(grp).rank(pct=True).fillna(0.5).values
        band = np.minimum((band * 5).astype(int), 4) + 1
        pg = art.reindex(ids).fillna("?").values
        rows.append(pd.DataFrame({"sample": si, "window": w, "grp": grp, "pg": pg, "band": band, "y": y,
                                  "p0": p0, "p2": p2, "n2": n2, "D": list(Dw)}))
T = pd.concat(rows, ignore_index=True)
T["e124"] = T["pg"].isin(WEAK_PG) | (T["band"] == 5)


def run(T, excol):
    out = []
    for (si, w, g), G in T.groupby(["sample", "window", "grp"]):
        D = np.vstack(G["D"].values)
        ex = G[excol].values.astype(bool)
        for lab, fv, arr in LEADS:
            mc, mm, ms, mb = policy(D, G["y"].values, G["p0"].values, G["p2"].values, G["n2"].values, ex, fv, arr)
            out.append({"sample": si, "window": w, "lead": lab, "n": len(G), "n_model": int((~ex).sum()),
                        "max": (1 - COST) * G["y"].sum(), "counting": mc.sum(), "model": mm.sum(), "scoped": ms.sum(),
                        "budget": mb.sum(), "model_gain_ex": (mm - mc)[ex].sum()})
    return pd.DataFrame(out)


# leave-one-window-out exclusion: product group x price band cells with model gain <= 0 on the other windows
cell = []
for (si, w, g), G in T.groupby(["sample", "window", "grp"]):
    D = np.vstack(G["D"].values)
    for lab, fv, arr in LEADS[:1]:
        mc, mm, _, _ = policy(D, G["y"].values, G["p0"].values, G["p2"].values, G["n2"].values, np.zeros(len(G), bool), fv, arr)
        cell.append(pd.DataFrame({"sample": si, "window": w, "pg": G["pg"].values, "band": G["band"].values,
                                  "gain": mm - mc}))
C = pd.concat(cell, ignore_index=True)
T["lowo"] = False
for (si, w), idx in T.groupby(["sample", "window"]).groups.items():
    other = C[(C["sample"] == si) & (C["window"] != w)].groupby(["pg", "band"])["gain"].sum()
    bad = set(other[other <= 0].index)
    sub = T.loc[idx]
    T.loc[idx, "lowo"] = [(a, b) in bad for a, b in zip(sub["pg"], sub["band"])]

lines = ["# E136: the model only where it pays (Villoid replica, five samples, 7 windows, cost 0.365, outlet 0.20)", "",
         "Gains in points of the best possible margin, department totals right; ranges = min-max over samples.", ""]
for name, col in (("E124 segments: top price fifth + Underwear / Nightwear / Accessories", "e124"),
                  ("leave-one-window-out: product group x price fifth cells with gain <= 0 on the other windows", "lowo")):
    R = run(T, col)
    lines += [f"## {name}", "", "| lead | model on every launch | scoped | difference | model sets the segment's "
              "budget, counting splits it | share of launches the model touches | share of demand it touches | the "
              "excluded launches' gain under the model |", "|---|---|---|---|---|---|---|---|"]
    for lab, _, _ in LEADS:
        S = R[R["lead"] == lab].groupby("sample")[["max", "counting", "model", "scoped", "budget", "n", "n_model",
                                                    "model_gain_ex"]].sum()
        gm = 100 * (S["model"] - S["counting"]) / S["max"]
        gs = 100 * (S["scoped"] - S["counting"]) / S["max"]
        gb = 100 * (S["budget"] - S["counting"]) / S["max"]
        gx = 100 * S["model_gain_ex"] / S["max"]
        dem = T[~T[col]].groupby("sample")["y"].sum() / T.groupby("sample")["y"].sum()
        f = lambda s, d=2: f"{s.mean():+.{d}f} ({s.min():+.{d}f} to {s.max():+.{d}f})"
        lines.append(f"| {lab} | {f(gm)} | {f(gs)} | {f(gs - gm)} | {f(gb)} | {100 * (S['n_model'] / S['n']).mean():.0f}% | "
                     f"{100 * dem.mean():.0f}% | {f(gx)} |")
    lines.append("")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
