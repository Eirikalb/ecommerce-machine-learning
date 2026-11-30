"""E105: early markdown of predicted losers on the Villoid replica samples.

The launches the model ranks in the bottom 30% of their department after 2 (or 3) days of sales are marked down
from life week 3 (day 14). Compared with the counting rule's bottom 30% (2- or 3-day units, random tie-break), with
no early markdown, and with two upper bounds (true bottom 30%; largest stock against the forecast).

Usage: python markdown_sim.py <out markdown> <plan dir>:<data dir> [<plan dir>:<data dir> ...]
  plan dir: plan{w}.npz from plan_dump.py; data dir: the replica sample (transactions.parquet, articles.parquet).

Assumptions (also printed in the output):
  price 1, unit cost 0.40, outlet 0.20 for anything left after week 8 (flat valuation); or each unit valued by the
  churn loop's lookup (product_value_per_unit.csv: margin m, new-customer share s; price m / 0.6, and the
  new-customer value m s is earned on every unit sold, full price or cut).
  Weeks 2-8 units (the target) are full-price demand, spread evenly over 7 weeks and capped by stock.
  A cut of depth d multiplies weekly demand by (1 - d) ** e for as long as it lasts (to week 8). e = -1.55 (churn C80,
  pooled difference in differences on 8,195 first markdowns of the Villoid replica, median depth 25%); e = -1.06
  (the notebook's event study) as a sensitivity. Extra demand is new demand (no cannibalisation of other launches).
  Stock follows the E47 rules and does not react to the cut: naive = 90% even pre-buy + reorder by 2-day units;
  model = 70% pre-buy by the W=0 forecast + Poisson reorder at CR 0.6; reorders decided at day 2, arriving in life
  week 4 (2-week lead time). Each department buys its true weeks 2-8 total.
Also measured: when H&M itself first cuts these launches (weekly mean paid price <= 90% of the median paid price in
the first two weeks, in two consecutive weeks with sales, from life week 3 on), overall and by flag.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

OUT = sys.argv[1]
WEEKLY = "--weekly" in sys.argv   # E105b: spread weeks 2-8 units by each launch's own weekly sales, not evenly
PAIRS = [a.split(":") for a in sys.argv[2:] if a != "--weekly"]
HERE = os.path.dirname(os.path.abspath(__file__))
LK = pd.read_csv(os.path.join(HERE, "product_value_per_unit.csv"))
BANDS = ["lowest fifth", "second", "middle", "fourth", "highest fifth"]
m_med, s_med = LK["margin_per_unit"].median(), LK["new_customer_share_of_unit_margin"].median()
LKi = LK.set_index(["product_group", "price_band"])
COST, SALV, SHARE, ARRIVE = 0.40, 0.20, 0.30, 3
# (label, elasticity, depth, first marked-down season week; season week 1 = life week 2)
SETTINGS = [("main: 25% cut from week 3, e -1.55", -1.55, 0.25, 2),
            ("e -1.06", -1.06, 0.25, 2),
            ("33% cut", -1.55, 0.33, 2),
            ("cut from week 5", -1.55, 0.25, 4)]
ARMS = ["model bottom 30%, day 2", "counting bottom 30%, day 2", "model bottom 30%, day 3",
        "counting bottom 30%, day 3", "model: most stock per forecast unit, day 2",
        "counting: most stock per 2-day unit", "true bottom 30% (upper bound)",
        "model: stock above 1.5x the day-2 forecast", "cut exactly where it pays (upper bound)"]
ST = ["day 14 sell-through: stock > 1.5x projected from week-2 sales",
      "day 14: stock > 1.5x projected, half week-2 sales, half model forecast"]
if WEEKLY:
    ARMS += ST


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def groups(grp):
    return [np.asarray(ix) for ix in pd.Series(np.arange(len(grp))).groupby(grp).groups.values()]


def bottom(score, G, rng):
    flag = np.zeros(len(score), bool)
    for ix in G:
        k = int(round(len(ix) * SHARE))
        if k:
            flag[ix[np.argsort(score[ix] + 1e-9 * rng.random(len(ix)), kind="stable")[:k]]] = True
    return flag


def stock(rule, y, G, p0, p2, n2):
    I, R, fc = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for ix in G:
        V = y[ix].sum()
        if rule == "naive":
            I[ix], R[ix] = split(0.9 * V, np.ones(len(ix))), split(0.1 * V, n2[ix])
            fc[ix] = split(V, n2[ix] + 0.5)
        else:
            I[ix] = split(0.7 * V, np.expm1(p0[ix]))
            f = split(V, np.exp(p2[ix]))
            sh = np.maximum(poisson.ppf(0.6, np.maximum(f, 1e-6)) - I[ix], 0)
            R[ix] = split(0.3 * V, sh if sh.sum() > 0 else np.exp(p2[ix]))
            fc[ix] = f
    return I, R, fc


def season_vec(Dw, I, R, md, start, lift, depth, P, nc):
    """Dw: (n, 7) full-price demand in season weeks 1..7 (life weeks 2..8)."""
    rem, val = I.copy(), np.zeros(len(I))
    for wk in range(1, 8):
        if wk == ARRIVE:
            rem = rem + R
        on = md & (wk >= start)
        x = np.minimum(rem, Dw[:, wk - 1] * np.where(on, lift, 1.0))
        val += x * (P * np.where(on, 1 - depth, 1.0) + nc)
        rem -= x
    return val + P * SALV * rem - P * COST * (I + R), rem


def season(y, I, R, md, start, lift, depth, P, nc):
    v, rem = season_vec(y, I, R, md, start, lift, depth, P, nc)
    return v.sum(), rem.sum(), (I + R).sum()


rows, flags, match = [], [], []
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
    p3d = tx[tx["aw"] == 0].loc[lambda t: t["day"] < t["article_id"].map(fd) + 3].groupby("article_id")["price"].mean()
    for w in range(7):
        f = os.path.join(D, f"plan{w}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        sc = z["scored"]
        ids, y, grp = z["ids"][sc], z["y"][sc].astype(float), z["grp"][sc]
        p0, p2, n2 = z["p0"][sc], z["p2"][sc], z["naive2"][sc].astype(float)
        p3 = z["p3"][sc] if "p3" in z.files else p2
        n3 = z["naive3"][sc].astype(float) if "naive3" in z.files else n2
        G = groups(grp)
        rng = np.random.default_rng(1000 * si + w)
        Yw = wkc.reindex(ids).fillna(0).values.astype(float)
        tot = Yw.sum(1)
        match.append(np.mean(np.abs(tot - y) < 0.5))
        if WEEKLY:
            Dw = np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / 7)
        else:
            Dw = np.repeat(y[:, None] / 7, 7, axis=1)
        g = art.reindex(ids).fillna("Other").values
        band = np.minimum((pd.Series(p3d.reindex(ids).values).groupby(g).rank(pct=True).fillna(0.5).values * 5)
                          .astype(int), 4)
        m = np.array([LKi["margin_per_unit"].get((gg, BANDS[b]), m_med) for gg, b in zip(g, band)])
        s = np.array([LKi["new_customer_share_of_unit_margin"].get((gg, BANDS[b]), s_med) for gg, b in zip(g, band)])
        sel = {"model bottom 30%, day 2": bottom(p2, G, rng), "counting bottom 30%, day 2": bottom(n2, G, rng),
               "model bottom 30%, day 3": bottom(p3, G, rng), "counting bottom 30%, day 3": bottom(n3, G, rng),
               "true bottom 30% (upper bound)": bottom(y, G, rng)}
        flags.append(pd.DataFrame({"sample": si, "window": w, "a": ids, "model": sel["model bottom 30%, day 2"],
                                   "counting": sel["counting bottom 30%, day 2"],
                                   "true": sel["true bottom 30% (upper bound)"]}))
        fcm, fcn = stock("model", y, G, p0, p2, n2)[2], stock("naive", y, G, p0, p2, n2)[2]
        for srule in ("model", "naive"):
            I, R, _ = stock(srule, y, G, p0, p2, n2)
            sel2 = dict(sel)
            sel2["model: most stock per forecast unit, day 2"] = bottom(-(I + R) / np.maximum(fcm, 1e-6), G, rng)
            sel2["counting: most stock per 2-day unit"] = bottom(-(I + R) / np.maximum(fcn, 1e-6), G, rng)
            sel2["model: stock above 1.5x the day-2 forecast"] = (I + R) > 1.5 * fcm
            # day 14: on hand after week 2 plus the reorder in transit, against the projected weeks 3-8 demand
            x1 = np.minimum(I, Dw[:, 0])
            avail, proj_st, proj_m = I - x1 + R, 6 * (x1 + 0.25), 6 / 7 * fcm
            sel2[ST[0]] = avail > 1.5 * proj_st
            sel2[ST[1]] = avail > 1.5 * (0.5 * proj_st + 0.5 * proj_m)
            for val in ("flat", "lookup"):
                P, nc = (np.ones(len(y)), np.zeros(len(y))) if val == "flat" else (m / 0.6, m * s)
                mx = ((P * (1 - COST) + nc) * y).sum()
                none = season(Dw, I, R, np.zeros(len(y), bool), 99, 1.0, 0.0, P, nc)
                nv = season_vec(Dw, I, R, np.zeros(len(y), bool), 99, 1.0, 0.0, P, nc)[0]
                for lab, e, d, st in SETTINGS:
                    sel2["cut exactly where it pays (upper bound)"] = (
                        season_vec(Dw, I, R, np.ones(len(y), bool), st, (1 - d) ** e, d, P, nc)[0] > nv + 1e-12)
                    rows.append({"sample": si, "window": w, "stock": srule, "val": val, "setting": lab,
                                 "arm": "no early markdown", "pct": 100 * none[0] / mx, "left": 100 * none[1] / none[2],
                                 "share": 0.0})
                    for arm in ARMS:
                        r = season(Dw, I, R, sel2[arm], st, (1 - d) ** e, d, P, nc)
                        rows.append({"sample": si, "window": w, "stock": srule, "val": val, "setting": lab, "arm": arm,
                                     "pct": 100 * r[0] / mx, "left": 100 * r[1] / r[2],
                                     "share": 100 * (P * (1 - COST) * y)[sel2[arm]].sum() / mx})
    # H&M's own first cut for the scored launches of this sample
    F = pd.concat([f for f in flags if f["sample"].iloc[0] == si])
    t = tx[tx["article_id"].isin(F["a"]) & (tx["aw"] <= 25)]
    ref = t[t["aw"] <= 1].groupby("article_id")["price"].median()
    wk = t.groupby(["article_id", "aw"])["price"].mean().reset_index()
    wk["cut"] = wk["price"] <= 0.9 * wk["article_id"].map(ref)
    wk["nxt"] = wk.groupby("article_id")["cut"].shift(-1).fillna(False).astype(bool)
    first = wk[wk["cut"] & wk["nxt"] & (wk["aw"] >= 2)].groupby("article_id")["aw"].min() + 1   # life week
    for f_ in flags:
        if f_["sample"].iloc[0] == si:
            f_["first_cut"] = f_["a"].map(first)

T = pd.DataFrame(rows)
A = T.groupby(["stock", "val", "setting", "arm", "sample"], sort=False)[["pct", "left", "share"]].mean().reset_index()
base = A[A["arm"] == "no early markdown"].set_index(["stock", "val", "setting", "sample"])["pct"]
A["gain"] = A["pct"] - A.set_index(["stock", "val", "setting", "sample"]).index.map(base)
W = T.pivot_table(index=["stock", "val", "setting", "sample", "window"], columns="arm", values="pct")


def rng_(v):
    return f"{v.mean():+.2f} ({v.min():+.2f} to {v.max():+.2f})"


def lvl(v):
    return f"{v.mean():.1f}% ({v.min():.1f}-{v.max():.1f})"


ns = len(PAIRS)
shape = ("spread over weeks 2-8 like each launch's own weekly sales on the replica (E105b; day-14 rules see week-2 "
         f"sales; weekly counts match the dump's total for {100 * np.mean(match):.0f}% of launches, the rest even)"
         if WEEKLY else "even over 7 weeks")
lines = [f"# E105{'b' if WEEKLY else ''}: early markdown of predicted losers (Villoid replica, {ns} samples x 7 windows)",
         "",
         "Assumptions: price 1, cost 0.40, outlet 0.20 after week 8 (flat), or the churn lookup's value per unit. Weeks "
         f"2-8 units are full-price demand, {shape}, capped by stock. A cut of depth d multiplies demand by "
         "(1 - d)^e until week 8: e = -1.55 (churn C80, 8,195 first markdowns on this replica, median depth 25%; "
         "25% cut -> x1.56), e = -1.06 as a sensitivity (x1.36). The extra demand is new, not taken from other launches. "
         "Stock (E47 rules, 2-week reorders) does not react to the cut. Flags: 30% of each department with the lowest "
         "day-2 (day-3) forecast or units, random tie-break; the dumps hold forecasts to day 3, not day 7. Ranges are "
         "the min-max of the per-sample 7-window means.", "",
         "## Main setting: 25% cut from life week 3 (day 14), e = -1.55, model stock rule, flat valuation", "",
         "| who is cut | margin, % of max | vs no early markdown (points) | windows better than none | "
         "units left for outlet, % of stock | full-price margin of the cut launches, % of max |",
         "|---|---|---|---|---|---|"]
key = ("model", "flat", SETTINGS[0][0])
for arm in ["no early markdown"] + ARMS:
    a = A[(A["stock"] == key[0]) & (A["val"] == key[1]) & (A["setting"] == key[2]) & (A["arm"] == arm)]
    w_ = W.loc[key]
    better = "" if arm == "no early markdown" else f"{int((w_[arm] > w_['no early markdown']).sum())}/{len(w_)}"
    lines.append(f"| {arm} | {lvl(a['pct'])} | {'' if arm == 'no early markdown' else rng_(a['gain'])} | {better} | "
                 f"{a['left'].mean():.1f}% | {a['share'].mean():.1f}% |")
lines += ["", "## Model flags against counting flags, every setting", "",
          "Points of margin (% of max) vs no early markdown; last columns: model bottom 30% minus counting bottom 30% "
          "(day 2) and windows where the model's flags beat the counting flags.", "",
          "| stock rule | valuation | setting | model bottom 30% | counting bottom 30% | model minus counting | "
          "windows | true bottom 30% | stock above 1.5x forecast | cut exactly where it pays |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for srule in ("model", "naive"):
    for val in ("flat", "lookup"):
        for lab, *_ in SETTINGS:
            b = A[(A["stock"] == srule) & (A["val"] == val) & (A["setting"] == lab)].set_index(["arm", "sample"])["gain"]
            mo, co = b.loc[ARMS[0]], b.loc[ARMS[1]]
            w_ = W.loc[(srule, val, lab)]
            lines.append(f"| {srule} | {val} | {lab} | {rng_(mo)} | {rng_(co)} | {rng_(mo - co)} | "
                         f"{int((w_[ARMS[0]] > w_[ARMS[1]]).sum())}/{len(w_)} | {rng_(b.loc[ARMS[6]])} | "
                         f"{rng_(b.loc[ARMS[7]])} | {rng_(b.loc[ARMS[8]])} |")
lines += ["", "## Whole rule sets (flat valuation, main markdown setting)", "",
          "| rules | margin, % of max |", "|---|---|"]
for srule, arm, lab in (("naive", "no early markdown", "counting stock, no early markdown"),
                        ("naive", ARMS[1], "counting stock + counting flags cut"),
                        ("model", "no early markdown", "model stock, no early markdown"),
                        ("model", ARMS[0], "model stock + model flags cut")):
    a = A[(A["stock"] == srule) & (A["val"] == "flat") & (A["setting"] == SETTINGS[0][0]) & (A["arm"] == arm)]
    lines.append(f"| {lab} | {lvl(a['pct'])} |")
F = pd.concat(flags)
lines += ["", "## When H&M itself first cuts these launches (sales prices, all samples pooled)", "",
          "| launches | n | first cut by life week 8 | first cut by week 26 | median life week of first cut |",
          "|---|---|---|---|---|"]
for lab, msk in (("all scored", np.ones(len(F), bool)), ("model bottom 30% (day 2)", F["model"].values),
                 ("counting bottom 30% (day 2)", F["counting"].values), ("true bottom 30%", F["true"].values),
                 ("not in the true bottom 30%", ~F["true"].values)):
    c = F.loc[msk, "first_cut"]
    lines.append(f"| {lab} | {int(msk.sum())} | {100 * (c <= 8).mean():.0f}% | {100 * c.notna().mean():.0f}% | "
                 f"{c.median():.0f} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
