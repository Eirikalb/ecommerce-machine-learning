"""E134: what a month of shadow mode would have shown at Villoid size, and whether one month is long enough.

Usage: python shadow_sim.py <out markdown> <aug npz>:<data dir> <plan dir>:<data dir> [<plan dir>:<data dir> ...]
  <aug npz>   window_dump.py output on one replica sample for launches 2020-08-01..18 (--horizon 35: weeks 2-5)
  <plan dir>  plan_dump.py outputs plan0..6.npz of the 7 rolling windows on a replica sample (weeks 2-8)

Readouts, as SHADOW.md defines them, on a set of launches (one shadow month):
  ranking  units captured within department (departments with 10+ launches in the month; top 10% = max(1, 10%)),
           pooled over departments, mean of W = 1..3: model minus the rule of thumb (sort by early units).
  margin   the season replay, plan right (department totals right for both rules; set-up A): the model rule (pre-buy
           split by the W=0 forecast, Poisson CR 0.6 reorder around the day-2 forecast) minus the counting rule (even
           pre-buy, reorder by 2-day units). Each launch's own weekly sales. Villoid's calibrated economics: price 1,
           unit cost 0.365, outlet 0.20. Gain in points of the best possible margin (0.635 x units). 2-week supplier:
           90% pre-buy, reorder lands at the start of week 3; 4-week supplier: 100% pre-buy.
           After 4 weeks the replay covers weeks 2-5; after 8 weeks weeks 2-8.
Intervals: 90% bootstrap over departments within the month (1000 draws), what Villoid could compute from its own
month. Part 2 cuts each window into calendar months (about 14 months x 5 samples) to see how much one month varies.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

OUT = sys.argv[1]
AUG = sys.argv[2].split(":")
PLANS = [a.split(":") for a in sys.argv[3:]]
COST, SALV, CR = 0.365, 0.20, 0.6
MINM = 10
RNG = np.random.default_rng(0)
NB = 1000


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


def weekly(data, ids):
    tx = pd.read_parquet(os.path.join(os.path.expanduser(data), "transactions.parquet"), columns=["t_dat", "article_id"])
    day = (pd.to_datetime(tx["t_dat"]) - pd.Timestamp("2018-09-20")).dt.days.values
    tx = pd.DataFrame({"a": tx["article_id"].values, "d": day})
    tx = tx[tx["a"].isin(set(ids))]
    fd = tx.groupby("a")["d"].min()
    tx["aw"] = (tx["d"] - tx["a"].map(fd).values) // 7
    wk = (tx[(tx["aw"] >= 1) & (tx["aw"] <= 7)].groupby(["a", "aw"]).size().unstack(fill_value=0)
          .reindex(columns=range(1, 8), fill_value=0))
    return wk, fd


def per_dept(z, keep, wk, nweeks, ny):
    """per department: ranking (captured, best for model and naive, W=1..3) and margin gains (2w, 4w) in units.
    y covers the first ny outcome weeks; the readout uses the first nweeks of them (each launch's own weekly shares)."""
    ids, y, grp = z["ids"][keep], z["y"][keep].astype(float), np.asarray(z["grp"])[keep]
    Yall = wk.reindex(ids).fillna(0).values[:, :ny].astype(float)
    tot = Yall.sum(1)
    D = np.where(tot[:, None] > 0, y[:, None] * Yall[:, :nweeks] / np.maximum(tot, 1)[:, None], y[:, None] / ny)
    rows = []
    for g in np.unique(grp):
        i = np.where(grp == g)[0]
        r = {"grp": g, "n": len(i), "max": (1 - COST) * D[i].sum()}
        k = max(1, int(len(i) * 0.1))
        yi = D[i].sum(1)
        r["best"] = np.sort(yi)[::-1][:k].sum()
        for W in (1, 2, 3):
            r[f"m{W}"] = yi[np.argsort(-z[f"p{W}"][keep][i], kind="stable")[:k]].sum()
            r[f"n{W}"] = yi[np.argsort(-z[f"naive{W}"][keep][i], kind="stable")[:k]].sum()
        V = yi.sum()
        for lab, fv, arr in (("2w", 0.9, 3), ("4w", 1.0, 99)):
            In, Rn = split(fv * V, np.ones(len(i))), split((1 - fv) * V, z["naive2"][keep][i])
            Im = split(fv * V, np.expm1(z["p0"][keep][i]))
            sh = np.maximum(poisson.ppf(CR, np.maximum(split(V, np.exp(z["p2"][keep][i])), 1e-6)) - Im, 0)
            Rm = split((1 - fv) * V, sh if sh.sum() > 0 else np.exp(z["p2"][keep][i]))
            r[f"g{lab}"] = (margin(D[i], Im, Rm, arr) - margin(D[i], In, Rn, arr)).sum()
        rows.append(r)
    return pd.DataFrame(rows)


def readout(T):
    """edge (units captured, model - naive, mean W1-3; departments with MINM+ launches) and margin gains in points"""
    R = T[T["n"] >= MINM]
    edge = np.mean([(R[f"m{W}"].sum() - R[f"n{W}"].sum()) / R["best"].sum() for W in (1, 2, 3)]) if len(R) else np.nan
    return {"edge": edge, "g2w": 100 * T["g2w"].sum() / T["max"].sum(), "g4w": 100 * T["g4w"].sum() / T["max"].sum(),
            "depts": len(T), "rdepts": len(R), "launches": int(T["n"].sum())}


def boot(T):
    out = []
    for _ in range(NB):
        out.append(readout(T.iloc[RNG.integers(0, len(T), len(T))]))
    B = pd.DataFrame(out)
    return {k: (np.nanpercentile(B[k], 5), np.nanpercentile(B[k], 95), np.nanstd(B[k])) for k in ("edge", "g2w", "g4w")}


lines = ["# E134: a month of shadow mode on the Villoid replica", "",
         f"Calibrated economics (cost {COST}, outlet {SALV}); plan right; 90% intervals by department bootstrap within "
         "the month. Edge = units captured, model minus rule of thumb, mean of day 1-3 (departments with "
         f"{MINM}+ launches). Gains in points of the best possible margin.", ""]

# ---- part 1: August 2020, one sample
z = dict(np.load(AUG[0], allow_pickle=True))
wk, fd = weekly(AUG[1], z["ids"])
keep = np.ones(len(z["ids"]), bool)
T = per_dept(z, keep, wk, 4, 4)
r, b = readout(T), boot(T)
lines += ["## 1. The August 2020 shadow month (launches 1-18 August, readout after 4 weeks: weeks 2-5)", "",
          f"{r['launches']} launches in {r['depts']} departments; {r['rdepts']} departments with {MINM}+ launches for "
          "the ranking readout.", "",
          "| readout | value | 90% interval | standard error |", "|---|---|---|---|",
          f"| ranking edge (units captured) | {r['edge']:+.3f} | {b['edge'][0]:+.3f} to {b['edge'][1]:+.3f} | "
          f"{b['edge'][2]:.3f} |",
          f"| margin gain, 2-week supplier, points | {r['g2w']:+.2f} | {b['g2w'][0]:+.2f} to {b['g2w'][1]:+.2f} | "
          f"{b['g2w'][2]:.2f} |",
          f"| margin gain, 4-week supplier, points | {r['g4w']:+.2f} | {b['g4w'][0]:+.2f} to {b['g4w'][1]:+.2f} | "
          f"{b['g4w'][2]:.2f} |", ""]

# ---- part 2: one month cut out of the 7 windows, 5 samples, readouts after 4 and 8 weeks
rec = []
for si, (D, data) in enumerate(PLANS):
    zs = [dict(np.load(os.path.join(D, f"plan{w}.npz"), allow_pickle=True)) for w in range(7)]
    wk, fd = weekly(data, np.concatenate([q["ids"][q["scored"]] for q in zs]))
    for w, q in enumerate(zs):
        sc = np.asarray(q["scored"], bool)
        month = (pd.Timestamp("2018-09-20") + pd.to_timedelta(fd.reindex(q["ids"]).fillna(-1).values, "D")).to_period("M")
        for m in sorted(set(month[sc])):
            keep = sc & (month == m)
            if keep.sum() < 50:
                continue
            for nw, lab in ((4, "4 weeks"), (7, "8 weeks")):
                T = per_dept(q, keep, wk, nw, 7)
                r = readout(T)
                bb = boot(T)
                rec.append({"sample": si, "window": w, "month": str(m), "readout": lab, **r,
                            **{f"se_{k}": v[2] for k, v in bb.items()},
                            **{f"lo_{k}": v[0] for k, v in bb.items()}})
P = pd.DataFrame(rec)
lines += ["## 2. How much does one month vary? (5 samples x the calendar months of the 7 windows)", "",
          "| readout after | months | launches per month | edge: mean (sd across months) | within-month se | "
          "edge > 0 | 2-week gain: mean (sd) | se | gain > 0 | 90% lower bound > 0 | 4-week gain: mean (sd) | se | "
          "gain > 0 | 90% lower bound > 0 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for lab, Q in P.groupby("readout", sort=False):
    lines.append(f"| {lab} | {len(Q)} | {Q['launches'].median():.0f} | {Q['edge'].mean():+.3f} ({Q['edge'].std():.3f}) | "
                 f"{Q['se_edge'].median():.3f} | {100 * (Q['edge'] > 0).mean():.0f}% | {Q['g2w'].mean():+.2f} "
                 f"({Q['g2w'].std():.2f}) | {Q['se_g2w'].median():.2f} | {100 * (Q['g2w'] > 0).mean():.0f}% | "
                 f"{100 * (Q['lo_g2w'] > 0).mean():.0f}% | {Q['g4w'].mean():+.2f} ({Q['g4w'].std():.2f}) | "
                 f"{Q['se_g4w'].median():.2f} | {100 * (Q['g4w'] > 0).mean():.0f}% | {100 * (Q['lo_g4w'] > 0).mean():.0f}% |")
lines += ["", "**Months of shadow mode needed** to tell the mean gain from zero (one-sided 5% test, 90% power), using the "
          "sd across months: n = ((1.645 + 1.282) x sd / mean)^2.", "",
          "| readout after | edge | 2-week gain | 4-week gain |", "|---|---|---|---|"]
for lab, Q in P.groupby("readout", sort=False):
    need = lambda c: ((norm.ppf(0.95) + norm.ppf(0.9)) * Q[c].std() / Q[c].mean()) ** 2 if Q[c].mean() > 0 else np.inf
    lines.append(f"| {lab} | {need('edge'):.1f} | {need('g2w'):.1f} | {need('g4w'):.1f} |")
lines += ["", "Per month (sample 0):", "", "| month | readout | launches | edge | 2-week gain | 4-week gain |",
          "|---|---|---|---|---|---|"]
for _, x in P[P["sample"] == 0].iterrows():
    lines.append(f"| {x['month']} | {x['readout']} | {x['launches']} | {x['edge']:+.3f} | {x['g2w']:+.2f} | {x['g4w']:+.2f} |")
open(OUT, "w").write("\n".join(lines) + "\n")
P.to_csv(OUT.replace(".md", ".csv"), index=False)
print("\n".join(lines))
