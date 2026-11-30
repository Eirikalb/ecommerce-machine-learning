"""E37 (spot losers early, value an earlier markdown) and E39 (operating P&L per window), on the E18a dumps.

Usage: python ops_sim.py <E18a diag dump dir (win<i>.npz)> <quantile dump dir (q<i>.npz)> <out markdown>

Assumptions (stated in the output):
  price 1.00, unit cost 0.40 (60% intake margin), markdown depth 33% (the notebook's median event), elasticity -1.06
  (notebook section 6 event study) -> demand x 0.67^-1.06 = 1.53 while marked down; leftover after week 8 goes to an
  outlet at 0.20. Weeks 2-8 demand (the research target, days 7-55) is spread evenly over 7 weeks and is not capped
  by stock (we only see sales, which H&M's stock already capped). Markdown "early" starts in week 2 (day 7, decided
  after 2 days of sales); "week 4" starts on day 28 and uses the sales seen by then, which under even spreading
  rank articles by their true demand (so the late rule is given perfect loser detection: an optimistic baseline).
Sensitivity: the lift lasts only 4 weeks after the cut (the notebook's lift fades), then demand returns to normal.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

DD, DQ, OUT = sys.argv[1:4]
PRICE, COST, DEPTH, ELAST, SALV = 1.0, 0.40, 0.33, -1.06, 0.20
LIFT = (1 - DEPTH) ** ELAST
RNG = np.random.default_rng(0)


def bottom(p, grp, share):
    flag = np.zeros(len(p), bool)
    for _, idx in pd.Series(p).groupby(grp).groups.items():
        idx = np.asarray(idx)
        k = max(1, int(len(idx) * share))
        flag[idx[np.argsort(p[idx] + 1e-9 * RNG.random(len(idx)), kind="stable")[:k]]] = True   # random tie-break
    return flag


def season(D, S, md_week, lift_weeks=99):
    """per article: weekly demand D/7 over weeks 1..7 (= days 7..55); markdown from week md_week (0 = none)."""
    rem, rev, sold = S.astype(float).copy(), np.zeros(len(D)), np.zeros(len(D))
    for wk in range(1, 8):
        on = (md_week > 0) & (wk >= md_week)
        mult = np.where(on & (wk < md_week + lift_weeks), LIFT, 1.0)
        s = np.minimum(rem, D / 7 * mult)
        rev += s * np.where(on, PRICE * (1 - DEPTH), PRICE)
        sold += s; rem -= s
    return rev + SALV * rem, sold, rem


lines = ["# E37 / E39: early losers, markdown timing and an operating P&L (E18a, seed 0, 7 windows)", "",
         f"Assumptions: price 1, unit cost {COST}, markdown {DEPTH:.0%} with elasticity {ELAST} (demand x {LIFT:.2f} while "
         f"marked down), outlet salvage {SALV} after week 8, weeks 2-8 demand spread evenly, not capped by stock. The "
         "week-4 markdown is given perfect loser detection (sales seen by week 4 rank articles by true demand).", ""]
# E37a: classification
cls = []
for wi in range(7):
    z = np.load(os.path.join(DD, f"win{wi}.npz"), allow_pickle=True)
    s = z["scored"]
    y, grp = z["y"][s], z["grp"][s]
    for share in (0.10, 0.20):
        true = bottom(y, grp, share)
        for W in (1, 2):
            for name, p in (("model", z[f"p{W}"][s]), ("naive", z[f"naive{W}"][s])):
                f = bottom(p, grp, share)
                cls.append({"share": share, "W": W, "rule": name, "tp": (f & true).sum(), "n": f.sum(),
                            "units_flagged": y[f].sum(), "units": y.sum()})
C = pd.DataFrame(cls).groupby(["share", "W", "rule"]).sum()
lines += ["## E37a. Spotting losers (bottom 10% / 20% of the department by weeks 2-8 units)", "",
          "| flag bottom | day | rule | precision = recall | share of all future units in flagged |", "|---|---|---|---|---|"]
for (share, W, rule), r in C.iterrows():
    lines.append(f"| {share:.0%} | {W} | {rule} | {r['tp'] / r['n']:.3f} | {r['units_flagged'] / r['units']:.3f} |")

# E37b + E39: per window P&L
pl = []
for wi in range(7):
    z = np.load(os.path.join(DD, f"win{wi}.npz"), allow_pickle=True)
    q = np.load(os.path.join(DQ, f"q{wi}.npz"), allow_pickle=True)
    s = z["scored"]
    y, grp = z["y"][s], z["grp"][s]
    # stock policies, decided after 2 days: equal split of the department's (perfectly planned) volume; naive split
    # of the same volume by units sold so far; model newsvendor at CR 0.6 on the calibrated ranges (E34)
    oth = [i for i in range(7) if i != wi]
    res90 = []
    for i in oth:
        qi = np.load(os.path.join(DQ, f"q{i}.npz"), allow_pickle=True)
        res90.append(np.log1p(qi["y"][qi["scored"]]) - np.log1p(np.maximum(qi["q90_2"][qi["scored"]], 0)))
    b = np.quantile(np.concatenate(res90), 0.9)
    l50, l90 = np.log1p(np.maximum(q["q50_2"][s], 0)), np.log1p(np.maximum(q["q90_2"][s], 0))
    Snv = np.expm1(l50 + norm.ppf(0.6) * np.maximum((l90 + b - l50) / norm.ppf(0.9), 1e-3))
    Seq, Snaive = np.zeros(len(y)), np.zeros(len(y))
    for _, idx in pd.Series(y).groupby(grp).groups.items():
        idx = np.asarray(idx)
        Seq[idx] = y[idx].sum() / len(idx)
        w = z["naive2"][s][idx]
        Snaive[idx] = y[idx].sum() * w / w.sum()
    flag_model, flag_naive, flag_true = bottom(z["p2"][s], grp, 0.2), bottom(z["naive2"][s], grp, 0.2), bottom(y, grp, 0.2)
    scen = {
        "equal stock, no markdown": (Seq, 0, None),
        "equal stock, week-4 markdown (perfect detection)": (Seq, 4, flag_true),
        "equal stock, early markdown, naive flags": (Seq, 1, flag_naive),
        "equal stock, early markdown, model flags": (Seq, 1, flag_model),
        "NAIVE RULES: naive stock + week-4 markdown": (Snaive, 4, flag_true),
        "MODEL RULES: newsvendor stock + early model markdown": (Snv, 1, flag_model),
        "MODEL stock + week-4 markdown": (Snv, 4, flag_true),
    }
    for name, (S, wk, flag) in scen.items():
        for lw in (99, 4):
            md = np.where(flag, wk, 0) if flag is not None else np.zeros(len(y), int)
            val, sold, left = season(y, S, md, lw)
            pl.append({"window": wi, "scenario": name, "lift": "constant" if lw == 99 else "4 weeks",
                       "revenue": val.sum(), "cogs": COST * S.sum(), "margin": val.sum() - COST * S.sum(),
                       "units_sold": sold.sum(), "stock": S.sum(), "left": left.sum(), "demand": y.sum(),
                       "max_margin": (PRICE - COST) * y.sum()})
P = pd.DataFrame(pl)
P["margin_pct_max"] = 100 * P["margin"] / P["max_margin"]
T = P.groupby(["lift", "scenario"], sort=False)[["margin", "max_margin", "units_sold", "stock", "left"]].sum()
lines += ["", "## E37b / E39. Season P&L, pooled over 7 windows (gross margin as % of the best possible)", "",
          "| lift | scenario | gross margin, % of max | sell-through | units left for outlet, % of stock |",
          "|---|---|---|---|---|"]
for (lift, sc), r in T.iterrows():
    lines.append(f"| {lift} | {sc} | {100 * r['margin'] / r['max_margin']:.1f}% | {100 * r['units_sold'] / r['stock']:.0f}% "
                 f"| {100 * r['left'] / r['stock']:.0f}% |")
lines += ["", "## E39. Per window (constant lift): gross margin % of max, naive rules vs model rules", "",
          "| window | naive rules | model rules | difference (points) |", "|---|---|---|---|"]
pc = P[P["lift"] == "constant"].pivot(index="window", columns="scenario", values="margin_pct_max")
a, m = pc["NAIVE RULES: naive stock + week-4 markdown"], pc["MODEL RULES: newsvendor stock + early model markdown"]
for w in range(7):
    lines.append(f"| {w} | {a[w]:.1f}% | {m[w]:.1f}% | {m[w] - a[w]:+.1f} |")
lines.append(f"| mean | {a.mean():.1f}% | {m.mean():.1f}% | {(m - a).mean():+.1f} (ahead in {(m > a).sum()}/7) |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
