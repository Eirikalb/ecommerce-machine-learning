"""E113: open-to-buy across departments (E107) combined with the within-department pre-buy and reorder rule (E108).

Usage: python combo_sim.py <out markdown> [--csv <per-sample levels csv>] <plan dir>:<data dir> [...]
Windows 2-6 (the ones with a same-period last year). The season's budget B = the scored launches' total weeks 2-8
demand. It is split across departments (department_no) by
  ly    last year's department units (the counting retailer's plan),
  fc    the W=0 forecast summed per department (the model's plan),
  true  actual demand (a perfect plan; the E108 set-up),
and within each department by the rule:
  naive  pre-buy share f split evenly, the rest reordered after 2 days by 2-day units;
  model  pre-buy f by the W=0 forecast, the rest by the Poisson (CR 0.6) shortfall of the day-2 forecast scaled to the
         department's budget.
Reorders arrive L = 2 or 4 weeks later. Demand: each launch's own weekly sales (own) or even. Price 1, cost 0.40,
outlet 0.20 (flat) or the churn lookup (value_sim.py). Each arm at its best f from 0.5-1.0, chosen on the mean over
samples. Gains are against naive + ly (counting with last year's shares).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

OUT = sys.argv[1]
CSV = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None
MING = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--min-group=")), 0)   # E116: e.g. 30
# <plan dir>:<data dir>[:<dir with plan{w}.npz holding ly_dept / ly_units>] (E116: the images loop's dumps have no
# last-year volumes; they are data-only - training launches a year earlier by department_no - so they can come from
# this loop's dumps of the same sample)
PAIRS = [a.split(":") for a in sys.argv[2:] if ":" in a]
HERE = os.path.dirname(os.path.abspath(__file__))
LK = pd.read_csv(os.path.join(HERE, "product_value_per_unit.csv"))
BANDS = ["lowest fifth", "second", "middle", "fourth", "highest fifth"]
m_med, s_med = LK["margin_per_unit"].median(), LK["new_customer_share_of_unit_margin"].median()
LKi = LK.set_index(["product_group", "price_band"])
FS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
ARMS = [(r, s) for s in ("ly", "fc", "true") for r in ("naive", "model")]
# E119: practitioner department plans for the counting retailer: last year's shares x the department's recent trend
# (units in the 8 weeks before the window vs the same 8 weeks a year earlier, +10 smoothing, clipped 0.5-2), and a
# 50/50 blend of last year's shares and the forecast
ARMS2 = ARMS + [("naive", "trend"), ("naive", "blend")]
sys.path.insert(0, HERE)
from rolling_eval import WINDOWS_  # noqa: E402


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def season(Dw, I, R, arrive, P, nc):
    rem, val = I.copy(), np.zeros(len(I))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, Dw[:, wk - 1])
        val += x * (P + nc)
        rem -= x
    return (val + 0.2 * P * rem - 0.4 * P * (I + R)).sum()


def buy(rule, f, Vd, ix, p0, p2, n2):
    if rule == "naive":
        return split(f * Vd, np.ones(len(ix))), split((1 - f) * Vd, n2[ix])
    I = split(f * Vd, np.expm1(p0[ix]))
    sh = np.maximum(poisson.ppf(0.6, np.maximum(split(Vd, np.exp(p2[ix])), 1e-6)) - I, 0)
    return I, split((1 - f) * Vd, sh if sh.sum() > 0 else np.exp(p2[ix]))


rows = []
for si, pair in enumerate(PAIRS):
    D, DATA = pair[0], os.path.expanduser(pair[1])
    LYD = pair[2] if len(pair) > 2 else D
    art = pd.read_parquet(os.path.join(DATA, "articles.parquet"),
                          columns=["article_id", "product_group_name"]).set_index("article_id")["product_group_name"]
    tx = pd.read_parquet(os.path.join(DATA, "transactions.parquet"), columns=["t_dat", "article_id", "price"])
    t_min = pd.to_datetime(tx["t_dat"]).min()
    tx["day"] = (pd.to_datetime(tx["t_dat"]) - t_min).dt.days
    tx_dep = pd.read_parquet(os.path.join(DATA, "articles.parquet"), columns=["article_id", "department_no"]
                             ).set_index("article_id")["department_no"].reindex(tx["article_id"]).values
    fd = tx.groupby("article_id")["day"].min()
    tx["aw"] = (tx["day"] - tx["article_id"].map(fd)) // 7
    wkc = (tx[(tx["aw"] >= 1) & (tx["aw"] <= 7)].groupby(["article_id", "aw"]).size().unstack(fill_value=0)
           .reindex(columns=range(1, 8), fill_value=0))
    p3d = tx[tx["day"] < tx["article_id"].map(fd) + 3].groupby("article_id")["price"].mean()
    for w in range(2, 7):
        f = os.path.join(D, f"plan{w}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        sc = z["scored"]
        if MING:   # only departments with at least MING test launches in the window (the images loop scores 30+)
            sc = sc & (pd.Series(z["grp"]).map(pd.Series(z["grp"]).value_counts()).values >= MING)
        ids, y, dep = z["ids"][sc], z["y"][sc].astype(float), z["dept"][sc]
        p0, p2, n2 = z["p0"][sc], z["p2"][sc], z["naive2"][sc].astype(float)
        g = art.reindex(ids).fillna("Other").values
        band = np.minimum((pd.Series(p3d.reindex(ids).values).groupby(g).rank(pct=True).fillna(0.5).values * 5)
                          .astype(int), 4)
        m = np.array([LKi["margin_per_unit"].get((gg, BANDS[b]), m_med) for gg, b in zip(g, band)])
        s = np.array([LKi["new_customer_share_of_unit_margin"].get((gg, BANDS[b]), s_med) for gg, b in zip(g, band)])
        Yw = wkc.reindex(ids).fillna(0).values.astype(float)
        tot = Yw.sum(1)
        shapes = {"own": np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / 7),
                  "even": np.repeat(y[:, None] / 7, 7, axis=1)}
        deps = np.unique(dep)
        DI = [np.where(dep == d_)[0] for d_ in deps]
        B = y.sum()
        zl = z if LYD == D else np.load(os.path.join(LYD, f"plan{w}.npz"), allow_pickle=True)
        ly = pd.Series(zl["ly_units"], index=zl["ly_dept"]).groupby(level=0).sum().reindex(deps)
        ly = ly.fillna(ly.mean() if ly.notna().any() else 1.0).values
        fcd = np.array([np.expm1(p0[ix]).sum() for ix in DI])
        act = np.array([y[ix].sum() for ix in DI])
        share = {"ly": ly / ly.sum(), "fc": fcd / fcd.sum(), "true": act / act.sum()}
        lo_d = (pd.Timestamp(WINDOWS_[w][0]) - t_min).days
        rec = pd.Series(1.0, index=tx_dep[(tx["day"].values >= lo_d - 56) & (tx["day"].values < lo_d)]
                        ).groupby(level=0).sum().reindex(deps).fillna(0).values
        old = pd.Series(1.0, index=tx_dep[(tx["day"].values >= lo_d - 56 - 364) & (tx["day"].values < lo_d - 364)]
                        ).groupby(level=0).sum().reindex(deps).fillna(0).values
        trend = np.clip((rec + 10) / (old + 10), 0.5, 2.0)
        share["trend"] = ly * trend / (ly * trend).sum()
        share["blend"] = 0.5 * share["ly"] + 0.5 * share["fc"]
        stocks = {}
        for rule, sh in ARMS2:
            for fv in FS:
                I, R = np.zeros(len(y)), np.zeros(len(y))
                for d_, ix in enumerate(DI):
                    I[ix], R[ix] = buy(rule, fv, B * share[sh][d_], ix, p0, p2, n2)
                stocks[(rule, sh, fv)] = (I, R)
        for val in ("flat", "lookup"):
            P, nc = (np.ones(len(y)), np.zeros(len(y))) if val == "flat" else (m / 0.6, m * s)
            mx = ((0.6 * P + nc) * y).sum()
            for shp, Dw in shapes.items():
                for L in (2, 4):
                    for (rule, sh, fv), (I, R) in stocks.items():
                        rows.append({"sample": si, "window": w, "val": val, "shape": shp, "L": L, "rule": rule,
                                     "share": sh, "f": fv, "pct": 100 * season(Dw, I, R, 1 + L, P, nc) / mx})
T = pd.DataFrame(rows)
A = T.groupby(["val", "shape", "L", "rule", "share", "f", "sample"])["pct"].mean()
Wn = T.groupby(["val", "shape", "L", "rule", "share", "f", "sample", "window"])["pct"].mean()


def best(val, shp, L, rule, sh):
    fb = max(FS, key=lambda fv: A.loc[(val, shp, L, rule, sh, fv)].mean())
    return fb, A.loc[(val, shp, L, rule, sh, fb)], Wn.loc[(val, shp, L, rule, sh, fb)]


def r_(v):
    return f"{v.mean():+.2f} ({v.min():+.2f} to {v.max():+.2f})"


lines = [f"# E113: open-to-buy and the within-department rule combined ({len(PAIRS)} samples, windows 2-6)", "",
         "Points of margin (% of max) against counting with last year's department shares. Each arm at its best "
         "pre-buy share (shown). Range = min-max of per-sample means; windows = combined ahead of the baseline.", "",
         "| valuation | demand | lead time | counting + last year | open-to-buy only (counting + forecast shares) | "
         "reorder rule only (model + last year) | **both (model + forecast shares)** | sum of the two | overlap | "
         "windows | model + perfect shares |", "|---|---|---|---|---|---|---|---|---|---|---|"]
csv = []
for val in ("flat", "lookup"):
    for shp in ("own", "even"):
        for L in (2, 4):
            r = {(rule, sh): best(val, shp, L, rule, sh) for rule, sh in ARMS2}
            base = r[("naive", "ly")][1]
            otb = r[("naive", "fc")][1] - base
            rr = r[("model", "ly")][1] - base
            both = r[("model", "fc")][1] - base
            perf = r[("model", "true")][1] - base
            wins = int((r[("model", "fc")][2] - r[("naive", "ly")][2] > 0).sum())
            lines.append(f"| {val} | {shp} | {L} weeks | {base.mean():.1f}% (f {r[('naive', 'ly')][0]:.0%}) | "
                         f"{r_(otb)} (f {r[('naive', 'fc')][0]:.0%}) | {r_(rr)} (f {r[('model', 'ly')][0]:.0%}) | "
                         f"**{r_(both)}** (f {r[('model', 'fc')][0]:.0%}) | {(otb + rr).mean():+.2f} | "
                         f"{(otb + rr - both).mean():+.2f} | {wins}/{len(r[('model', 'fc')][2])} | {r_(perf)} |")
            for (rule, sh), (fb, lv, _) in r.items():
                for smp, v in lv.items():
                    csv.append({"val": val, "shape": shp, "L": L, "rule": rule, "share": sh, "f": fb, "sample": smp,
                                "pct": v})
lines += ["", "## E119: which department plan the counting retailer uses (own weeks, flat; the model keeps forecast "
          "budgets)", "", "| lead time | counting retailer's department plan | counting base, % of max | model gain, "
          "points | ratio model / counting - 1 |", "|---|---|---|---|---|"]
for L in (2, 4):
    mo = best("flat", "own", L, "model", "fc")[1]
    for sh, lab in (("ly", "last year's shares"), ("trend", "last year's shares x recent 8-week trend"),
                    ("blend", "half last year's shares, half the forecast"), ("fc", "the model's forecast shares"),
                    ("true", "perfect (actual demand)")):
        bse = best("flat", "own", L, "naive", sh)[1]
        lines.append(f"| {L} weeks | {lab} | {bse.mean():.1f}% ({bse.min():.1f}-{bse.max():.1f}) | "
                     f"{r_(mo - bse)} | {r_(100 * (mo / bse - 1))}% |")
lines += ["", "Same, with perfect department totals for both rules (the E108 comparison on these windows): ", ""]
for val in ("flat", "lookup"):
    for L in (2, 4):
        a = best(val, "own", L, "naive", "true")[1]
        b = best(val, "own", L, "model", "true")[1]
        lines.append(f"- {val}, own weeks, {L} weeks: model minus counting {r_(b - a)}")
if CSV:
    pd.DataFrame(csv).to_csv(CSV, index=False)
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
