"""E47 (best pre-buy share), E48 (pre-buy from W=0 ranges), E49 (W=0 variants), E50 (open-to-buy across departments).

Usage: python plan_sim.py <plan dump dir (plan<i>.npz)> <out markdown>
Season model (as ops_sens.py): price 1, cost 0.40, outlet salvage 0.20 after week 8; weeks 2-8 demand spread evenly
over 7 weeks, not capped by stock; no markdowns. Each department buys exactly its total weeks 2-8 demand (a perfect
department plan), so only timing and allocation are tested. A share f is bought before launch; the rest is ordered
after 2 days of sales and arrives L weeks later; demand before arrival is served by the pre-buy only.
Naive rules: pre-buy split equally (the department average); reorder split by units sold in 2 days.
Model rules: pre-buy split by the W=0 forecast; reorder split by the shortfall of the W=2 newsvendor quantity
(CR 0.6, calibrated ranges) below the pre-buy (by the W=2 forecast if there is none).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

D, OUT = sys.argv[1:3]
COST, SALV = 0.40, 0.20
POISSON = "--lognormal" not in sys.argv   # E77: Poisson reorder sizing by default
Z = [dict(np.load(os.path.join(D, f"plan{w}.npz"), allow_pickle=True)) for w in range(7)]
for z in Z:
    s = z["scored"]
    for k in [k for k in z if isinstance(z[k], np.ndarray) and z[k].shape == s.shape and k != "scored"]:
        z[k] = z[k][s]
    z["G"] = [np.asarray(ix) for ix in pd.Series(z["grp"]).groupby(z["grp"]).groups.values()]


def nv(z, W, b, cr=0.6):
    l50, l90 = np.log1p(np.maximum(z[f"q50_{W}"], 0)), np.log1p(np.maximum(z[f"q90_{W}"], 0))
    return np.expm1(l50 + norm.ppf(cr) * np.maximum((l90 + b - l50) / norm.ppf(0.9), 1e-3))


for k, z in enumerate(Z):   # leave-one-window-out P90 calibration for W=0 and W=2
    for W in (0, 2):
        z[f"b{W}"] = np.quantile(np.concatenate([np.log1p(Z[i]["y"]) - np.log1p(np.maximum(Z[i][f"q90_{W}"], 0))
                                                 for i in range(7) if i != k]), 0.9)
    z["nv0"], z["nv2"] = nv(z, 0, z["b0"]), nv(z, 2, z["b2"])


def split(total, w, idx):
    w = np.clip(np.asarray(w, float), 0, None)
    return total * w / w.sum() if w.sum() > 0 else np.full(len(idx), total / len(idx))


def season(y, I, R, arrive):
    rem, val = I.copy(), np.zeros(len(y))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        s = np.minimum(rem, y / 7)
        val += s; rem -= s
    return (val + SALV * rem).sum() - COST * (I.sum() + R.sum())


def run(z, f, L, pre="model", re="model"):
    y = z["y"]
    I, R = np.zeros(len(y)), np.zeros(len(y))
    for idx in z["G"]:
        V = y[idx].sum()
        wpre = {"equal": np.ones(len(idx)), "model": np.expm1(z["p0"][idx]), "nv": z["nv0"][idx]}[pre]
        I[idx] = split(f * V, wpre, idx)
        # E77 default: Poisson newsvendor (CR 0.6) around the W=2 point forecast scaled to the department volume
        tgt = poisson.ppf(0.6, np.maximum(split(V, np.exp(z["p2"][idx]), idx), 1e-6)) if POISSON else z["nv2"][idx]
        short = np.maximum(tgt - I[idx], 0)
        wre = {"naive": z["naive2"][idx], "model": short if short.sum() > 0 else np.exp(z["p2"][idx])}[re]
        R[idx] = split((1 - f) * V, wre, idx)
    return 100 * season(y, I, R, 1 + L) / ((1 - COST) * y.sum())


lines = ["# E47-E50: pre-buy share, pre-buy rules, pre-launch model variants, open-to-buy (seed 0, 7 windows)", "",
         "Price 1, cost 0.40, outlet 0.20; each department buys exactly its weeks 2-8 demand; a share f before launch, "
         "the rest after 2 days of sales arriving L weeks later. Gross margin as % of the best possible.", "",
         "## E47. How much to buy before launch", "",
         "| lead time | rules | f = 30% | 50% | 70% | 90% | 100% (no reorder) | best f | margin at best |",
         "|---|---|---|---|---|---|---|---|---|"]
FS = (0.3, 0.5, 0.7, 0.9, 1.0)
best = {}
for L in (2, 4):
    for name, pre, re in (("naive", "equal", "naive"), ("model", "model", "model")):
        v = [np.mean([run(z, f, L, pre, re) for z in Z]) for f in FS]
        j = int(np.argmax(v))
        best[(L, name)] = (FS[j], v[j], v)
        lines.append(f"| {L} weeks | {name} | " + " | ".join(f"{x:.1f}%" for x in v) + f" | {FS[j]:.0%} | {v[j]:.1f}% |")
for L in (2, 4):
    (fn, vn, _), (fm, vm, _) = best[(L, "naive")], best[(L, "model")]
    lines.append(f"\nLead time {L} weeks: naive is best at f = {fn:.0%} ({vn:.1f}%), the model at f = {fm:.0%} "
                 f"({vm:.1f}%): **{vm - vn:+.1f} points** at each one's best.")
lines += ["", "## E48. Pre-buy rule (model reorders, lead time 2 and 4 weeks)", "",
          "| lead time | f | equal (department average) | W=0 forecast-proportional | W=0 newsvendor quantile (CR 0.6) |",
          "|---|---|---|---|---|"]
for L in (2, 4):
    for f in (0.5, 0.7, 0.9):
        r = [np.mean([run(z, f, L, p, "model") for z in Z]) for p in ("equal", "model", "nv")]
        lines.append(f"| {L} weeks | {f:.0%} | {r[0]:.1f}% | {r[1]:.1f}% | {r[2]:.1f}% |")


def uc_wc(p, y, G):
    num = den = c = nw = 0.0
    for idx in G:
        k = max(1, int(len(idx) * 0.1))
        tt = idx[np.argsort(-y[idx], kind="stable")[:k]]
        pt = idx[np.argsort(-p[idx], kind="stable")[:k]]
        num += y[pt].sum(); den += y[tt].sum(); c += len(np.intersect1d(tt, pt)); nw += k
    return num / den, c / nw


lines += ["", "## E49. Pre-launch (W=0) model variants", "",
          "| W=0 model | units captured | top-10% winner rate | windows up vs E43 (units) |", "|---|---|---|---|"]
base = [uc_wc(z["p0"], z["y"], z["G"]) for z in Z]
for name, key in (("E43 (merged)", "p0"), ("+ launch price", "v_price"), ("+ season-matched weights x2", "v_season"),
                  ("+ both", "v_both")):
    r = [uc_wc(z[key], z["y"], z["G"]) for z in Z]
    up = sum(a[0] > b[0] for a, b in zip(r, base))
    lines.append(f"| {name} | {np.mean([x[0] for x in r]):.4f} | {np.mean([x[1] for x in r]):.4f} | "
                 f"{'–' if key == 'p0' else f'{up}/7'} |")

lines += ["", "## E50. Open-to-buy across departments (windows 2-6, all bought before launch)", "",
          "Budget = total weeks 2-8 demand of the scored departments; within a department the budget is split by the "
          "W=0 forecast in every case.", "", "| allocation across departments | gross margin, % of max | windows ahead of last year |",
          "|---|---|---|"]
res = {}
for k in range(2, 7):
    z = Z[k]
    y, dep = z["y"], z["dept"]
    deps = np.unique(dep)
    B = y.sum()
    ly = pd.Series(z["ly_units"], index=z["ly_dept"]).reindex(deps)
    ly = ly.fillna(ly.mean() if ly.notna().any() else 1.0)
    fc = pd.Series(np.expm1(z["p0"])).groupby(dep).sum().reindex(deps)
    actual = pd.Series(y).groupby(dep).sum().reindex(deps)
    for name, share in (("last year's department shares", ly / ly.sum()), ("W=0 forecast", fc / fc.sum()),
                        ("equal per launch (no department plan)", pd.Series(dep).value_counts().reindex(deps) / len(dep)),
                        ("perfect (actual demand)", actual / actual.sum())):
        I = np.zeros(len(y))
        for d_, sh in share.items():
            ix = np.where(dep == d_)[0]
            I[ix] = split(B * sh, np.expm1(z["p0"][ix]), ix)
        res.setdefault(name, []).append(100 * season(y, I, np.zeros(len(y)), 99) / ((1 - COST) * B))
lyr = np.array(res["last year's department shares"])
for name, v in res.items():
    v = np.array(v)
    lines.append(f"| {name} | {v.mean():.1f}% | {'–' if name.startswith('last') else f'{int((v > lyr).sum())}/5'} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
