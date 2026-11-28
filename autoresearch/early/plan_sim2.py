"""E52 (drop-ship / consignment mix), E54 (buy-depth cap per product), E55 (confidence-gated reorder).

Usage: python plan_sim2.py <plan dump dir (plan<i>.npz)> <out markdown>
Same season model and rules as plan_sim.py (price 1, cost 0.40, demand spread evenly over weeks 2-8, each
department buys exactly its demand unless stated). The W=0 forecast is the merged E49 model (dump key v_both).
E52: a random (fixed seed) share of departments is drop-ship / consignment: no pre-buy, the whole buy placed after
     2 days of sales arriving in time for week 2, unsold units returned to the brand at 0.8 of cost (0.32); the
     other departments: 90% pre-buy, 4-week lead time, outlet salvage 0.20.
E54: the model's pre-buy per product capped at c x the department's average buy per product (the excess goes to
     the other products in proportion to the forecast); 1.5x and 2x.
E55: reorder sized by the model, not fixed: max(0, W=2 newsvendor quantity - pre-buy) for every product (ungated),
     or only where the calibrated P10 of the W=2 range exceeds the pre-buy left at arrival (gated).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

D, OUT = sys.argv[1:3]
COST = 0.40
POISSON = "--lognormal" not in sys.argv   # E77: Poisson reorder sizing by default
Z = [dict(np.load(os.path.join(D, f"plan{w}.npz"), allow_pickle=True)) for w in range(7)]
for z in Z:
    s = z["scored"]
    for k in [k for k in z if isinstance(z[k], np.ndarray) and z[k].shape == s.shape and k != "scored"]:
        z[k] = z[k][s]
    z["G"] = [np.asarray(ix) for ix in pd.Series(z["grp"]).groupby(z["grp"]).groups.values()]
    z["f0"] = np.expm1(z["v_both"])
for k, z in enumerate(Z):
    for W in (0, 2):
        z[f"b{W}"] = np.quantile(np.concatenate([np.log1p(Z[i]["y"]) - np.log1p(np.maximum(Z[i][f"q90_{W}"], 0))
                                                 for i in range(7) if i != k]), 0.9)
        z[f"a{W}"] = -np.quantile(np.concatenate([np.log1p(Z[i]["y"]) - np.log1p(np.maximum(Z[i][f"q10_{W}"], 0))
                                                  for i in range(7) if i != k]), 0.1)
    l50, l90 = np.log1p(np.maximum(z["q50_2"], 0)), np.log1p(np.maximum(z["q90_2"], 0))
    z["nv2"] = np.expm1(l50 + norm.ppf(0.6) * np.maximum((l90 + z["b2"] - l50) / norm.ppf(0.9), 1e-3))
    z["p10c2"] = np.expm1(np.log1p(np.maximum(z["q10_2"], 0)) - z["a2"])
    z["p50_2"] = np.maximum(z["q50_2"], 0)


def split(total, w, cap=None):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    q = total * w / w.sum()
    if cap is None:
        return q
    for _ in range(50):           # water-filling under the cap
        over = q > cap + 1e-9
        if not over.any():
            break
        free = ~over & (q < cap)
        excess = (q[over] - cap).sum()
        q[over] = cap
        if free.sum() == 0 or w[free].sum() == 0:
            break
        q[free] += excess * w[free] / w[free].sum()
    return q


def season(y, I, R, arrive, salv):
    rem, val = I.copy(), np.zeros(len(y))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        s = np.minimum(rem, y / 7)
        val += s; rem -= s
    return (val + salv * rem).sum() - COST * (I.sum() + R.sum())


def dept_buy(z, idx, f, rule, cap=None, gate=None, arrive=1):
    y = z["y"][idx]
    V = y.sum()
    if rule == "naive":
        I = np.full(len(idx), f * V / len(idx))
        R = split((1 - f) * V, z["naive2"][idx])
        return I, R
    I = split(f * V, z["f0"][idx], None if cap is None else cap * V / len(idx))
    tgt = poisson.ppf(0.6, np.maximum(split(V, np.exp(z["p2"][idx])), 1e-6)) if POISSON else z["nv2"][idx]   # E77
    short = np.maximum(tgt - I, 0)
    if gate is None:
        R = split((1 - f) * V, short if short.sum() > 0 else np.exp(z["p2"][idx]))
    else:
        left = np.maximum(I - z["p50_2"][idx] * (arrive - 1) / 7, 0)
        R = short * (z["p10c2"][idx] > left) if gate else short
    return I, R


lines = ["# E52 / E54 / E55 (seed 0, 7 windows; W=0 forecast = merged E49 model)", ""]
# E52
RNG = np.random.default_rng(0)
lines += ["## E52. Mix of drop-ship / consignment departments", "",
          "Drop-ship departments: everything ordered after 2 days, arriving for week 2, unsold units returned at 0.32 "
          "(0.8 of cost). Other departments: 90% pre-buy, 4-week lead time, outlet 0.20.", "",
          "| share of departments on drop-ship terms | naive | model | gain (points) | windows model ahead |",
          "|---|---|---|---|---|"]
for share in (0.0, 0.2, 0.4, 0.6, 1.0):
    res = []
    for z in Z:
        drop = RNG.random(len(z["G"])) < share if 0 < share < 1 else np.full(len(z["G"]), share == 1.0)
        out = {}
        for rule in ("naive", "model"):
            tot = 0.0
            for g_, idx in enumerate(z["G"]):
                if drop[g_]:
                    I, R = dept_buy(z, idx, 0.0, rule)
                    tot += season(z["y"][idx], I, R, 1, 0.32)
                else:
                    I, R = dept_buy(z, idx, 0.9, rule)
                    tot += season(z["y"][idx], I, R, 5, 0.20)
            out[rule] = 100 * tot / ((1 - COST) * z["y"].sum())
        res.append((out["naive"], out["model"]))
    r = np.array(res)
    lines.append(f"| {share:.0%} | {r[:, 0].mean():.1f}% | {r[:, 1].mean():.1f}% | {(r[:, 1] - r[:, 0]).mean():+.1f} | "
                 f"{int((r[:, 1] > r[:, 0]).sum())}/7 |")


def e47(f, L, rule, cap=None, gate=None):
    v = []
    for z in Z:
        tot = 0.0
        for idx in z["G"]:
            I, R = dept_buy(z, idx, f, rule, cap, gate, 1 + L)
            tot += season(z["y"][idx], I, R, 1 + L, 0.20)
        v.append(100 * tot / ((1 - COST) * z["y"].sum()))
    return np.mean(v)


lines += ["", "## E54. Buy-depth cap on the model's pre-buy (x the department's average buy per product)", "",
          "| lead time | pre-buy | naive | model, no cap | cap 2x | cap 1.5x |", "|---|---|---|---|---|---|"]
for L, f in ((2, 0.5), (2, 0.7), (4, 0.9)):
    lines.append(f"| {L} weeks | {f:.0%} | {e47(f, L, 'naive'):.1f}% | {e47(f, L, 'model'):.1f}% | "
                 f"{e47(f, L, 'model', cap=2.0):.1f}% | {e47(f, L, 'model', cap=1.5):.1f}% |")
lines += ["", "## E55. Reorder sized by the model, with and without a confidence gate", "",
          "| lead time | pre-buy | fixed reorder volume (E47) | model-sized, ungated | model-sized, gated by P10 > stock left |",
          "|---|---|---|---|---|"]
for L in (2, 4):
    for f in (0.5, 0.7, 0.9):
        lines.append(f"| {L} weeks | {f:.0%} | {e47(f, L, 'model'):.1f}% | {e47(f, L, 'model', gate=False):.1f}% | "
                     f"{e47(f, L, 'model', gate=True):.1f}% |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
