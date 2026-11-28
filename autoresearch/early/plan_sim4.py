"""E73: why the P&L gain shrinks at small scale. E47 set-up (90% pre-buy, reorder after 2 days arriving L weeks
later; price 1, cost 0.40, outlet 0.20; each department buys exactly its weeks 2-8 demand) with variants:
  base       as plan_sim.py (pre-buy by the W=0 forecast, reorder by the log-normal newsvendor shortfall)
  poisson    reorder target = Poisson quantile at CR 0.6 around the W=2 point forecast (scaled so the department's
             forecasts sum to its volume), instead of the log-normal range
  integer    stock rounded to whole units with at least 1 pre-bought per product (both rules)
  oracle     pre-buy and reorder split by the true weeks 2-8 demand (the ceiling for allocation at this scale)
Usage: python plan_sim4.py <plan dump dir> <out markdown> [label]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

D, OUT = sys.argv[1:3]
LAB = sys.argv[3] if len(sys.argv) > 3 else D
COST, SALV, F = 0.40, 0.20, 0.9
Z = [dict(np.load(os.path.join(D, f"plan{w}.npz"), allow_pickle=True)) for w in range(7)]
for z in Z:
    s = z["scored"]
    for k in [k for k in z if isinstance(z[k], np.ndarray) and z[k].shape == s.shape and k != "scored"]:
        z[k] = z[k][s]
    z["G"] = [np.asarray(ix) for ix in pd.Series(z["grp"]).groupby(z["grp"]).groups.values()]
for k, z in enumerate(Z):
    b = np.quantile(np.concatenate([np.log1p(Z[i]["y"]) - np.log1p(np.maximum(Z[i]["q90_2"], 0)) for i in range(7) if i != k]), 0.9)
    l50, l90 = np.log1p(np.maximum(z["q50_2"], 0)), np.log1p(np.maximum(z["q90_2"], 0))
    z["nv2"] = np.expm1(l50 + norm.ppf(0.6) * np.maximum((l90 + b - l50) / norm.ppf(0.9), 1e-3))


def split(total, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return total * w / w.sum()


def round_keep(q, total, minimum=0):
    """whole units summing to round(total), at least `minimum` each where possible (largest remainders)."""
    T = int(round(total))
    base = np.maximum(np.floor(q).astype(int), minimum)
    rem = T - base.sum()
    if rem > 0:
        base[np.argsort(-(q - np.floor(q)))[:rem]] += 1
    elif rem < 0:
        order = np.argsort(q - np.floor(q))
        for i in order:
            if rem == 0:
                break
            if base[i] > minimum:
                base[i] -= 1; rem += 1
    return base.astype(float)


def season(y, I, R, arrive):
    rem, val = I.copy(), np.zeros(len(y))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        s = np.minimum(rem, y / 7)
        val += s; rem -= s
    return (val + SALV * rem).sum() - COST * (I.sum() + R.sum())


def run(z, L, rule, variant):
    tot = 0.0
    for idx in z["G"]:
        y = z["y"][idx]
        V = y.sum()
        if variant == "oracle":
            I, R = split(F * V, y), split((1 - F) * V, y)
        elif rule == "naive":
            I, R = split(F * V, np.ones(len(idx))), split((1 - F) * V, z["naive2"][idx])
        else:
            I = split(F * V, np.expm1(z["p0"][idx]))
            if variant == "poisson":
                mu = split(V, np.exp(z["p2"][idx]))
                tgt = poisson.ppf(0.6, np.maximum(mu, 1e-6))
            else:
                tgt = z["nv2"][idx]
            short = np.maximum(tgt - I, 0)
            R = split((1 - F) * V, short if short.sum() > 0 else np.exp(z["p2"][idx]))
        if variant == "integer":
            I = round_keep(I, F * V, minimum=1)
            R = round_keep(R, (1 - F) * V)
        tot += season(y, I, R, 1 + L)
    return 100 * tot / ((1 - COST) * z["y"].sum())


lines = [f"# E73: decomposing the P&L gain ({LAB}; 90% pre-buy; % of max gross margin, mean of 7 windows)", "",
         "| lead time | variant | naive | model | gain (points) |", "|---|---|---|---|---|"]
for L in (2, 4):
    for v in ("base", "poisson", "integer"):
        n = np.mean([run(z, L, "naive", v) for z in Z]); m = np.mean([run(z, L, "model", v) for z in Z])
        lines.append(f"| {L} weeks | {v} | {n:.1f}% | {m:.1f}% | {m - n:+.1f} |")
    pb = np.array([run(z, L, "model", "poisson") - run(z, L, "model", "base") for z in Z])
    lines.append(f"| {L} weeks | Poisson vs log-normal, model | | | {pb.mean():+.2f} (better in {(pb > 0).sum()}/7 windows) |")
    o = np.mean([run(z, L, "model", "oracle") for z in Z])
    n = np.mean([run(z, L, "naive", "base") for z in Z])
    m = np.mean([run(z, L, "model", "base") for z in Z])
    lines.append(f"| {L} weeks | oracle allocation (ceiling) | – | {o:.1f}% | {o - n:+.1f} vs naive; model reaches "
                 f"{100 * (m - n) / (o - n):.0f}% of the possible gain |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
