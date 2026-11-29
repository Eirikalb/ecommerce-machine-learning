"""E78 (SIMULATION): P&L gain vs the quality of a first-day product-views signal, on the Villoid replica.

Usage: python views_curve.py <out markdown> <label=plan dump dir> ...   (e.g. none=.../plan_villoid r0.3=.../plan_views03)
For each set of dumps: ranking (mean units captured W=1..3, model vs naive) and the E47 season margin (price 1, cost
0.40, outlet 0.20; each department buys exactly its demand; pre-buy f in {50, 70, 90}% split by the W=0 forecast,
the rest reordered after 2 days by a Poisson newsvendor at CR 0.6 around the W=2 forecast, arriving L weeks later;
naive: even pre-buy, reorder by units sold in 2 days), each rule at its best f; plus the share of the oracle gain.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

OUT = sys.argv[1]
COST, SALV = 0.40, 0.20


def load(d):
    Z = []
    for w in range(7):
        z = dict(np.load(os.path.join(d, f"plan{w}.npz"), allow_pickle=True))
        s = z["scored"]
        for k in [k for k in z if isinstance(z[k], np.ndarray) and z[k].shape == s.shape and k != "scored"]:
            z[k] = z[k][s]
        z["G"] = [np.asarray(ix) for ix in pd.Series(z["grp"]).groupby(z["grp"]).groups.values()]
        Z.append(z)
    return Z


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def season(y, I, R, arrive):
    rem, val = I.copy(), np.zeros(len(y))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        s = np.minimum(rem, y / 7); val += s; rem -= s
    return (val + SALV * rem).sum() - COST * (I.sum() + R.sum())


def margin(z, f, L, rule):
    tot = 0.0
    for idx in z["G"]:
        y = z["y"][idx]; V = y.sum()
        if rule == "naive":
            I, R = split(f * V, np.ones(len(idx))), split((1 - f) * V, z["naive2"][idx])
        else:
            I = split(f * V, np.expm1(z["p0"][idx]))
            short = np.maximum(poisson.ppf(0.6, np.maximum(split(V, np.exp(z["p2"][idx])), 1e-6)) - I, 0)
            R = split((1 - f) * V, short if short.sum() > 0 else np.exp(z["p2"][idx]))
        tot += season(y, I, R, 1 + L)
    return 100 * tot / ((1 - COST) * z["y"].sum())


def uc(p, y, G):
    num = den = 0.0
    for idx in G:
        k = max(1, int(len(idx) * 0.1))
        num += y[idx][np.argsort(-p[idx], kind="stable")[:k]].sum(); den += np.sort(y[idx])[::-1][:k].sum()
    return num / den


lines = ["# E78 (SIMULATION): what a first-day views signal of a given quality would be worth (Villoid replica)", "",
         "The 'views' signal is synthetic: log(true weeks 2-8 units + 1) plus noise, correlated r with the truth, "
         "available from day 1. It shows the value of such data; it is not a real feature.", "",
         "| views signal | ranking: model | naive | edge | margin gain, 2-week reorders (best pre-buy) | "
         "4-week reorders | share of the oracle gain (2 weeks) |", "|---|---|---|---|---|---|---|"]
for spec in sys.argv[2:]:
    lab, d = spec.split("=", 1)
    Z = load(d)
    Ws = (1, 2, 3) if "p1" in Z[0] else (2,)   # older dumps hold only the W=2 forecast
    rm = np.mean([np.mean([uc(z[f"p{W}"], z["y"], z["G"]) for W in Ws]) for z in Z])
    rn = np.mean([np.mean([uc(z[f"naive{W}"], z["y"], z["G"]) for W in Ws]) for z in Z])
    cells = []
    for L in (2, 4):
        best_m = max(((f, np.mean([margin(z, f, L, "model") for z in Z])) for f in (0.5, 0.7, 0.9)), key=lambda t: t[1])
        best_n = max(((f, np.mean([margin(z, f, L, "naive") for z in Z])) for f in (0.5, 0.7, 0.9)), key=lambda t: t[1])
        cells.append((best_m, best_n))
    (m2, n2), (m4, n4) = cells
    share = 100 * (m2[1] - n2[1]) / (100 - n2[1])
    lines.append(f"| {lab} | {rm:.3f} | {rn:.3f} | {rm - rn:+.3f} | {m2[1] - n2[1]:+.1f} (model {m2[1]:.1f}% at "
                 f"{m2[0]:.0%} vs {n2[1]:.1f}% at {n2[0]:.0%}) | {m4[1] - n4[1]:+.1f} | {share:.0f}% |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
