"""E44 (sensitivity of the E39 operating P&L) and E45 (supplier lead time), on the E18a dumps + E30 quantile dumps.

Usage: python ops_sens.py <E18a diag dump dir> <quantile dump dir> <out markdown>
Same set-up as ops_sim.py: price 1, cost 0.40; weeks 2-8 demand spread evenly over 7 weeks, not capped by stock.
E44: naive rules (stock split by units sold in 2 days, perfect bottom-20% markdown at week 4) vs model rules
(newsvendor stock at the critical ratio, early markdown of the model's bottom 20%), gap in points of the maximum
gross margin, one assumption varied at a time around the base (CR 0.6, salvage 0.2, depth 33%, elasticity -1.06).
E45: a pre-launch buy (share `init` of the department's volume, split equally), plus a reorder decided after 2 days
that arrives L weeks later (L = 0 means for week 2, as in E39); demand before arrival is served only by the
pre-launch stock. Model reorder = the post-arrival share of max(0, newsvendor quantity - pre-launch stock); naive
reorder = the same total, split by units sold in 2 days. No markdowns in E45.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

DD, DQ, OUT = sys.argv[1:4]
COST = 0.40
RNG = np.random.default_rng(0)
data = []
for wi in range(7):
    z = np.load(os.path.join(DD, f"win{wi}.npz"), allow_pickle=True)
    q = np.load(os.path.join(DQ, f"q{wi}.npz"), allow_pickle=True)
    s = z["scored"]
    data.append(dict(y=z["y"][s], grp=z["grp"][s], naive=z["naive2"][s], p2=z["p2"][s],
                     l50=np.log1p(np.maximum(q["q50_2"][s], 0)), l90=np.log1p(np.maximum(q["q90_2"][s], 0)),
                     yq=q["y"][q["scored"]], l90q=np.log1p(np.maximum(q["q90_2"][q["scored"]], 0))))
for k in range(7):    # leave-one-window-out P90 calibration shift (E30)
    data[k]["b"] = np.quantile(np.concatenate([np.log1p(data[i]["yq"]) - data[i]["l90q"] for i in range(7) if i != k]),
                               0.9)


def groups(grp):
    return [np.asarray(ix) for ix in pd.Series(grp).groupby(grp).groups.values()]


for d in data:
    d["G"] = groups(d["grp"])


def bottom(p, G, share=0.2):
    f = np.zeros(len(p), bool)
    for idx in G:
        kk = max(1, int(len(idx) * share))
        f[idx[np.argsort(p[idx] + 1e-9 * RNG.random(len(idx)), kind="stable")[:kk]]] = True
    return f


def newsvendor(d, cr):
    sig = np.maximum((d["l90"] + d["b"] - d["l50"]) / norm.ppf(0.9), 1e-3)
    return np.expm1(d["l50"] + norm.ppf(cr) * sig)


def season(D, S, md, depth, elast, salv, R=None, arrive=1):
    lift = (1 - depth) ** elast
    rem, val = S.astype(float).copy(), np.zeros(len(D))
    for wk in range(1, 8):
        if R is not None and wk == arrive:
            rem = rem + R
        on = (md > 0) & (wk >= md)
        s = np.minimum(rem, D / 7 * np.where(on, lift, 1.0))
        val += s * np.where(on, 1 - depth, 1.0)
        rem -= s
    return val + salv * rem


def gap(cr=0.6, salv=0.2, depth=0.33, elast=-1.06):
    out = []
    for d in data:
        y = d["y"]
        Sn = np.zeros(len(y))
        for idx in d["G"]:
            Sn[idx] = y[idx].sum() * d["naive"][idx] / d["naive"][idx].sum()
        Sm = newsvendor(d, cr)
        mx = (1 - COST) * y.sum()
        a = season(y, Sn, np.where(bottom(y, d["G"]), 4, 0), depth, elast, salv).sum() - COST * Sn.sum()
        m = season(y, Sm, np.where(bottom(d["p2"], d["G"]), 1, 0), depth, elast, salv).sum() - COST * Sm.sum()
        out.append((100 * a / mx, 100 * m / mx))
    o = np.array(out)
    return o[:, 0].mean(), o[:, 1].mean(), (o[:, 1] > o[:, 0]).sum()


lines = ["# E44 / E45: how robust is the operating P&L gain? (E18a, seed 0, 7 windows)", ""]
na, mo, up = gap()
lines += [f"Base (CR 0.6, salvage 0.20, markdown 33%, elasticity -1.06): naive rules {na:.1f}%, model rules {mo:.1f}% of "
          f"the maximum gross margin, gap {mo - na:+.1f} points ({up}/7 windows).", "",
          "## E44. One assumption at a time (gap = model rules - naive rules, points of max gross margin)", "",
          "| assumption | low value | gap at low | high value | gap at high | swing |", "|---|---|---|---|---|---|"]
tor = []
for name, key, lo, hi in (("critical ratio (model stock)", "cr", 0.5, 0.8), ("outlet salvage", "salv", 0.1, 0.4),
                          ("markdown depth", "depth", 0.20, 0.50), ("elasticity", "elast", -0.6, -1.6)):
    gl = gap(**{key: lo}); gh = gap(**{key: hi})
    tor.append((abs((gh[1] - gh[0]) - (gl[1] - gl[0])), name, lo, gl, hi, gh))
for sw, name, lo, gl, hi, gh in sorted(tor, reverse=True):
    lines.append(f"| {name} | {lo} | {gl[1] - gl[0]:+.1f} ({gl[2]}/7) | {hi} | {gh[1] - gh[0]:+.1f} ({gh[2]}/7) | {sw:.1f} |")
worst = gap(cr=0.8, salv=0.4, depth=0.5, elast=-0.6)
best_naive = min(((gap(cr=c, salv=s_, depth=dp, elast=e), (c, s_, dp, e)) for c in (0.5, 0.8) for s_ in (0.1, 0.4)
                  for dp in (0.2, 0.5) for e in (-0.6, -1.6)), key=lambda t: t[0][1] - t[0][0])
lines += ["", f"All 16 corner combinations: smallest gap {best_naive[0][1] - best_naive[0][0]:+.1f} points at CR, salvage, "
          f"depth, elasticity = {best_naive[1]} ({best_naive[0][2]}/7 windows).", ""]

lines += ["## E45. Supplier lead time: reorder decided after 2 days, arriving L weeks later", "",
          "| pre-launch buy | lead time L (weeks after the decision) | no reorder | naive reorder | model reorder | "
          "model - naive (points) | windows model ahead |", "|---|---|---|---|---|---|---|"]
for init in (0.7, 0.0):
    for L in (0, 2, 4, 6):
        arrive = 1 + L
        res = []
        for d in data:
            y = d["y"]
            I = np.zeros(len(y))
            for idx in d["G"]:
                I[idx] = init * y[idx].sum() / len(idx)
            frac = max(0, 8 - arrive) / 7
            Rm = np.maximum(newsvendor(d, 0.6) - I, 0) * frac
            Rn = np.zeros(len(y))
            for idx in d["G"]:
                w = d["naive"][idx]
                Rn[idx] = Rm[idx].sum() * w / w.sum()
            mx = (1 - COST) * y.sum()
            zero = np.zeros(len(y), int)
            v0 = season(y, I, zero, 0.33, -1.06, 0.2).sum() - COST * I.sum()
            vn = season(y, I, zero, 0.33, -1.06, 0.2, Rn, arrive).sum() - COST * (I.sum() + Rn.sum())
            vm = season(y, I, zero, 0.33, -1.06, 0.2, Rm, arrive).sum() - COST * (I.sum() + Rm.sum())
            res.append((100 * v0 / mx, 100 * vn / mx, 100 * vm / mx))
        r = np.array(res)
        lines.append(f"| {init:.0%} | {L} | {r[:, 0].mean():.1f}% | {r[:, 1].mean():.1f}% | {r[:, 2].mean():.1f}% | "
                     f"{(r[:, 2] - r[:, 1]).mean():+.1f} | {(r[:, 2] > r[:, 1]).sum()}/7 |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
