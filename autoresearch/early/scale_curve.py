"""E28: how much of the model's edge over the naive sort survives at a small retailer's volume.

Usage: python scale_curve.py <dump dir with s02_w*.npz, s05_w*.npz, s20_w*.npz> <full-data dump dir (win*.npz)>
       <out markdown> <out svg>
Each dump is E18a trained and scored on a customer subsample (make_subsample.py; the harness's own rule: departments
with >= 30 test launches). Score = mean units captured W=1..3; mean over the 7 windows.
"""
import os
import sys

import numpy as np
import pandas as pd

DS, DF, OUT, SVG = sys.argv[1:5]


def per_win(z):
    s = z["scored"]
    y, grp = z["y"][s], z["grp"][s]
    res = {}
    for name, key in (("model", "p"), ("naive", "naive")):
        for W in (1, 2, 3):
            num = den = c = nw = 0.0
            p = z[f"{key}{W}"][s]
            for _, idx in pd.Series(y).groupby(grp).groups.items():
                idx = np.asarray(idx)
                k = max(1, int(len(idx) * 0.1))
                tt = idx[np.argsort(-y[idx], kind="stable")[:k]]
                pt = idx[np.argsort(-p[idx], kind="stable")[:k]]
                num += y[pt].sum(); den += y[tt].sum(); c += len(np.intersect1d(tt, pt)); nw += k
            res[f"{name}_uc{W}"], res[f"{name}_wc{W}"] = num / den, c / nw
    num = den = 0.0
    for _, idx in pd.Series(y).groupby(grp).groups.items():   # W=0 (attributes only)
        idx = np.asarray(idx)
        k = max(1, int(len(idx) * 0.1))
        num += y[idx][np.argsort(-z["p0"][s][idx], kind="stable")[:k]].sum(); den += np.sort(y[idx])[::-1][:k].sum()
    res["w0_uc"] = num / den
    res["model"] = np.mean([res[f"model_uc{W}"] for W in (1, 2, 3)])
    res["naive"] = np.mean([res[f"naive_uc{W}"] for W in (1, 2, 3)])
    res["med_units3"] = float(np.median(z["naive3"][s]))
    res["zero_day1"] = float((z["naive1"][s] == 0).mean())
    res["med_target"] = float(np.median(y))
    res["n_scored"] = int(s.sum())
    res["n_depts"] = len(np.unique(grp))
    return res


rows = []
for pct, pat in ((2, "s02_w{}.npz"), (5, "s05_w{}.npz"), (20, "s20_w{}.npz"), (100, None)):
    for wi in range(7):
        path = os.path.join(DS, pat.format(wi)) if pat else os.path.join(DF, f"win{wi}.npz")
        r = per_win(np.load(path, allow_pickle=True))
        r.update(pct=pct, window=wi)
        rows.append(r)
R = pd.DataFrame(rows)
M = R.groupby("pct").mean(numeric_only=True)
up = R.assign(d=R["model"] - R["naive"]).groupby("pct")["d"].apply(lambda v: int((v > 0).sum()))
lines = ["# E28: the model's edge at a smaller retailer's volume (E18a, seed 0, 7 windows)", "",
         "Customers kept at random (all their purchases); model retrained and scored on each sample with the harness "
         "rule (departments with >= 30 test launches).", "",
         "| customers kept | transactions | scored launches / window | departments | median day 1-3 units | "
         "no sale on day 1 | median weeks 2-8 units | naive score | model score | edge | windows up | "
         "W=0 units | model W1 winners caught | naive W1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
tx = {2: "0.64M", 5: "1.6M", 20: "6.4M", 100: "31.8M"}
for pct, r in M.iterrows():
    lines.append(f"| {pct}% | {tx[pct]} | {r['n_scored']:.0f} | {r['n_depts']:.0f} | {r['med_units3']:.0f} | "
                 f"{r['zero_day1']:.0%} | {r['med_target']:.0f} | {r['naive']:.3f} | {r['model']:.3f} | "
                 f"{r['model'] - r['naive']:+.3f} | {up[pct]}/7 | {r['w0_uc']:.3f} | {r['model_wc1']:.3f} | "
                 f"{r['naive_wc1']:.3f} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# SVG: score vs share of customers (log x), model, naive and the W=0 (no sales) model
W_, H_, L, B, T, Rm = 640, 360, 70, 50, 30, 150
xs = {2: 0, 5: 1, 20: 2, 100: 3}
lo, hi = 0.35, 0.70
px = lambda p: L + xs[p] * (W_ - L - Rm) / 3  # noqa: E731
py = lambda v: T + (hi - v) / (hi - lo) * (H_ - T - B)  # noqa: E731
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W_} {H_}" font-family="Helvetica, Arial, sans-serif" '
       f'font-size="12">', f'<rect width="{W_}" height="{H_}" fill="white"/>']
for v in np.arange(0.40, 0.71, 0.05):
    svg.append(f'<line x1="{L}" x2="{W_ - Rm}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e5e5e5"/>')
    svg.append(f'<text x="{L - 8}" y="{py(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.2f}</text>')
for p in xs:
    svg.append(f'<text x="{px(p):.1f}" y="{H_ - B + 20}" text-anchor="middle" fill="#555">{p}%</text>')
svg.append(f'<text x="{(L + W_ - Rm) / 2}" y="{H_ - 10}" text-anchor="middle" fill="#333">share of H&amp;M customers '
           f'kept (log scale)</text>')
svg.append(f'<text x="16" y="{(T + H_ - B) / 2}" transform="rotate(-90 16 {(T + H_ - B) / 2})" text-anchor="middle" '
           f'fill="#333">units captured, mean of days 1-3</text>')
for col, name, color in (("model", "model (E18a)", "#1f6feb"), ("naive", "naive sort by early units", "#d1242f"),
                         ("w0_uc", "before launch (W=0)", "#8c959f")):
    pts = " ".join(f"{px(p):.1f},{py(M.loc[p, col]):.1f}" for p in xs)
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    for p in xs:
        svg.append(f'<circle cx="{px(p):.1f}" cy="{py(M.loc[p, col]):.1f}" r="4" fill="{color}"/>')
    svg.append(f'<text x="{W_ - Rm + 10}" y="{py(M.loc[100, col]) + 4:.1f}" fill="{color}">{name}</text>')
svg.append(f'<text x="{L}" y="18" fill="#111" font-size="14">Edge over the naive sort at smaller volumes '
           f'(7 rolling windows)</text>')
svg.append("</svg>")
open(SVG, "w").write("\n".join(svg))
print("svg ->", SVG)
