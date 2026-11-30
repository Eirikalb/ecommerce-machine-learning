"""E32: new-brand onboarding curve. Score the held-out group's departments when the model has seen the brand's last
k weeks of launches and sales (k = 0: never sold, E29 dumps; "seen" = full history, the normal E18a dumps).

Usage: python onboard_eval.py <onboard dir> <E29 brand dir> <E18a dump dir> <out md> <out svg> [--windows 1 3 5 6]
"""
import os
import sys

import numpy as np
import pandas as pd

DO, DB, DS, OUT, SVG = sys.argv[1:6]
WINS = [int(x) for x in sys.argv[sys.argv.index("--windows") + 1:]] if "--windows" in sys.argv else [1, 3, 5, 6]
GROUPS, KS = ["Ladieswear", "Divided", "Menswear"], [0, 4, 12, 26]


def uc(y, grp, p):
    num = den = 0.0
    for _, idx in pd.Series(y).groupby(grp).groups.items():
        idx = np.asarray(idx)
        k = max(1, int(len(idx) * 0.1))
        num += y[idx][np.argsort(-p[idx], kind="stable")[:k]].sum(); den += np.sort(y[idx])[::-1][:k].sum()
    return num / den


res = {}
for G in GROUPS:
    for w in WINS:
        base = np.load(os.path.join(DB, f"{G.lower()}_w{w}.npz"), allow_pickle=True)
        m = base["scored"] & (base["index_group_name"] == G)
        y, grp = base["y"][m], base["grp"][m]
        sc = lambda z: np.mean([uc(y, grp, z[f"p{W}"][m]) for W in (1, 2, 3)])  # noqa: E731
        res[(G, "naive", w)] = np.mean([uc(y, grp, base[f"naive{W}"][m]) for W in (1, 2, 3)])
        res[(G, 0, w)] = sc(base)
        for k in KS[1:]:
            res[(G, k, w)] = sc(np.load(os.path.join(DO, f"{G.lower()}_k{k}_w{w}.npz"), allow_pickle=True))
        res[(G, "seen", w)] = sc(np.load(os.path.join(DS, f"win{w}.npz"), allow_pickle=True))
cols = ["naive"] + KS + ["seen"]
M = {G: {c: np.mean([res[(G, c, w)] for w in WINS]) for c in cols} for G in GROUPS}
lines = [f"# E32: new-brand onboarding (E18a recipe, seed 0, windows {WINS})", "",
         "Score on the brand's departments (mean units captured, days 1-3) when the model has seen the brand's last "
         "k weeks of launches and sales. The outcome is weeks 2-8, so a brand's launches only become labelled "
         "training examples after 8 weeks: k = 4 adds sales history only; k = 12 and 26 add about 4 and 18 weeks "
         "of labelled launches.", "",
         "| brand (index group) | naive | k = 0 (never sold) | 4 weeks | 12 weeks | 26 weeks | full history | "
         "share of the seen-vs-unseen gap closed at 26 weeks |", "|---|---|---|---|---|---|---|---|"]
for G in GROUPS:
    r = M[G]
    gap = r["seen"] - r[0]
    lines.append(f"| {G} | {r['naive']:.3f} | {r[0]:.3f} | {r[4]:.3f} | {r[12]:.3f} | {r[26]:.3f} | {r['seen']:.3f} | "
                 f"{(r[26] - r[0]) / gap:.0%} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

W_, H_, L, B, T, Rm = 680, 380, 70, 55, 40, 130
xs = {0: 0, 4: 1, 12: 2, 26: 3, "seen": 4}
lo, hi = 0.45, 0.70
px = lambda c: L + xs[c] * (W_ - L - Rm) / 4  # noqa: E731
py = lambda v: T + (hi - v) / (hi - lo) * (H_ - T - B)  # noqa: E731
colors = {"Ladieswear": "#1f6feb", "Divided": "#bf8700", "Menswear": "#8250df"}
s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W_} {H_}" font-family="Helvetica, Arial, sans-serif" '
     f'font-size="12">', f'<rect width="{W_}" height="{H_}" fill="white"/>',
     f'<text x="{L}" y="22" font-size="14" fill="#111">How fast a new brand catches up (solid: model; dashed: naive sort)</text>']
for v in np.arange(0.45, 0.71, 0.05):
    s.append(f'<line x1="{L}" x2="{W_ - Rm}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e5e5e5"/>')
    s.append(f'<text x="{L - 8}" y="{py(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.2f}</text>')
for c, lab in ((0, "never sold"), (4, "4 weeks"), (12, "12 weeks"), (26, "26 weeks"), ("seen", "full history")):
    s.append(f'<text x="{px(c):.1f}" y="{H_ - B + 20}" text-anchor="middle" fill="#555">{lab}</text>')
s.append(f'<text x="{(L + W_ - Rm) / 2}" y="{H_ - 12}" text-anchor="middle" fill="#333">brand history the model has '
         f'seen</text>')
for G in GROUPS:
    pts = " ".join(f"{px(c):.1f},{py(M[G][c]):.1f}" for c in xs)
    s.append(f'<polyline points="{pts}" fill="none" stroke="{colors[G]}" stroke-width="2.5"/>')
    for c in xs:
        s.append(f'<circle cx="{px(c):.1f}" cy="{py(M[G][c]):.1f}" r="3.5" fill="{colors[G]}"/>')
    s.append(f'<line x1="{px(0)}" x2="{px("seen")}" y1="{py(M[G]["naive"]):.1f}" y2="{py(M[G]["naive"]):.1f}" '
             f'stroke="{colors[G]}" stroke-dasharray="5,4" stroke-width="1.5"/>')
    s.append(f'<text x="{W_ - Rm + 10}" y="{py(M[G]["seen"]) + 4:.1f}" fill="{colors[G]}">{G}</text>')
s.append("</svg>")
open(SVG, "w").write("\n".join(s))
