"""E120: multi-seed paired comparison of two models on the 7-window score (results_v2_windows.tsv).

Usage: python seed_compare.py <out markdown> <label A> <commit:mode,commit:mode,...> <label B> <commit:mode,...>
Each list gives one (commit, mode) per seed, in seed order (mode full = seed 0, full_s1, full_s2, ...). For every
window and seed: score A - score B. Reported: per-seed 7-window means, the four-seed mean of each model, the mean
paired difference with a 95% t-interval over the 7 windows (each window's difference averaged over seeds; windows
are the independent units), and per-window wins (window mean over seeds higher). Also W=0 units if logged.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

OUT, LA, SA, LB, SB = sys.argv[1:6]
HERE = os.path.dirname(os.path.abspath(__file__))
W = pd.read_csv(os.path.join(HERE, "results_v2_windows.tsv"), sep="\t", dtype={"commit": str})


def rows(spec):
    out = []
    for s, cm in enumerate(spec.split(",")):
        c, m = cm.split(":")
        r = W[(W["commit"] == c) & (W["mode"] == m)].drop_duplicates("window", keep="last").set_index("window")
        if len(r) != 7:
            raise SystemExit(f"{c} {m}: {len(r)} windows")
        out.append(r[["score", "w0_uc"]].assign(seed=s))
    return pd.concat(out).reset_index()


A, B = rows(SA), rows(SB)
M = A.merge(B, on=["window", "seed"], suffixes=("_a", "_b"))
M["d"] = M["score_a"] - M["score_b"]
per_seed = M.groupby("seed")[["score_a", "score_b", "d"]].mean()
per_win = M.groupby("window")[["score_a", "score_b", "d"]].mean()
d = per_win["d"].values
half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
lines = [f"# E120: {LA} vs {LB} over {M['seed'].nunique()} seeds (7 rolling windows, full H&M)", "",
         "| seed | " + LA + " | " + LB + " | difference | windows " + LA + " ahead |", "|---|---|---|---|---|"]
for s, r in per_seed.iterrows():
    wins = int((M[M["seed"] == s]["d"] > 0).sum())
    lines.append(f"| {s} | {r['score_a']:.4f} | {r['score_b']:.4f} | {r['d']:+.4f} | {wins}/7 |")
lines += [f"| **mean** | **{per_seed['score_a'].mean():.4f}** | **{per_seed['score_b'].mean():.4f}** | "
          f"**{per_seed['d'].mean():+.4f}** (95% t-interval over windows {d.mean() - half:+.4f} to {d.mean() + half:+.4f}) | "
          f"{int((per_win['d'] > 0).sum())}/7 windows on the seed mean |", "",
          "| window | " + LA + " (seed mean) | " + LB + " | difference |", "|---|---|---|---|"]
for w, r in per_win.iterrows():
    lines.append(f"| {w} | {r['score_a']:.4f} | {r['score_b']:.4f} | {r['d']:+.4f} |")
w0a = M.groupby("seed")["w0_uc_a"].mean()
w0b = M.groupby("seed")["w0_uc_b"].mean()
lines += ["", f"W=0 units captured, seed means: {LA} {w0a.mean():.4f} ({', '.join(f'{v:.4f}' for v in w0a)}); "
          f"{LB} {w0b.mean():.4f} ({', '.join(f'{v:.4f}' for v in w0b)}). The {LB} rows for seeds 1 and 2 come from "
          "commits whose W=0 model predates E43/E49, so only seeds 0 and 3 compare W=0 like for like."]
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
