"""E131: re-score kept changes under candidate keep rules that do not touch the August 2020 holdout.

Usage: python guard_check.py <out markdown> <spec> [<spec> ...]
spec = NAME=KIND=METRIC=new_commit:mode+new_commit:mode...=old_commit:mode+old_commit:mode...
  KIND   add (a new feature or model part) or simp (a simplification: kept if not worse)
  METRIC score (mean units captured W=1..3) or w0_uc (pre-launch, W=0)
  one commit:mode per seed, in seed order (mode full = seed 0, full_s1 = seed 1, ...), new and old paired by seed.
  A pair can also come from another results_v2_windows.tsv: commit:mode@/abs/path/results_v2_windows.tsv
  or be an absolute folder of window_dump.py outputs w0..w6.npz made with the holdout's design (--horizon 35,
  departments with 10+ launches), scored like h35_windows.py (E131b).
Per window: new - old, averaged over the seeds used. Rules (an add must pass; a simp must not lose more than 0.002):
  BAR   the current rule: seed-mean gain >= +0.004 and no more than 2 of 7 windows down (all seeds given).
  LATE  gain on the mean of the last two windows (Apr-May and Jun-Jul 2020), on the first 2 seeds.
  WIN5  at least 5 of 7 windows up on the mean of the first 2 seeds.
  SEEDS each of the first 2 seeds clears BAR on its own.
"""
import os
import sys

import numpy as np
import pandas as pd

OUT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
_W = {}


def table(path):
    if path not in _W:
        _W[path] = pd.read_csv(path, sep="\t", dtype={"commit": str})
    return _W[path]


def h35(d, metric):
    """per-window score of window_dump.py outputs <d>/w0..w6.npz (holdout design: weeks 2-5, departments 10+)"""
    out = []
    for w in range(7):
        z = np.load(os.path.join(d, f"w{w}.npz"), allow_pickle=True)
        grp = z["grp"]
        keep = pd.Series(grp).map(pd.Series(grp).value_counts()).values >= 10
        y, g = z["y"][keep].astype(float), grp[keep]
        G = [np.asarray(ix) for ix in pd.Series(np.arange(len(y))).groupby(g).groups.values()]
        s = []
        for W in ((0,) if metric == "w0_uc" else (1, 2, 3)):
            p = z[f"p{W}"][keep]
            cap = sum(y[i[np.argsort(-p[i], kind="stable")[:max(1, int(len(i) * 0.1))]]].sum() for i in G)
            best = sum(y[i[np.argsort(-y[i], kind="stable")[:max(1, int(len(i) * 0.1))]]].sum() for i in G)
            s.append(cap / best)
        out.append(np.mean(s))
    return np.array(out)


def win(cm, metric):
    if cm.startswith("/"):                       # a folder of holdout-design dumps
        return h35(cm, metric)
    path = os.path.join(HERE, "results_v2_windows.tsv")
    if "@" in cm:
        cm, path = cm.split("@")
    c, m = cm.split(":")
    W = table(path)
    r = W[(W["commit"] == c) & (W["mode"] == m)].drop_duplicates("window", keep="last").sort_values("window")
    if len(r) != 7:
        raise SystemExit(f"{c} {m}: {len(r)} windows in {path}")
    return r[metric].values.astype(float)


def bar(d, tol_gain, simp):
    if simp:
        return d.mean() >= -0.002
    return d.mean() >= tol_gain and (d < 0).sum() <= 2


rows = []
for spec in sys.argv[2:]:
    name, kind, metric, new, old = spec.split("=")
    N, O = new.split("+"), old.split("+")
    if len(N) != len(O):
        raise SystemExit(f"{name}: {len(N)} new vs {len(O)} old seeds")
    D = np.array([win(n, metric) - win(o, metric) for n, o in zip(N, O)])     # seeds x windows
    simp = kind == "simp"
    d_all, d2 = D.mean(0), D[:2].mean(0)
    late = d2[5:].mean()
    r = {"change": name, "kind": kind, "metric": metric, "seeds": len(N), "mean": d_all.mean(),
         "per_seed": " / ".join(f"{x:+.4f}" for x in D.mean(1)), "falls": int((d_all < 0).sum()),
         "up2": int((d2 > 0).sum()), "late": late, "early": d2[:5].mean(),
         "BAR": bar(d_all, 0.004, simp),
         "LATE": (late >= -0.002) if simp else (late > 0),
         "WIN5": ((d2 > 0).sum() >= 5) if not simp else ((d2 < 0).sum() <= 2 or d2.mean() >= 0),
         "SEEDS": all(bar(D[s], 0.004, simp) for s in range(min(2, len(N)))) if len(N) >= 2 else None,
         "windows": " ".join(f"{x:+.3f}" for x in d_all)}
    rows.append(r)
T = pd.DataFrame(rows)


def yn(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else ("pass" if v else "**reject**")


lines = ["# E131: kept changes under candidate keep rules (no use of the Aug 2020 holdout)", "",
         "Gain = new minus old, per window, averaged over the seeds. BAR = the current rule (seed-mean gain >= +0.004, "
         "no more than 2 of 7 windows down). LATE = gain on the mean of the last two windows (Apr-Jul 2020), first 2 "
         "seeds. WIN5 = at least 5 of 7 windows up, first 2 seeds. SEEDS = each of the first 2 seeds clears BAR alone. "
         "Simplifications (simp) pass a rule if they lose no more than 0.002 (WIN5: no more than 2 windows down, or "
         "a mean gain >= 0).", "",
         "| change | kind | metric | seeds | gain (per seed) | windows down | windows up (2 seeds) | first 5 windows | "
         "last 2 windows | BAR | LATE | WIN5 | SEEDS |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in T.iterrows():
    lines.append(f"| {r['change']} | {r['kind']} | {r['metric']} | {r['seeds']} | {r['mean']:+.4f} ({r['per_seed']}) | "
                 f"{r['falls']}/7 | {r['up2']}/7 | {r['early']:+.4f} | {r['late']:+.4f} | {yn(r['BAR'])} | "
                 f"{yn(r['LATE'])} | {yn(r['WIN5'])} | {yn(r['SEEDS'])} |")
lines += ["", "Per-window gains (seed mean, windows Jun-Jul 2019 ... Jun-Jul 2020):", "",
          "| change | gains |", "|---|---|"]
lines += [f"| {r['change']} | {r['windows']} |" for _, r in T.iterrows()]
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
