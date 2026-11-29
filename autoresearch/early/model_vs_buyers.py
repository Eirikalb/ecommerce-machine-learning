"""E96: does the model's day-2 call beat H&M's own rollout call? (full H&M, E90 product-and-customer model)

Usage: python model_vs_buyers.py <dump dir> <pattern e.g. nohm_k0_w{}.npz> <out markdown>
Human call ('rolled out') = online-only in days 1-3 and a first store sale in days 7-20, so it uses up to 20 days of
information, against the model's 2. Best sellers = department top 10% by weeks 2-8 units.
(a) all scored launches: rollout set vs the model's top 15% within department at day 2.
(b) like for like: launches online-only in days 1-3; per department the model flags as many as were rolled out.
Outcomes: all-channel weeks 2-8 units (flatters the rollout, which itself creates store sales) and online units only.
"""
import os
import sys

import numpy as np
import pandas as pd

D, PAT, OUT = sys.argv[1:4]


def best(y, grp, mask):
    w = np.zeros(len(y), bool)
    for _, ix in pd.Series(np.where(mask)[0]).groupby(grp[mask]).groups.items():
        ix = np.asarray(pd.Series(np.where(mask)[0]).loc[ix])
        w[ix[np.argsort(-y[ix], kind="stable")[:max(1, int(len(ix) * 0.1))]]] = True
    return w


def stats(flag, win, y):
    return {"n": flag.sum(), "prec": (flag & win).sum() / max(flag.sum(), 1), "rec": (flag & win).sum() / win.sum(),
            "units": y[flag & win].sum() / y[win].sum()}


acc = {}
for w in range(7):
    z = dict(np.load(os.path.join(D, PAT.format(w)), allow_pickle=True))
    s, grp = z["scored"], z["grp"]
    online_early = z["store_early"] == 0
    roll = s & online_early & (z["y_store_7_20"] > 0)
    for yname, y in (("all channels", z["y"]), ("online units only", z["y_online"])):
        # (a) all scored launches
        win = best(y, grp, s)
        mtop = np.zeros(len(y), bool)
        for _, ix in pd.Series(np.where(s)[0]).groupby(grp[s]).groups.items():
            ix = np.asarray(pd.Series(np.where(s)[0]).loc[ix])
            mtop[ix[np.argsort(-z["p2"][ix], kind="stable")[:max(1, int(round(len(ix) * 0.15)))]]] = True
        for name, fl in (("H&M rollout", roll), ("model day-2 top 15%", mtop), ("both", roll & mtop),
                         ("rollout OR model", roll | mtop)):
            acc.setdefault(("a", yname, name), []).append(stats(fl, win, y))
        acc.setdefault(("a", yname, "overlap"), []).append({"v": (roll & mtop).sum() / max(roll.sum(), 1)})
        # (b) like for like within online-only launches, matched counts per department
        m = s & online_early
        win_b = best(y, grp, m)
        mtop_b = np.zeros(len(y), bool)
        for _, ix in pd.Series(np.where(m)[0]).groupby(grp[m]).groups.items():
            ix = np.asarray(pd.Series(np.where(m)[0]).loc[ix])
            k = int(roll[ix].sum())
            if k:
                mtop_b[ix[np.argsort(-z["p2"][ix], kind="stable")[:k]]] = True
        for name, fl in (("H&M rollout", roll & m), ("model day-2, same count", mtop_b)):
            acc.setdefault(("b", yname, name), []).append(stats(fl, win_b, y))
        acc.setdefault(("b", yname, "overlap"), []).append({"v": (roll & mtop_b).sum() / max(roll.sum(), 1)})
lines = ["# E96: the model's day-2 call vs H&M's rollout call (E90 product-and-customer model, full H&M, 7 windows)", "",
         "The rollout call uses up to 20 days of sales; the model uses 2. Means over 7 windows.", "",
         "| comparison | outcome | flag | flagged / window | precision (best sellers) | recall | winner units captured |",
         "|---|---|---|---|---|---|---|"]
for (part, yname, name), v in acc.items():
    if name == "overlap":
        continue
    M = pd.DataFrame(v).mean()
    lab = "(a) all launches" if part == "a" else "(b) online-only launches, matched"
    lines.append(f"| {lab} | {yname} | {name} | {M['n']:.0f} | {M['prec']:.3f} | {M['rec']:.3f} | {M['units']:.3f} |")
lines += [""] + [f"- Overlap {('(a)' if p == 'a' else '(b)')} {yn}: {np.mean([x['v'] for x in v]):.0%} of rolled-out "
                 f"launches are also in the model's flag." for (p, yn, nm), v in acc.items() if nm == "overlap"]
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
