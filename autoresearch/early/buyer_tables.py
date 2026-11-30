"""E23 lead time + E24 confident-winner flag, from diag_dump.py outputs of the final model (seed 0, 7 windows).

Usage: python buyer_tables.py <dump dir> <out markdown>
E23: units_captured of the naive sort by first-W-day units, W = 1..14 (from the raw transactions), vs the model at
W = 1..3; "days of waiting saved" = (first naive W, linearly interpolated, that matches the model's units captured)
minus the model's W. Naive W <= 7 is clean; W > 7 overlaps the target window (days 7-55) and is marked.
E24: within each department, flag the top 5% / 10% by the W=1 prediction: precision (flagged that are winners),
recall (winners flagged), and the units they hold; calibration by within-department prediction decile.
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

D, OUT = sys.argv[1], sys.argv[2]
WMAX = 14
wins = [dict(np.load(os.path.join(D, f"win{wi}.npz"), allow_pickle=True)) for wi in range(7)]
allids = np.unique(np.concatenate([w["ids"] for w in wins]))

# raw transactions: day index as in early_prepare (days since the first row group's minimum date)
pf = pq.ParquetFile(os.path.expanduser("~/.cache/hm/transactions.parquet"))
t0 = pf.read_row_group(0, columns=["t_dat"])["t_dat"]
start_us = int(pd.Timestamp(pc.min(t0).as_py()).normalize().value // 1000)
parts = []
for i in range(pf.num_row_groups):
    rg = pf.read_row_group(i, columns=["t_dat", "article_id"])
    a = rg["article_id"].to_numpy()
    m = np.isin(a, allids)
    day = pc.divide(pc.subtract(pc.cast(rg["t_dat"], pa.int64()), start_us), 86_400_000_000).to_numpy()
    parts.append(pd.DataFrame({"a": a[m], "day": day[m].astype(np.int32)}))
tx = pd.concat(parts, ignore_index=True)
del parts


def uc_wc(p, y, grp, top=0.10):
    num = den = caught = nwin = 0.0
    for _, idx in pd.Series(y).groupby(grp).groups.items():
        idx = np.asarray(idx)
        k = max(1, int(len(idx) * 0.1))
        kk = max(1, int(len(idx) * top))
        tt = idx[np.argsort(-y[idx], kind="stable")[:k]]
        pt = idx[np.argsort(-p[idx], kind="stable")[:kk]]
        num += y[pt].sum(); den += y[tt].sum(); caught += len(np.intersect1d(tt, pt)); nwin += k
    return num / den, caught / nwin


lines = ["# Buyer tables for the final model (E18a, seed 0, 7 rolling windows)", ""]
rows, flag_rows, cal = [], [], []
for wi, w in enumerate(wins):
    s = w["scored"]
    ids, y, grp, fday = w["ids"][s], w["y"][s], w["grp"][s], w["fday"][s]
    t = tx[np.isin(tx["a"].values, ids)]
    age = t["day"].values - pd.Series(fday, index=ids).reindex(t["a"].values).values
    r = {"window": wi}
    for W in range(1, WMAX + 1):
        nv = pd.Series(t["a"].values[age < W]).value_counts().reindex(ids).fillna(0).values
        r[f"naive{W}"] = uc_wc(nv, y, grp)[0]
    for W in (1, 2, 3):
        r[f"model{W}"] = uc_wc(w[f"p{W}"][s], y, grp)[0]
    nvec = np.array([r[f"naive{W}"] for W in range(1, WMAX + 1)])
    for W in (1, 2, 3):
        tgt = r[f"model{W}"]
        j = np.where(nvec >= tgt)[0]
        if len(j) == 0:
            r[f"saved{W}"] = np.nan
        else:
            j = j[0]
            x = 1.0 if j == 0 else j + (tgt - nvec[j - 1]) / (nvec[j] - nvec[j - 1])   # W index j means W = j + 1
            r[f"saved{W}"] = x - W
    rows.append(r)
    # E24 flags at W=1, model and naive
    nv1 = pd.Series(t["a"].values[age < 1]).value_counts().reindex(ids).fillna(0).values
    for name, p in (("model", w["p1"][s]), ("naive", nv1)):
        for top in (0.05, 0.10):
            flagged = np.zeros(len(ids), bool); winner = np.zeros(len(ids), bool)
            for _, idx in pd.Series(y).groupby(grp).groups.items():
                idx = np.asarray(idx)
                k = max(1, int(len(idx) * 0.1)); kk = max(1, int(len(idx) * top))
                winner[idx[np.argsort(-y[idx], kind="stable")[:k]]] = True
                flagged[idx[np.argsort(-p[idx], kind="stable")[:kk]]] = True
            flag_rows.append({"window": wi, "rule": name, "top": top, "flagged": flagged.sum(),
                              "tp": (flagged & winner).sum(), "winners": winner.sum(),
                              "units_flagged": y[flagged].sum(), "units_all": y.sum()})
    pct = pd.Series(w["p1"][s]).groupby(grp).rank(pct=True, method="first").values
    win = np.zeros(len(ids), bool)
    for _, idx in pd.Series(y).groupby(grp).groups.items():
        idx = np.asarray(idx)
        win[idx[np.argsort(-y[idx], kind="stable")[:max(1, int(len(idx) * 0.1))]]] = True
    rel = y / pd.Series(y).groupby(grp).transform("mean").values
    cal.append(pd.DataFrame({"decile": np.minimum((pct * 10).astype(int), 9), "winner": win, "rel_units": rel,
                             "window": wi}))

R = pd.DataFrame(rows)
lines += ["## E23. Lead time: units captured of the naive sort by days of sales W, vs the model",
          "(naive W > 7 overlaps the target window, days 7-55, so it is optimistic there)", "",
          "| window | " + " | ".join(f"naive W={W}" for W in range(1, WMAX + 1)) + " | model W=1 | W=2 | W=3 |",
          "|" + "---|" * (WMAX + 4)]
for _, r in R.iterrows():
    lines.append(f"| {int(r['window'])} | " + " | ".join(f"{r[f'naive{W}']:.3f}" for W in range(1, WMAX + 1))
                 + f" | {r['model1']:.3f} | {r['model2']:.3f} | {r['model3']:.3f} |")
lines.append("| mean | " + " | ".join(f"{R[f'naive{W}'].mean():.3f}" for W in range(1, WMAX + 1))
             + f" | {R['model1'].mean():.3f} | {R['model2'].mean():.3f} | {R['model3'].mean():.3f} |")
lines += ["", "Days of waiting saved (naive days needed to match the model, minus the model's days):", "",
          "| window | model W=1 | model W=2 | model W=3 |", "|---|---|---|---|"]
for _, r in R.iterrows():
    lines.append(f"| {int(r['window'])} | " + " | ".join(
        (f"{r[f'saved{W}']:.1f}" if np.isfinite(r[f'saved{W}']) else f">{WMAX - W}") for W in (1, 2, 3)) + " |")
lines.append("| median | " + " | ".join(f"{np.nanmedian(R[f'saved{W}']):.1f}" for W in (1, 2, 3)) + " |")

Fr = pd.DataFrame(flag_rows).groupby(["rule", "top"])[["flagged", "tp", "winners", "units_flagged", "units_all"]].sum()
lines += ["", "## E24. Confident-winner flag at W=1 (day 1 of sales), pooled over 7 windows", "",
          "| rule | flag top | flagged | precision (flagged that win) | recall (winners flagged) | share of all future units in flagged |",
          "|---|---|---|---|---|---|"]
for (rule, top), r in Fr.iterrows():
    lines.append(f"| {rule} | {int(top * 100)}% | {int(r['flagged'])} | {r['tp'] / r['flagged']:.3f} | "
                 f"{r['tp'] / r['winners']:.3f} | {r['units_flagged'] / r['units_all']:.3f} |")
C = pd.concat(cal).groupby("decile").agg(n=("winner", "size"), winner_rate=("winner", "mean"),
                                         mean_rel_units=("rel_units", "mean"), median_rel_units=("rel_units", "median"))
lines += ["", "Calibration at W=1: within-department decile of the model's prediction (9 = top 10%), pooled", "",
          "| decile | articles | winner rate | mean units vs dept mean | median units vs dept mean |",
          "|---|---|---|---|---|"]
for d, r in C.sort_index(ascending=False).iterrows():
    lines.append(f"| {d} | {int(r['n'])} | {r['winner_rate']:.3f} | {r['mean_rel_units']:.2f}x | {r['median_rel_units']:.2f}x |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
