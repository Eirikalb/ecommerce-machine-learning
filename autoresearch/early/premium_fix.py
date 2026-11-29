"""E93: the most expensive fifth of a department, where the model trails the naive sort. Diagnosis and gating.

Usage: python premium_fix.py <diag dump dir (win<i>.npz, E18a)> <out markdown>
Price band = quintile of the first-3-day average paid price within department and window (raw log).
Diagnosis by band: winner rate, median weeks 2-8 units, median day 1-3 units, online share of early units.
Gating (offline, on the same predictions): within each department rank products by the model, except the top price
quintile, whose score is replaced by (a) the naive percentile, or (b) the mean of model and naive percentiles;
units captured overall (mean of days 1-3) and in the top quintile.
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

D, OUT = sys.argv[1:3]
PAT = sys.argv[3] if len(sys.argv) > 3 else "win{}.npz"   # E103: e.g. pricew_k0_w{}.npz from batch_dump.py
W = [dict(np.load(os.path.join(D, PAT.format(w)), allow_pickle=True)) for w in range(7)]
allids = np.unique(np.concatenate([w["ids"] for w in W]))
pf = pq.ParquetFile(os.path.expanduser("~/.cache/hm/transactions.parquet"))
st = int(pd.Timestamp(pc.min(pf.read_row_group(0, columns=["t_dat"])["t_dat"]).as_py()).normalize().value // 1000)
parts = []
for i in range(pf.num_row_groups):
    rg = pf.read_row_group(i, columns=["t_dat", "article_id", "price", "sales_channel_id"])
    a = rg["article_id"].to_numpy(); m = np.isin(a, allids)
    d = pc.divide(pc.subtract(pc.cast(rg["t_dat"], pa.int64()), st), 86_400_000_000).to_numpy()
    parts.append(pd.DataFrame({"a": a[m], "day": d[m], "price": rg["price"].to_numpy()[m],
                               "online": rg["sales_channel_id"].to_numpy()[m] == 2}))
tx = pd.concat(parts, ignore_index=True)


def uc(score, y, grp, mask=None):
    num = den = 0.0
    for _, ix in pd.Series(np.arange(len(y))).groupby(grp).groups.items():
        ix = np.asarray(ix)
        k = max(1, int(len(ix) * 0.1))
        win = ix[np.argsort(-y[ix], kind="stable")[:k]]
        top = ix[np.argsort(-score[ix], kind="stable")[:k]]
        if mask is not None:
            win = win[mask[win]]
            top = top[mask[top]]
        num += y[np.intersect1d(win, top)].sum(); den += y[win].sum()
    return num / den if den else np.nan


diag, res = [], []
for wi, w in enumerate(W):
    s = w["scored"]
    df = pd.DataFrame({"a": w["ids"][s], "y": w["y"][s], "grp": w["grp"][s], "fd": w["fday"][s]})
    t = tx[tx["a"].isin(df["a"])].merge(df[["a", "fd"]], on="a")
    e = t[t["day"] < t["fd"] + 3].groupby("a").agg(price=("price", "mean"), online=("online", "mean"))
    df = df.join(e, on="a")
    df["band"] = df.groupby("grp")["price"].transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False))
    y, grp = df["y"].values, df["grp"].values
    win = np.zeros(len(y), bool)
    for _, ix in pd.Series(np.arange(len(y))).groupby(grp).groups.items():
        ix = np.asarray(ix); win[ix[np.argsort(-y[ix], kind="stable")[:max(1, int(len(ix) * 0.1))]]] = True
    df["win"] = win
    df["n3"] = w["naive3"][s]
    diag.append(df)
    prem = df["band"].values == 4
    r = {}
    for W_ in (1, 2, 3):
        pm = pd.Series(w[f"p{W_}"][s]).groupby(grp).rank(pct=True).values
        pn = pd.Series(w[f"naive{W_}"][s] + 1e-6 * w[f"p{W_}"][s]).groupby(grp).rank(pct=True).values
        for name, sc in (("model", pm), ("naive", pn), ("gate_naive", np.where(prem, pn, pm)),
                         ("gate_blend", np.where(prem, 0.5 * (pm + pn), pm))):
            r.setdefault(name, []).append((uc(sc, y, grp), uc(sc, y, grp, prem)))
    res.append({k: (np.mean([x[0] for x in v]), np.mean([x[1] for x in v])) for k, v in r.items()})
A = pd.concat(diag)
lines = ["# E93: the most expensive fifth of a department (E18a dumps, seed 0, 7 windows)", "",
         "## Diagnosis by price band (1 = cheapest fifth of the department)", "",
         "| band | winner rate | median weeks 2-8 units | median day 1-3 units | online share of early units |",
         "|---|---|---|---|---|"]
for b, g in A.groupby("band"):
    lines.append(f"| {int(b) + 1} | {g['win'].mean():.3f} | {g['y'].median():.0f} | {g['n3'].median():.0f} | "
                 f"{g['online'].mean():.2f} |")
lines += ["", "## Gating the top price fifth (units captured, mean of days 1-3)", "",
          "| ranking | overall | top price fifth | windows overall >= model |", "|---|---|---|---|"]
base = np.array([r["model"][0] for r in res])
for name in ("model", "naive", "gate_naive", "gate_blend"):
    o = np.array([r[name][0] for r in res]); p = np.array([r[name][1] for r in res])
    lines.append(f"| {name} | {o.mean():.4f} | {p.mean():.3f} | {int((o >= base - 1e-12).sum())}/7 |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
