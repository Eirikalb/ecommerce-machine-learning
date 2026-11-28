"""E85: where the model fails, by price band and launch size (for MODEL_CARD.md), on diag_dump outputs.

Usage: python fail_slices.py <diag dump dir (win<i>.npz)> <out markdown>
Price band = quintile of the launch's average paid price in its first 3 days, within its department and window
(from the raw log). Launch size = colours of the same style launched within 7 days (the wave). Score per slice =
units captured at W=1 and W=3 within department (each department ranked as a whole; units counted for the slice's
winners), model vs naive.
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

D, OUT = sys.argv[1:3]
W = [dict(np.load(os.path.join(D, f"win{w}.npz"), allow_pickle=True)) for w in range(7)]
allids = np.unique(np.concatenate([w["ids"] for w in W]))
pf = pq.ParquetFile(os.path.expanduser("~/.cache/hm/transactions.parquet"))
st = int(pd.Timestamp(pc.min(pf.read_row_group(0, columns=["t_dat"])["t_dat"]).as_py()).normalize().value // 1000)
parts = []
for i in range(pf.num_row_groups):
    rg = pf.read_row_group(i, columns=["t_dat", "article_id", "price"])
    a = rg["article_id"].to_numpy(); m = np.isin(a, allids)
    d = pc.divide(pc.subtract(pc.cast(rg["t_dat"], pa.int64()), st), 86_400_000_000).to_numpy()
    parts.append(pd.DataFrame({"a": a[m], "day": d[m], "price": rg["price"].to_numpy()[m]}))
tx = pd.concat(parts, ignore_index=True)
pcode = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"), columns=["article_id", "product_code"]) \
    .set_index("article_id")["product_code"]
rows = []
for wi, w in enumerate(W):
    s = w["scored"]
    df = pd.DataFrame({"a": w["ids"][s], "y": w["y"][s], "grp": w["grp"][s], "fd": w["fday"][s],
                       "p1": w["p1"][s], "p3": w["p3"][s], "n1": w["naive1"][s], "n3": w["naive3"][s]})
    t = tx[tx["a"].isin(df["a"])].merge(df[["a", "fd"]], on="a")
    df["price3"] = df["a"].map(t[t["day"] < t["fd"] + 3].groupby("a")["price"].mean())
    df["band"] = df.groupby("grp")["price3"].transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False))
    df["pc"] = pcode.reindex(df["a"]).values
    df = df.sort_values(["pc", "fd"])
    wave, k, prev, start = [], -1, None, 0
    for p_, f_ in zip(df["pc"].values, df["fd"].values):
        if p_ != prev or f_ > start + 7:
            k += 1; prev = p_; start = f_
        wave.append(k)
    df["wave"] = wave
    df["wave_n"] = df.groupby("wave")["a"].transform("size")
    df["size"] = pd.cut(df["wave_n"], [0, 1, 3, 100], labels=["single colour", "2-3 colours", "4+ colours"])
    for col in ("p1", "p3", "n1", "n3"):
        df["top_" + col] = False
        for _, ix in df.groupby("grp").groups.items():
            ix = df.loc[ix].sort_values(col, ascending=False, kind="stable").index[:max(1, int(len(ix) * 0.1))]
            df.loc[ix, "top_" + col] = True
    df["win"] = False
    for _, ix in df.groupby("grp").groups.items():
        df.loc[df.loc[ix].sort_values("y", ascending=False, kind="stable").index[:max(1, int(len(ix) * 0.1))], "win"] = True
    df["window"] = wi
    rows.append(df)
A = pd.concat(rows)
lines = ["# E85: failure slices (E18a dumps, seed 0, 7 windows): share of winners' units captured", "",
         "| slice | value | launches | winners | model W=1 | naive W=1 | model W=3 | naive W=3 |", "|---|---|---|---|---|---|---|---|"]
for name, col in (("price band (1 = cheapest fifth of the department)", "band"), ("launch size", "size")):
    for v, g in A.groupby(col, observed=True):
        den = g.loc[g["win"], "y"].sum()
        r = [g.loc[g["win"] & g["top_" + c], "y"].sum() / den for c in ("p1", "n1", "p3", "n3")]
        lines.append(f"| {name} | {int(v) + 1 if col == 'band' else v} | {len(g)} | {int(g['win'].sum())} | "
                     f"{r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.3f} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
