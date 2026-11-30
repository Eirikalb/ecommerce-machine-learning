"""E62b: audience reach per article, point-in-time, from the seq_pit.py monthly snapshots.

Usage: python reach_build.py
For every article (first sale on or after 2018-11-01): the snapshot of its launch month (built from transactions
before the month start, so before the launch); the launch's vector = mean item factor of its 20 nearest existing
items of the same department in CLIP image space; reach = n_active x share of the 20,000 sampled active customers
whose score for that vector beats their 50th-best existing item ("how many people would this be recommended to");
also the mean score margin. Writes ~/.cache/hm/seq_pit/reach.parquet (article_id, reach, reach_margin).
"""
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

C = os.path.expanduser("~/.cache/hm")
pf = pq.ParquetFile(os.path.join(C, "transactions.parquet"))
st_us = int(pd.Timestamp(pc.min(pf.read_row_group(0, columns=["t_dat"])["t_dat"]).as_py()).normalize().value // 1000)
fd = None
for i in range(pf.num_row_groups):
    rg = pf.read_row_group(i, columns=["t_dat", "article_id"])
    d = pd.Series(pc.divide(pc.subtract(pc.cast(rg["t_dat"], pa.int64()), st_us), 86_400_000_000).to_numpy(),
                  index=rg["article_id"].to_numpy()).groupby(level=0).min()
    fd = d if fd is None else pd.concat([fd, d]).groupby(level=0).min()
launch = pd.Timestamp(st_us * 1000) + pd.to_timedelta(fd.values, unit="D")
month = pd.Series(launch.to_period("M").to_timestamp(), index=fd.index)
art = pd.read_parquet(os.path.join(C, "articles.parquet"), columns=["article_id", "department_no"]).set_index("article_id")
clip = pq.read_table(os.path.join(C, "clip_vitb32.parquet")).to_pandas().set_index("article_id")
out = []
for m in sorted(month.unique()):
    path = os.path.join(C, "seq_pit", f"{m.date()}.npz")
    if not os.path.exists(path):
        continue
    z = np.load(path)
    items = z["item_ids"]
    has = np.isin(items, clip.index.values)
    items, item_f = items[has], z["item_f"][has]
    E_i = clip.reindex(items).to_numpy(np.float32)
    dep_i = art["department_no"].reindex(items).values
    L = month.index[(month == m).values]
    L = np.asarray(L[np.isin(L, clip.index.values)])   # launches of month m are not in its snapshot (built before it)
    dep_l = art["department_no"].reindex(L).values
    E_l = clip.reindex(L).to_numpy(np.float32)
    for s in range(0, len(L), 500):
        S = E_l[s:s + 500] @ E_i.T
        S[dep_l[s:s + 500][:, None] != dep_i[None, :]] = -np.inf
        top = np.argpartition(-S, 19, axis=1)[:, :20]
        ok = np.isfinite(np.take_along_axis(S, top, 1)).all(1)
        V = item_f[top].mean(1)
        sc = z["cust_f"] @ V.T                                   # sampled customers x launches
        beat = sc > z["thr"][:, None]
        out.append(pd.DataFrame({"article_id": L[s:s + 500], "reach": np.where(ok, beat.mean(0) * z["n_active"], np.nan),
                                 "reach_margin": np.where(ok, (sc - z["thr"][:, None]).mean(0), np.nan)}))
    print(f"{m.date()}: {len(L)} launches", flush=True)
R = pd.concat(out, ignore_index=True)
R.to_parquet(os.path.join(C, "seq_pit", "reach.parquet"), index=False)
print(f"wrote {len(R)} articles; reach median {R['reach'].median():.0f}, share > 0 {(R['reach'] > 0).mean():.2f}")
