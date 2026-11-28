"""E62b: point-in-time customer x item embedding snapshots for an "audience reach" feature.

Usage: python seq_pit.py <cutoff YYYY-MM-DD or comma list> [--budget 540]
For each cutoff (a month start) writes ~/.cache/hm/seq_pit/<cutoff>.npz from transactions strictly before it:
  a truncated SVD (k = 64) of the log1p customer x item purchase matrix over the 180 days before the cutoff (items
  with >= 5 buyers) -- a fast stand-in for a sequence model (SASRec); the same file layout can hold SASRec factors;
  item_ids, item_f (item factors), cust_f for 20,000 sampled customers active in the 30 days before the cutoff,
  their 50th-best item score (thr), and n_active (to scale counts).
Reach of a new launch (computed in early_train.py) = n_active x share of sampled customers whose score for the
launch's vector beats their 50th-best existing item.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

OUTD = os.path.expanduser("~/.cache/hm/seq_pit")
os.makedirs(OUTD, exist_ok=True)
cuts = sys.argv[1].split(",")
BUDGET = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 540
t0 = time.time()
pf = pq.ParquetFile(os.path.expanduser("~/.cache/hm/transactions.parquet"))
st_us = int(pd.Timestamp(pc.min(pf.read_row_group(0, columns=["t_dat"])["t_dat"]).as_py()).normalize().value // 1000)
todo = [c for c in cuts if not os.path.exists(os.path.join(OUTD, f"{c}.npz"))]
if todo:
    parts = []
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=["t_dat", "cid", "article_id"])
        parts.append(pd.DataFrame({"day": pc.divide(pc.subtract(pc.cast(rg["t_dat"], pa.int64()), st_us),
                                                    86_400_000_000).to_numpy().astype(np.int16),
                                   "cid": rg["cid"].to_numpy(), "a": rg["article_id"].to_numpy()}))
    tx = pd.concat(parts, ignore_index=True)
    del parts
data_start = pd.Timestamp(st_us * 1000)
for c in todo:
    if time.time() - t0 > BUDGET - 150:
        break
    cd = (pd.Timestamp(c) - data_start).days
    w = tx[(tx["day"] < cd) & (tx["day"] >= cd - 180)]
    nb = w.groupby("a")["cid"].nunique()
    items = np.sort(nb.index[nb >= 5].values)
    w = w[w["a"].isin(items)]
    cu, ci = np.unique(w["cid"].values, return_inverse=True)
    ii = np.searchsorted(items, w["a"].values)
    M = sp.csr_matrix((np.ones(len(w), np.float32), (ci, ii)), shape=(len(cu), len(items)))
    M.sum_duplicates()
    M.data = np.log1p(M.data)
    svd = TruncatedSVD(64, algorithm="randomized", n_iter=4, random_state=0).fit(M)
    item_f = svd.components_.T.astype(np.float32)                         # items x 64
    active = np.unique(w.loc[w["day"] >= cd - 30, "cid"].values)
    rng = np.random.default_rng(0)
    samp = rng.choice(active, size=min(20000, len(active)), replace=False)
    cust_f = (M[np.searchsorted(cu, samp)] @ item_f).astype(np.float32)   # fold-in: purchases x item factors
    thr = np.empty(len(samp), np.float32)
    for s in range(0, len(samp), 2000):
        sc = cust_f[s:s + 2000] @ item_f.T
        thr[s:s + 2000] = -np.partition(-sc, 49, axis=1)[:, 49]
    np.savez(os.path.join(OUTD, f"{c}.npz"), item_ids=items, item_f=item_f, cust_f=cust_f, thr=thr,
             n_active=len(active))
    print(f"{c}: {len(cu)} customers, {len(items)} items, {len(active)} active, {time.time() - t0:.0f}s", flush=True)
print(f"{sum(os.path.exists(os.path.join(OUTD, f'{c}.npz')) for c in cuts)}/{len(cuts)} snapshots, {time.time() - t0:.0f}s")
