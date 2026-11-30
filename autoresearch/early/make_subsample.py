"""E28: a smaller retailer. Keep a fixed random share of customers (all their transactions) and write a data folder
the harness can read via window_dump.py --data.

Usage: python make_subsample.py <percent of customers, e.g. 5> <out dir>
Customers are kept by a multiplicative hash of cid, so the 2% sample is a subset of the 5% and 20% samples.
articles.parquet and customers.parquet are copied unchanged.
"""
import os
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PCT, OUT = float(sys.argv[1]), os.path.expanduser(sys.argv[2])
SRC = os.path.expanduser("~/.cache/hm")
os.makedirs(OUT, exist_ok=True)
for f in ("articles.parquet", "customers.parquet"):
    if not os.path.exists(os.path.join(OUT, f)):
        shutil.copy(os.path.join(SRC, f), os.path.join(OUT, f))
pf = pq.ParquetFile(os.path.join(SRC, "transactions.parquet"))
w = pq.ParquetWriter(os.path.join(OUT, "transactions.parquet"), pf.schema_arrow)
kept = total = 0
for i in range(pf.num_row_groups):
    rg = pf.read_row_group(i)
    cid = rg["cid"].to_numpy().astype(np.uint64)
    h = (cid * np.uint64(2654435761)) % np.uint64(2 ** 32)
    m = h < np.uint64(int(PCT / 100 * 2 ** 32))
    w.write_table(rg.filter(pa.array(m)))
    kept += int(m.sum()); total += len(m)
w.close()
print(f"kept {kept:,} of {total:,} transactions ({100 * kept / total:.2f}%) -> {OUT}")
