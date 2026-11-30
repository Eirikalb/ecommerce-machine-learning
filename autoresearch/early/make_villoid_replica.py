"""E69: a Villoid-like replica of the H&M data: online purchases only (sales_channel_id == 2) and a fixed random share
of customers (default 2%), written as a data folder the harness can read (plan_dump.py --data / window_dump.py --data).

Usage: python make_villoid_replica.py <out dir> [percent of customers, default 2]
Customers are kept by the same multiplicative hash of cid as make_subsample.py. articles / customers copied.
"""
import os
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

OUT = os.path.expanduser(sys.argv[1])
PCT = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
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
    m = ((cid * np.uint64(2654435761)) % np.uint64(2 ** 32) < np.uint64(int(PCT / 100 * 2 ** 32))) & \
        (rg["sales_channel_id"].to_numpy() == 2)
    w.write_table(rg.filter(pa.array(m)))
    kept += int(m.sum()); total += len(m)
w.close()
print(f"kept {kept:,} of {total:,} transactions ({100 * kept / total:.2f}%) -> {OUT}")
