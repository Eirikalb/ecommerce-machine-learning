"""C104: alternative Villoid replicas, the same logic as make_villoid_replica.py (branch claude/early-v3-ca58e3):
online purchases only (sales_channel_id == 2) of a 2% customer sample, chosen by the same multiplicative hash of
cid, h = cid x 2654435761 mod 2^32. The original keeps h < 2% x 2^32 (salt 0, ~/.cache/hm_villoid). Salt s keeps
the s-th next slice, (h - s x 2% x 2^32) mod 2^32 < 2% x 2^32, so the five samples are disjoint, equally random
2% samples of the customers. articles / customers are copied.

usage: make_replicas.py <out dir> <salt 1..> [percent, default 2]
"""
import os
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

OUT = os.path.expanduser(sys.argv[1])
SALT = int(sys.argv[2])
PCT = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
SRC = os.path.expanduser("~/.cache/hm")
os.makedirs(OUT, exist_ok=True)
for f in ("articles.parquet", "customers.parquet"):
    if not os.path.exists(os.path.join(OUT, f)):
        shutil.copy(os.path.join(SRC, f), os.path.join(OUT, f))
theta = np.uint64(int(PCT / 100 * 2 ** 32))
pf = pq.ParquetFile(os.path.join(SRC, "transactions.parquet"))
w = pq.ParquetWriter(os.path.join(OUT, "transactions.parquet"), pf.schema_arrow)
kept = total = 0
cust = set()
for i in range(pf.num_row_groups):
    rg = pf.read_row_group(i)
    cid = rg["cid"].to_numpy().astype(np.uint64)
    h = (cid * np.uint64(2654435761)) % np.uint64(2 ** 32)
    m = (((h + np.uint64(2 ** 32) - np.uint64(SALT) * theta) % np.uint64(2 ** 32)) < theta) & \
        (rg["sales_channel_id"].to_numpy() == 2)
    w.write_table(rg.filter(pa.array(m)))
    kept += int(m.sum())
    total += len(m)
    cust.update(np.unique(cid[m]).tolist())
w.close()
print(f"salt {SALT}: kept {kept:,} of {total:,} transactions ({100 * kept / total:.2f}%), {len(cust):,} customers -> {OUT}")
