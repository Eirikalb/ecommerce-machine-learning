"""Where does a full-size run set its memory peak? Builds one label week's candidates (week 2020-09-09, all its
buyers) exactly as hm_train does, printing peak RSS at each stage, then converts the frame the way the ranker and
predict calls do. Reads only transactions before 2020-09-16 (no holdout truth).

usage: mem_probe.py
"""
import os
import resource
import time
import tracemalloc

import numpy as np
import pandas as pd

import hm_prepare as hp
import hm_train
import hm_seq


def mem(tag):
    # ru_maxrss under-reports when macOS compresses or swaps pages; tracemalloc counts what numpy/pandas allocated
    cur, peak = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
    print(f"  mem {tag}: rss peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB, "
          f"allocated now {cur / 1e9:.2f} GB, allocated peak {peak / 1e9:.2f} GB", flush=True)
    if tracemalloc.is_tracing():
        tracemalloc.reset_peak()


if __name__ == "__main__":
    tracemalloc.start()
    HS = pd.Timestamp(hp.VAL_WEEKS[-1])
    t0 = HS - pd.Timedelta(days=7)
    tx_all = pd.read_parquet(os.path.join(hp.DATA_DIR, "transactions.parquet"))
    tx = tx_all[tx_all["t_dat"] < HS].reset_index(drop=True)
    del tx_all
    articles = pd.read_parquet(os.path.join(hp.DATA_DIR, "articles.parquet"))
    customers = pd.read_parquet(os.path.join(hp.DATA_DIR, "customers.parquet"))
    mem("loaded")
    split = hp.Split(tx=tx, articles=articles, customers=customers, holdout_start=HS,
                     target_customers=np.array([], dtype=np.int32), mode="val", sample=None)
    hm_train.MEM_TRACE = True
    hm_train._mem = mem              # the in-function stage prints use the tracemalloc version
    hm_train.setup(split)
    del tx, split
    mem("setup")
    seqm = hm_seq.client(articles["article_id"].to_numpy(), [42 + k for k in range(hm_train.SEQ_MODELS)])
    seqm.set_holdout(HS)
    seqm.model_at(t0)
    buyers = hm_train.tx[(hm_train.tx["t_dat"] >= t0)]["cid"].unique()
    t = time.monotonic()
    c, _ = hm_train.week_candidates(t0, buyers, seqm)
    mem(f"week_candidates done ({len(c):,} rows x {c.shape[1]} cols, {time.monotonic() - t:.0f}s)")
    print("  frame bytes", f"{c.memory_usage(deep=True).sum() / 1e9:.2f} GB", flush=True)
    X = c[hm_train.FEATS].to_numpy(np.float32)
    mem(f"float32 matrix {X.nbytes / 1e9:.2f} GB")
    del X
    print("  worker", f"{seqm.child_rss_gb():.2f} GB", flush=True)
