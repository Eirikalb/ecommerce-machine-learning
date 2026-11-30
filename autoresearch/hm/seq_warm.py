"""Fill the SASRec disk cache (hm_seq_model.DISK_DIR) for the val chain, outside the timed run.

Same chain as hm_train in val mode: base fit before the oldest label week of the first val week, then one fine-tune
per week up to the last label week of the last val week. Each snapshot only sees rows before its own day; the
filter below stops at the last val week start, so no val or check truth row is read.
usage: seq_warm.py [n_train_weeks=4] [seed=HM_SEED] [max_steps]
The first fine-tune's loss (targets = the week after the base fit) is a cheap screen for SASRec settings.
"""
import os
import sys

import numpy as np
import pandas as pd

import hm_prepare as hp
import hm_seq
import hm_seq_model as M

if __name__ == "__main__":
    n_weeks = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else hp.SEED
    max_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 99   # 1 = screen: base fit + first fine-tune only
    first = pd.Timestamp(hp.VAL_WEEKS[0])
    last = pd.Timestamp(hp.VAL_WEEKS[-1])
    origin = first - pd.Timedelta(days=7 * n_weeks)
    tx = pd.read_parquet(os.path.join(hp.DATA_DIR, "transactions.parquet"), columns=["t_dat", "cid", "article_id"],
                         filters=[("t_dat", ">=", (origin - pd.Timedelta(days=hm_seq.SEQ_HIST_DAYS)).date()),
                                  ("t_dat", "<", last.date())])
    tx["t_dat"] = pd.to_datetime(tx["t_dat"])
    tx = tx[tx["t_dat"] < last].reset_index(drop=True)
    arts = pd.read_parquet(os.path.join(hp.DATA_DIR, "articles.parquet"), columns=["article_id"])["article_id"]
    m = M.model_at(tx, arts.to_numpy(), origin, seed)
    d = origin
    k = 0
    while d + pd.Timedelta(days=7) <= last and k < max_steps:
        m.step_week(tx, d)
        d = d + pd.Timedelta(days=7)
        k += 1
    print(f"warm done: {len(os.listdir(M.DISK_DIR))} snapshot files in {M.DISK_DIR}", flush=True)
