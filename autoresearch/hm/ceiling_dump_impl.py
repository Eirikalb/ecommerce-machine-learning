"""Ceiling analysis, step 1: run the current system on a pre-holdout week and save everything the analysis needs.

Runs hm_train.fit_predict unchanged on week 2020-08-19..25 (before the check and val weeks), then saves to
~/.cache/hm/ceiling/ (local cache only: these files hold customer ids):
  cands_<week>.parquet  the full candidate frame with the ranker score and each source's rank
  truth_<week>.parquet  the week's (customer, article) purchases, with the sequence model's score for each and its
                        rank among (a) every article sold in the 28 days before the week and (b) the 90 days before
  preds_<week>.parquet  the system's 12 per customer
  hvec_<week>.npy, hcid_<week>.npy  the sequence model's customer vectors (four seeds concatenated) for the buyers

usage: ceiling_dump.py [week_start=2020-08-19]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import hm_prepare as hp

hp.TIME_KILL = 4 * 3600   # analysis run, not an experiment: the cold sequence-model fits for this week take about an hour
import hm_train

WEEK = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2020-08-19")
FIRST_GUARDED = pd.Timestamp(min(hp.CHECK_WEEKS + hp.VAL_WEEKS))
assert WEEK + pd.Timedelta(days=hp.HOLDOUT_DAYS) <= FIRST_GUARDED, "week overlaps check/val weeks"
OUT = os.path.expanduser("~/.cache/hm/ceiling")
os.makedirs(OUT, exist_ok=True)
tag = WEEK.strftime("%m%d")
t_start = time.time()

tx_all = pd.read_parquet(os.path.join(hp.DATA_DIR, "transactions.parquet"))
tx_all = tx_all[tx_all["t_dat"] < FIRST_GUARDED].reset_index(drop=True)
articles = pd.read_parquet(os.path.join(hp.DATA_DIR, "articles.parquet"))
customers = pd.read_parquet(os.path.join(hp.DATA_DIR, "customers.parquet"))
he = WEEK + pd.Timedelta(days=hp.HOLDOUT_DAYS)
truth = tx_all[(tx_all["t_dat"] >= WEEK) & (tx_all["t_dat"] < he)][["cid", "article_id"]].drop_duplicates()
targets = np.sort(truth["cid"].unique()).astype(np.int32)
tx = tx_all[tx_all["t_dat"] < WEEK].reset_index(drop=True)
del tx_all
split = hp.Split(tx=tx, articles=articles, customers=customers, holdout_start=WEEK, target_customers=targets,
                 mode="val", sample=None)
hm_train.KEEP_CANDS = True
preds, _ = hm_train.fit_predict(split)
print(f"week {WEEK.date()}  map12 {hp._map12(preds, truth):.6f}  targets {len(targets):,}  "
      f"({time.time() - t_start:.0f}s)", flush=True)

cands = hm_train.LAST_CANDS
srcs = [v for v in hm_train.SOURCES.values() if v in cands.columns]
keep = ["cid", "article_id", "score"] + srcs + [c for c in ("seq_score", "seq_rel") if c in cands.columns]
cands[keep].to_parquet(os.path.join(OUT, f"cands_{tag}.parquet"), index=False)
pd.DataFrame([(c, i, a) for c, lst in preds.items() for i, a in enumerate(lst)],
             columns=["cid", "pos", "article_id"]).to_parquet(os.path.join(OUT, f"preds_{tag}.parquet"), index=False)
del cands
hm_train.LAST_CANDS = None

# ---- the sequence model's view of every purchase, against the whole recent catalogue ----
import hm_seq  # noqa: E402

seqm = hm_seq._client
cust_row, H = seqm.customer_vectors(targets, WEEK)
E = seqm.item_matrix()
ids = seqm.ids
np.save(os.path.join(OUT, f"hvec_{tag}.npy"), H.astype("float32"))
np.save(os.path.join(OUT, f"hcid_{tag}.npy"), cust_row.index.to_numpy().astype("int32"))
rows = {}
for days in (28, 90):
    act = np.sort(tx.loc[tx["t_dat"] >= WEEK - pd.Timedelta(days=days), "article_id"].unique())
    pi = ids.get_indexer(act) + 1
    P = E[pi[pi > 0]].astype("float32")
    rows[days] = (act[pi > 0], P)
t = truth.copy()
t["seq_score"] = seqm.scores(t["cid"].to_numpy(), t["article_id"].to_numpy(), cust_row, H, E)
for days, (act, P) in rows.items():
    rank = np.full(len(t), np.nan, dtype="float32")
    t_sorted = t.reset_index(drop=True)
    by = t_sorted.groupby("cid").indices
    ucode = cust_row.index.to_numpy()
    for st in range(0, len(ucode), 2000):
        blk = ucode[st:st + 2000]
        S = H[st:st + 2000] @ P.T                       # 2000 x n_active scores
        for j, c in enumerate(blk):
            ix = by.get(c)
            if ix is None:
                continue
            ts = t_sorted.loc[ix, "seq_score"].to_numpy()
            ok = ~np.isnan(ts)
            if ok.any():
                rank[ix[ok]] = 1 + (S[j][None, :] > ts[ok][:, None]).sum(axis=1)
    t[f"seq_rank{days}"] = rank
    t[f"n_active{days}"] = len(act)
t.to_parquet(os.path.join(OUT, f"truth_{tag}.parquet"), index=False)
print(f"saved to {OUT} ({time.time() - t_start:.0f}s)", flush=True)
