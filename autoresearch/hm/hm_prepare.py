"""Fixed harness for the H&M autoresearch loop. The agent never edits this file.

It holds the time split, the MAP@12 scorer, the candidate-recall diagnostic, the budget watchdog and the
summary printout. Data comes from the parquet files written once by `autoresearch/data_prep.py`
(~/.cache/hm/). This file never reads the Kaggle CSVs.

Modes (`load_split(mode)`; the env var HM_MODE overrides the argument, so the same hm_train.py runs unchanged):
  val     holdout 2020-09-16..22, tx before 2020-09-16, targets = customers who bought in the holdout week.
          The only mode the agent uses.
  check   the same, shifted one week back (holdout 2020-09-09..15). Human only: catches overfitting to `val`.
  submit  tx = all data, targets = all customers. evaluate_map12 writes submission.csv instead of scoring.

Usage from hm_train.py:
    split = load_split("val")
    ...
    report(evaluate_map12(preds), *candidate_recall(cands))
"""
import os
import resource
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------------------------
# Constants (fixed)
# ---------------------------------------------------------------------------------------------------------------
DATA_DIR = os.path.expanduser(os.environ.get("HM_CACHE", "~/.cache/hm"))
VAL_START = "2020-09-16"         # last week in the data: 2020-09-16 .. 2020-09-22
HOLDOUT_START = VAL_START
HOLDOUT_DAYS = 7
K = 12
TIME_BUDGET = 900                # seconds of wall clock for a whole hm_train.py run
TIME_KILL = 1.2 * TIME_BUDGET    # the watchdog kills the run past this
MEM_SOFT_GB = 7.0                # what a run should stay under (a second loop shares this 16 GB Mac)
MEM_HARD_GB = 8.5                # the watchdog kills the run above this
NUM_THREADS = 6                  # LightGBM num_threads
SEED = int(os.environ.get("HM_SEED", "42"))

_T0 = time.time()
_STATE = {"peak_rss_gb": 0.0, "mode": None, "holdout_start": None, "truth": None, "targets": None}


# ---------------------------------------------------------------------------------------------------------------
# Watchdog
# ---------------------------------------------------------------------------------------------------------------
def _rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes
    return r / 1e9 if sys.platform == "darwin" else r * 1024 / 1e9


def _watchdog():
    while True:
        rss = _rss_gb()
        _STATE["peak_rss_gb"] = rss
        el = time.time() - _T0
        if rss > MEM_HARD_GB:
            print(f"BUDGET_KILL: memory (peak_rss_gb {rss:.2f} > {MEM_HARD_GB})", flush=True)
            os._exit(3)
        if el > TIME_KILL:
            print(f"BUDGET_KILL: time ({el:.0f}s > {TIME_KILL:.0f}s)", flush=True)
            os._exit(3)
        time.sleep(1.0)


_WATCHDOG_STARTED = False


def _start_watchdog():
    global _WATCHDOG_STARTED
    if not _WATCHDOG_STARTED:
        threading.Thread(target=_watchdog, daemon=True).start()
        _WATCHDOG_STARTED = True


# ---------------------------------------------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Split:
    tx: pd.DataFrame                 # transactions strictly before holdout_start
    articles: pd.DataFrame
    customers: pd.DataFrame          # cid int32 + customer attributes
    holdout_start: pd.Timestamp
    target_customers: np.ndarray     # int32 cids to predict for (sorted)
    mode: str


def load_split(mode="val"):
    mode = os.environ.get("HM_MODE", mode)
    if mode not in ("val", "check", "submit"):
        raise ValueError(f"unknown mode {mode!r}")
    _start_watchdog()

    tx = pd.read_parquet(os.path.join(DATA_DIR, "transactions.parquet"))
    articles = pd.read_parquet(os.path.join(DATA_DIR, "articles.parquet"))
    customers = pd.read_parquet(os.path.join(DATA_DIR, "customers.parquet"))

    if mode == "submit":
        hs = tx["t_dat"].max() + pd.Timedelta(days=1)
        targets = customers["cid"].to_numpy(dtype=np.int32)
        truth = None
    else:
        hs = pd.Timestamp(VAL_START) - pd.Timedelta(days=7 if mode == "check" else 0)
        he = hs + pd.Timedelta(days=HOLDOUT_DAYS)
        hold = tx[(tx["t_dat"] >= hs) & (tx["t_dat"] < he)][["cid", "article_id"]].drop_duplicates()
        truth = hold.reset_index(drop=True)
        targets = np.sort(truth["cid"].unique()).astype(np.int32)
        tx = tx[tx["t_dat"] < hs].reset_index(drop=True)
        del hold

    _STATE.update(mode=mode, holdout_start=hs, truth=truth, targets=targets)
    print(f"load_split: mode={mode} holdout_start={hs.date()} tx_rows={len(tx):,} n_target={len(targets):,}",
          flush=True)
    return Split(tx=tx, articles=articles, customers=customers, holdout_start=hs,
                 target_customers=targets, mode=mode)


# ---------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------
def _apk(actual, predicted, k=K):
    score, hits, seen = 0.0, 0, set()
    for i, p in enumerate(predicted[:k]):
        if p in actual and p not in seen:
            hits += 1
            score += hits / (i + 1.0)
        seen.add(p)
    return score / min(len(actual), k)


def _dedup12(lst):
    out, seen = [], set()
    for a in lst:
        a = int(a)
        if a not in seen:
            out.append(a)
            seen.add(a)
            if len(out) == K:
                break
    return out


def evaluate_map12(preds):
    """preds: {cid: [article_id, ...]}. MAP@12 over customers who bought in the holdout week (missing = 0).

    In submit mode it writes submission.csv (next to this file) and returns nan."""
    if _STATE["mode"] == "submit":
        ids = pd.read_parquet(os.path.join(DATA_DIR, "customer_ids.parquet"))
        rows = [" ".join(f"{a:010d}" for a in _dedup12(preds.get(int(c), []))) for c in ids["cid"].to_numpy()]
        sub = pd.DataFrame({"customer_id": ids["customer_id"], "prediction": rows})
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "submission.csv")
        sub.to_csv(path, index=False)
        print(f"wrote {path} ({len(sub):,} rows)", flush=True)
        return float("nan")
    truth = _STATE["truth"].groupby("cid")["article_id"].apply(set)
    total = 0.0
    for c, actual in truth.items():
        p = preds.get(int(c))
        if p is not None:
            total += _apk(actual, _dedup12(p))
    return total / len(truth)


def candidate_recall(cands):
    """cands: {cid: iterable of article_id} or a DataFrame with columns cid, article_id.

    Returns (share of holdout (customer, article) pairs covered by the candidates,
             mean number of distinct candidates per target customer)."""
    if isinstance(cands, pd.DataFrame):
        cd = cands[["cid", "article_id"]].drop_duplicates()
    else:
        cid = np.fromiter((c for c, v in cands.items() for _ in v), dtype=np.int64)
        art = np.fromiter((a for v in cands.values() for a in v), dtype=np.int64)
        cd = pd.DataFrame({"cid": cid, "article_id": art}).drop_duplicates()
    targets = _STATE["targets"]
    cd = cd[cd["cid"].isin(targets)]
    n_cands = len(cd) / max(1, len(targets))
    if _STATE["mode"] == "submit":
        return float("nan"), n_cands
    truth = _STATE["truth"]
    hit = truth.merge(cd.astype({"cid": truth["cid"].dtype, "article_id": truth["article_id"].dtype}),
                      on=["cid", "article_id"], how="inner")
    return len(hit) / len(truth), n_cands


def report(map12, recall, n_cands):
    wall = time.time() - _T0
    peak = max(_STATE["peak_rss_gb"], _rss_gb())
    print("---")
    print(f"map12:            {map12:.6f}")
    print(f"cand_recall:      {recall:.4f}")
    print(f"n_cands:          {n_cands:.1f}")
    print(f"wall_seconds:     {wall:.1f}")
    print(f"peak_rss_gb:      {peak:.1f}")
    print(f"n_target:         {len(_STATE['targets'])}")
    print(f"holdout_start:    {_STATE['holdout_start'].date()}")
    print(f"mode:             {_STATE['mode']}")
    sys.stdout.flush()
