"""Fixed harness (v2) for the H&M autoresearch loop. The agent never edits this file.

v2: rolling validation over 3 weeks, a fast screening mode, an untouched check week, and a sleep-proof watchdog.

Modes (`run(fn, mode)`; the env var HM_MODE overrides the argument, so the same hm_train.py runs unchanged):
  val     3 holdout weeks starting 2020-09-02, 09-09 and 09-16. Each week's Split holds only tx before its own
          start. The metric is the mean MAP@12 over the 3 weeks. The only mode the agent uses.
  check   one untouched earlier week starting 2020-08-26. Human only.
  submit  tx = all data, targets = all customers. Writes submission.csv instead of scoring.

Screening: HM_SAMPLE=0.1 scores a fixed 10% customer sample (the same customers every run, chosen by a hash of
cid) on the last val week only. `split.sample` is then a predicate array over cids that hm_train.py may use to
restrict its training customers. With no HM_SAMPLE, `split.sample` is None.

Usage from hm_train.py:
    def fit_predict(split):          # one week
        ...
        return preds, cands          # preds {cid: [article_id]}, cands DataFrame(cid, article_id) or dict
    run(fit_predict)
"""
import gc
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
VAL_WEEKS = ["2020-09-02", "2020-09-09", "2020-09-16"]
CHECK_WEEKS = ["2020-08-26"]
HOLDOUT_DAYS = 7
K = 12
TIME_BUDGET = 1800               # seconds (monotonic: sleep does not count) for a whole full-mode run
TIME_KILL = 1.2 * TIME_BUDGET
MEM_SOFT_GB = 8.0                # what a run should stay under (a second loop shares this 16 GB Mac)
MEM_HARD_GB = 9.5                # the watchdog kills the run above this
NUM_THREADS = 6                  # LightGBM num_threads
SEED = int(os.environ.get("HM_SEED", "42"))
SAMPLE = float(os.environ.get("HM_SAMPLE", "0") or 0)

_T0 = time.monotonic()
_STATE = {"peak_rss_gb": 0.0}


# ---------------------------------------------------------------------------------------------------------------
# Watchdog (time.monotonic is mach_absolute_time on macOS, which stops while the machine sleeps)
# ---------------------------------------------------------------------------------------------------------------
def _rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r * 1024 / 1e9


def _watchdog():
    while True:
        rss = _rss_gb()
        _STATE["peak_rss_gb"] = rss
        el = time.monotonic() - _T0
        if rss > MEM_HARD_GB:
            print(f"BUDGET_KILL: memory (peak_rss_gb {rss:.2f} > {MEM_HARD_GB})", flush=True)
            os._exit(3)
        if el > TIME_KILL:
            print(f"BUDGET_KILL: time ({el:.0f}s > {TIME_KILL:.0f}s)", flush=True)
            os._exit(3)
        time.sleep(1.0)


threading.Thread(target=_watchdog, daemon=True).start()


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
    sample: object                   # None, or a bool array indexed by cid: True = in the screening sample


def _sample_mask(n_cust):
    if not SAMPLE:
        return None
    h = (np.arange(n_cust, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32)
    return (h.astype(np.float64) / 2 ** 32) < SAMPLE


def _weeks(mode):
    if mode == "val":
        return VAL_WEEKS[-1:] if SAMPLE else VAL_WEEKS
    if mode == "check":
        return CHECK_WEEKS
    return [None]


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


def _map12(preds, truth):
    t = truth.groupby("cid")["article_id"].apply(set)
    total = 0.0
    for c, actual in t.items():
        p = preds.get(int(c))
        if p is not None:
            total += _apk(actual, _dedup12(p))
    return total / len(t)


def _recall(cands, truth, targets):
    if isinstance(cands, pd.DataFrame):
        cd = cands[["cid", "article_id"]].drop_duplicates()
    else:
        cid = np.fromiter((c for c, v in cands.items() for _ in v), dtype=np.int64)
        art = np.fromiter((a for v in cands.values() for a in v), dtype=np.int64)
        cd = pd.DataFrame({"cid": cid, "article_id": art}).drop_duplicates()
    cd = cd[cd["cid"].isin(targets)]
    n_cands = len(cd) / max(1, len(targets))
    if truth is None:
        return float("nan"), n_cands
    hit = truth.merge(cd.astype({"cid": truth["cid"].dtype, "article_id": truth["article_id"].dtype}),
                      on=["cid", "article_id"], how="inner")
    return len(hit) / len(truth), n_cands


def _write_submission(preds):
    ids = pd.read_parquet(os.path.join(DATA_DIR, "customer_ids.parquet"))
    rows = [" ".join(f"{a:010d}" for a in _dedup12(preds.get(int(c), []))) for c in ids["cid"].to_numpy()]
    sub = pd.DataFrame({"customer_id": ids["customer_id"], "prediction": rows})
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "submission.csv")
    sub.to_csv(path, index=False)
    print(f"wrote {path} ({len(sub):,} rows)", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------
def run(fit_predict, mode="val"):
    """Call fit_predict(split) once per holdout week, score each week, print the summary block."""
    mode = os.environ.get("HM_MODE", mode)
    if mode not in ("val", "check", "submit"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode != "val" and SAMPLE:
        raise ValueError("HM_SAMPLE is only for val screening")

    tx_all = pd.read_parquet(os.path.join(DATA_DIR, "transactions.parquet"))
    articles = pd.read_parquet(os.path.join(DATA_DIR, "articles.parquet"))
    customers = pd.read_parquet(os.path.join(DATA_DIR, "customers.parquet"))
    mask = _sample_mask(len(customers))

    rows = []
    for w in _weeks(mode):
        if w is None:
            hs = tx_all["t_dat"].max() + pd.Timedelta(days=1)
            targets = customers["cid"].to_numpy(dtype=np.int32)
            truth = None
        else:
            hs = pd.Timestamp(w)
            he = hs + pd.Timedelta(days=HOLDOUT_DAYS)
            truth = (tx_all[(tx_all["t_dat"] >= hs) & (tx_all["t_dat"] < he)][["cid", "article_id"]]
                     .drop_duplicates().reset_index(drop=True))
            if mask is not None:
                truth = truth[mask[truth["cid"].to_numpy()]].reset_index(drop=True)
            targets = np.sort(truth["cid"].unique()).astype(np.int32)
        tx = tx_all[tx_all["t_dat"] < hs].reset_index(drop=True) if w is not None else tx_all
        print(f"week {hs.date()}: mode={mode} sample={SAMPLE or 1.0} tx_rows={len(tx):,} n_target={len(targets):,}",
              flush=True)
        t1 = time.monotonic()
        split = Split(tx=tx, articles=articles, customers=customers, holdout_start=hs,
                      target_customers=targets, mode=mode, sample=mask)
        preds, cands = fit_predict(split)
        del split, tx
        if truth is None:
            _write_submission(preds)
            rows.append((hs, float("nan"), float("nan"), _recall(cands, None, targets)[1], len(targets)))
        else:
            m = _map12(preds, truth)
            rec, nc = _recall(cands, truth, targets)
            rows.append((hs, m, rec, nc, len(targets)))
            print(f"week_map12 {hs.date()}: {m:.6f}  recall {rec:.4f}  n_cands {nc:.1f}  "
                  f"({time.monotonic() - t1:.0f}s)", flush=True)
        del preds, cands, truth
        gc.collect()

    wall = time.monotonic() - _T0
    peak = max(_STATE["peak_rss_gb"], _rss_gb())
    print("---")
    print(f"map12:            {np.mean([r[1] for r in rows]):.6f}")
    for r in rows:
        print(f"map12_{r[0].date()}: {r[1]:.6f}")
    print(f"cand_recall:      {np.mean([r[2] for r in rows]):.4f}")
    print(f"n_cands:          {np.mean([r[3] for r in rows]):.1f}")
    print(f"wall_seconds:     {wall:.1f}")
    print(f"peak_rss_gb:      {peak:.1f}")
    print(f"n_target:         {sum(r[4] for r in rows)}")
    print(f"mode:             {mode}{' screen' if SAMPLE else ''}")
    print(f"sample:           {SAMPLE or 1.0}")
    sys.stdout.flush()
