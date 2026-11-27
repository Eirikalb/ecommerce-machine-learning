"""Fixed harness for the early-winner autoresearch loop. The agent must never edit this file.

Task (as in hm_fashion_exploration.ipynb, section 4): after the first W days of sales of a newly launched
article, predict which articles land in the top 10% by units sold on days 7..55 after launch.

  eligible  first_sale >= data start + 56 days (an observed launch) and first_sale <= data end - 56 days
  target    units sold at age 7..55 (age = days since first_sale)
  winners   top 10% of test articles by target WITHIN each department (departments with >= 30 test articles)
  split     test  = launches >= the 80th percentile of eligible launch dates
            train = launches <  test_start - 56 days (so no training target overlaps the test period)

The train file gets a leak-proof view through load_split():
  * split.tx       every transaction before test_start (no test article appears there by construction)
  * split.test_early(W)   for test articles only their own rows with age < W (W <= 3)
  * nothing at all from a test article at age >= W, and nothing else on or after test_start

Scoring: score = mean within-department units_captured over W in {1, 2, 3}. Higher is better.
The target lives in compute_target(), the one place to swap in a stock-aware target later.

Modes (env EARLY_MODE, the agent never sets it):
  val    the decision split above
  check  human only: the same pipeline one window earlier. Test = launches in [q60, q80), train before q60 - 56 days,
         tx before q60. Log it to an untracked check.tsv every ~10 keeps; never use it for decisions.

Budget: a watchdog thread kills the run (exit 3) when peak RSS > MEM_HARD_GB or wall time > 1.2 * TIME_BUDGET.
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
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import spearmanr

pa.set_memory_pool(pa.system_memory_pool())   # give freed Arrow buffers back promptly

DATA_DIR = os.path.expanduser(os.environ.get("HM_CACHE", "~/.cache/hm"))
HORIZON = 56          # days of follow-up each eligible article needs; target window ends at age HORIZON-1
TARGET_FROM = 7       # target window starts at age 7
CENSOR_DAYS = 56      # launches in the first 56 days of data may predate the data, so they are excluded
WINDOWS = (1, 2, 3)   # days of sales signal that are scored
TOP = 0.10            # winners = top 10%
TIME_BUDGET = 300     # seconds of wall clock for one whole early_train.py run
MEM_HARD_GB = 3.5     # another loop shares this 16 GB Mac; the watchdog kills the run above this peak RSS
NUM_THREADS = 4       # LightGBM (and anything else multi-threaded) must use at most 4 threads
SEED = int(os.environ.get("EARLY_SEED", "0"))

# Winners are the top 10% *within each department* (a buyer's question: which of the new dresses will win, not
# "dresses sell more than socks" or "ladies sell more than kids"). Only departments with at least MIN_GROUP_TEST
# test articles are scored (so each scored department's top 10% has >= 3 articles); training uses every article.
WINNER_GROUP_COL = "department_no"
MIN_GROUP_TEST = 30
# Previous primary grouping (product-group phase), still printed as pg_* reference lines:
PG_COL = "product_group_name"
PG_MERGE = {
    "Underwear/nightwear": "Underwear",
    "Unknown": "Accessories", "Bags": "Accessories", "Stationery": "Accessories", "Cosmetic": "Accessories",
    "Garment and Shoe care": "Accessories", "Items": "Accessories", "Furniture": "Accessories",
    "Fun": "Accessories", "Interior textile": "Accessories",
}


def winner_groups(articles):
    """article_id -> winner group (department_no as a string)."""
    return articles[WINNER_GROUP_COL].astype(str)


def product_groups(articles):
    """article_id -> merged product group (the product-group phase's winner groups)."""
    return articles[PG_COL].astype(str).replace(PG_MERGE)


def compute_target(rows):
    """THE target, in one place so a stock-aware target can replace it later.
    rows: one row per transaction of the articles being labelled, at age TARGET_FROM..HORIZON-1, with columns
    article_id, age, day, cid, price, sales_channel_id. Returns a Series article_id -> target (float).
    Today: units sold at age 7..55."""
    return rows.groupby("article_id").size().astype("float64")

_T0 = time.time()
_PEAK = [0.0]


def _rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6   # macOS reports bytes, Linux kilobytes


def _watchdog():
    while True:
        rss = _rss_gb()
        _PEAK[0] = max(_PEAK[0], rss)
        el = time.time() - _T0
        if rss > MEM_HARD_GB:
            print(f"BUDGET_KILL: memory ({rss:.2f} GB > {MEM_HARD_GB} GB)", flush=True)
            os._exit(3)
        if el > 1.2 * TIME_BUDGET:
            print(f"BUDGET_KILL: time ({el:.0f} s > {1.2 * TIME_BUDGET:.0f} s)", flush=True)
            os._exit(3)
        time.sleep(0.5)


@dataclass
class Split:
    mode: str
    data_start: pd.Timestamp     # day 0 of the `day` columns
    test_start_day: float        # test articles have first_day >= this; tx has day < ceil(this)
    tx: pd.DataFrame             # day int16, cid int32, article_id int32, price float32, sales_channel_id int8
    launches: pd.DataFrame       # every article first sold before test_start: article_id -> first_day (int16)
    train: pd.DataFrame          # index article_id: first_day, y (target units at age 7..55)
    test: pd.DataFrame           # index article_id: first_day. No target.
    articles: pd.DataFrame       # articles.parquet, index article_id
    customers: pd.DataFrame      # index cid: FN, Active, age (float32), club_member_status and
                                 # fashion_news_frequency (categorical), postal_code (int32 code, -1 = missing)
    _test_rows: pd.DataFrame     # private: test articles' rows at age < max(WINDOWS)

    def test_early(self, W):
        """Rows of test articles with age < W (same columns as tx plus `age`). W must be <= max(WINDOWS)."""
        if not 1 <= W <= max(WINDOWS):
            raise ValueError(f"W must be in 1..{max(WINDOWS)}")
        return self._test_rows[self._test_rows["age"] < W].reset_index(drop=True)


_STATE = {}


def load_split(mode=None):
    """Build the split and start the watchdog. Call this first in early_train.py, with no argument."""
    mode = mode or os.environ.get("EARLY_MODE", "val")
    if mode not in ("val", "check"):
        raise ValueError(mode)
    threading.Thread(target=_watchdog, daemon=True).start()

    # one streaming pass over the parquet row groups: day number (int16), first sale per article
    pf = pq.ParquetFile(os.path.join(DATA_DIR, "transactions.parquet"))
    cols = ["t_dat", "cid", "article_id", "price", "sales_channel_id"]
    t0 = pf.read_row_group(0, columns=["t_dat"])["t_dat"]
    data_start = pd.Timestamp(pc.min(t0).as_py()).normalize()
    del t0
    start_us = int(data_start.value // 1000)
    n = pf.metadata.num_rows
    dtypes = {"day": np.int16, "cid": np.int32, "article_id": np.int32, "price": np.float32,
              "sales_channel_id": np.int8}
    full = {c: np.empty(n, dtype=dt) for c, dt in dtypes.items()}
    art_ids = np.sort(pq.read_table(os.path.join(DATA_DIR, "articles.parquet"), columns=["article_id"])
                      ["article_id"].to_numpy())
    aidx = np.empty(n, dtype=np.int32)      # position of each row's article in art_ids
    o = 0
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=cols)
        k = rg.num_rows
        day = pc.divide(pc.subtract(pc.cast(rg["t_dat"], pa.int64()), start_us), 86_400_000_000)
        full["day"][o:o + k] = pc.cast(day, pa.int16()).to_numpy()
        for c in cols[1:]:
            full[c][o:o + k] = rg[c].to_numpy()
        aidx[o:o + k] = np.searchsorted(art_ids, full["article_id"][o:o + k])
        o += k
        del rg, day
    assert o == n
    gc.collect()
    data_end = data_start + pd.Timedelta(days=int(full["day"].max()))

    fd = np.full(len(art_ids), np.iinfo(np.int16).max, dtype=np.int16)
    np.minimum.at(fd, aidx, full["day"])
    sold = fd < np.iinfo(np.int16).max
    first_day = pd.Series(fd[sold], index=art_ids[sold].astype("int32"))
    first_sale = data_start + pd.to_timedelta(first_day.astype("int64"), unit="D")

    elig = first_sale[(first_sale >= data_start + pd.Timedelta(days=CENSOR_DAYS)) &
                      (first_sale <= data_end - pd.Timedelta(days=HORIZON))].sort_index()
    if mode == "val":
        test_lo, test_hi = elig.quantile(0.8), None
    else:
        test_lo, test_hi = elig.quantile(0.6), elig.quantile(0.8)
    test_mask = elig >= test_lo
    if test_hi is not None:
        test_mask &= elig < test_hi
    test_ids = elig[test_mask].index
    train_ids = elig[elig < test_lo - pd.Timedelta(days=HORIZON)].index
    test_start_day = float((test_lo - data_start) / pd.Timedelta(days=1))
    cut_day = int(np.ceil(test_start_day))     # tx holds days < cut_day; test articles all launch on or after it

    def art_mask(index):
        m = np.zeros(len(art_ids), dtype=bool)
        m[np.searchsorted(art_ids, index.values)] = True
        return m

    age = full["day"] - fd[aidx]            # int16 days since the row's article first sold

    # test articles: their own rows up to age HORIZON-1 (kept private; only age < W is ever handed out)
    is_test = art_mask(test_ids)[aidx] & (age < HORIZON)
    tt = pd.DataFrame({c: v[is_test] for c, v in full.items()})
    tt["age"] = age[is_test]
    del is_test
    y_test = compute_target(tt[tt["age"] >= TARGET_FROM]).reindex(test_ids).fillna(0).astype("float64")
    test_rows = tt[tt["age"] < max(WINDOWS)].reset_index(drop=True)
    del tt

    in_tr = art_mask(train_ids)[aidx] & (age >= TARGET_FROM) & (age < HORIZON)
    tr_rows = pd.DataFrame({c: v[in_tr] for c, v in full.items()})
    tr_rows["age"] = age[in_tr]
    y_train = compute_target(tr_rows).reindex(train_ids).fillna(0).astype("float64")
    del in_tr, age, aidx, tr_rows

    keep = full["day"] < cut_day
    tx = pd.DataFrame({"day": full.pop("day")[keep]})
    for c in cols[1:]:
        tx[c] = full.pop(c)[keep]
    del full, keep
    gc.collect()
    assert not tx["article_id"].isin(test_ids).any()

    seen = first_day[first_day < cut_day]
    launches = pd.DataFrame({"article_id": seen.index.astype("int32"), "first_day": seen.values})
    train = pd.DataFrame({"first_day": first_day.loc[train_ids].values, "y": y_train.values},
                         index=pd.Index(train_ids, name="article_id"))
    test = pd.DataFrame({"first_day": first_day.loc[test_ids].values}, index=pd.Index(test_ids, name="article_id"))

    articles = pd.read_parquet(os.path.join(DATA_DIR, "articles.parquet")).set_index("article_id")
    ct = pq.read_table(os.path.join(DATA_DIR, "customers.parquet"),
                       read_dictionary=["club_member_status", "fashion_news_frequency", "postal_code"])
    customers = pd.DataFrame({"cid": ct["cid"].to_numpy()})
    for c in ["FN", "Active", "age"]:
        customers[c] = ct[c].to_numpy(zero_copy_only=False).astype("float32")
    for c in ["club_member_status", "fashion_news_frequency"]:
        customers[c] = ct[c].to_pandas()
    customers["postal_code"] = ct["postal_code"].combine_chunks().indices.to_numpy(zero_copy_only=False).astype("int32")
    del ct
    customers = customers.set_index("cid")

    grp = winner_groups(articles).reindex(test_ids)
    _STATE.update(groups=grp, scored=(grp.map(grp.value_counts()) >= MIN_GROUP_TEST).values,
                  pgroups=product_groups(articles).reindex(test_ids), y_test=y_test, test_ids=test_ids, test_rows=test_rows, train=train, articles=articles,
                  mode=mode, test_lo=test_lo, test_hi=test_hi)
    return Split(mode, data_start, test_start_day, tx, launches, train, test, articles, customers, test_rows)


def _evaluate(pred, y, top=TOP):
    pred = np.asarray(pred, dtype="float64")
    k = max(1, int(len(y) * top))
    true_top = set(y.sort_values(ascending=False).index[:k])
    pred_top = pd.Series(pred, index=y.index).sort_values(ascending=False).index[:k]
    caught = len(true_top.intersection(pred_top)) / k
    captured = y.loc[pred_top].sum() / max(1.0, y.loc[list(true_top)].sum())
    rho = spearmanr(pred, y.values).correlation
    return {"rank_corr": float(rho), "winners_caught": float(caught), "units_captured": float(captured)}


def _evaluate_wg(pred, y, groups, top=TOP):
    """Within-group version: top 10% per group, pooled. units_captured = sum over groups of future units in the
    predicted top 10% / sum over groups of future units in the true top 10%. winners_caught = caught / winners,
    pooled. rank_corr = article-weighted mean of the per-group Spearman correlations."""
    pred = pd.Series(np.asarray(pred, dtype="float64"), index=y.index)
    cap_num = cap_den = caught = n_win = rho_sum = 0.0
    for _, idx in y.groupby(groups.values).groups.items():
        yg, pg = y.loc[idx], pred.loc[idx]
        k = max(1, int(len(yg) * top))
        true_top = yg.sort_values(ascending=False).index[:k]
        pred_top = pg.sort_values(ascending=False).index[:k]
        cap_num += yg.loc[pred_top].sum()
        cap_den += yg.loc[true_top].sum()
        caught += len(set(true_top).intersection(pred_top))
        n_win += k
        r = spearmanr(pg.values, yg.values).correlation
        rho_sum += (0.0 if np.isnan(r) else r) * len(yg)
    return {"rank_corr": float(rho_sum / len(y)), "winners_caught": float(caught / n_win),
            "units_captured": float(cap_num / max(1.0, cap_den))}


def _as_pred(p, ids):
    if isinstance(p, pd.Series):
        p = p.reindex(ids)
        if p.isna().any():
            raise ValueError("prediction is missing test articles")
        return p.values
    p = np.asarray(p, dtype="float64")
    if p.shape != (len(ids),):
        raise ValueError(f"prediction must have one value per test article ({len(ids)}), got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("prediction has NaN or inf")
    return p


def report(preds):
    """preds: {0: pred, 1: pred, 2: pred, 3: pred}. Each is a pd.Series indexed by article_id, or an array in the
    order of split.test.index. Key 0 is the attributes-only (pre-launch) model. Higher = more likely a winner.
    Primary metrics are within department (scored departments only); aa_* lines repeat W=1..3 on the all-assortment
    basis, pg_* lines on the product-group basis (both earlier phases)."""
    y, ids, grp, sc = _STATE["y_test"], _STATE["test_ids"], _STATE["groups"], _STATE["scored"]
    rows = _STATE["test_rows"]
    P = {W: _as_pred(preds[W], ids) for W in preds}
    ys, gs = y[sc], grp[sc]

    def wg(p):   # within-department, scored departments only
        return _evaluate_wg(np.asarray(p)[sc], ys, gs)

    out = {W: wg(P[W]) for W in WINDOWS}
    score = float(np.mean([out[W]["units_captured"] for W in WINDOWS]))
    w0 = wg(P[0]) if 0 in P else None
    aa = {W: _evaluate(P[W], y) for W in WINDOWS}
    pg = {W: _evaluate_wg(P[W], y, _STATE["pgroups"]) for W in P}
    # fixed references: naive early units, and the department prior (train mean of log1p(y) per department)
    naive = {}
    for W in WINDOWS:
        u = rows[rows["age"] < W].groupby("article_id").size().reindex(ids).fillna(0)
        naive[W] = wg(u.values)
    tr, art = _STATE["train"], _STATE["articles"]
    dep = art["department_no"]
    dm = np.log1p(tr["y"]).groupby(dep.reindex(tr.index).values).mean()
    prior = dep.reindex(ids).map(dm).fillna(dm.mean()).values
    dept = wg(prior)

    def line(name, r):
        print(f"{name + ':':<18}units_captured {r['units_captured']:.4f}  winners_caught {r['winners_caught']:.4f}"
              f"  rank_corr {r['rank_corr']:.4f}")

    print("---")
    print(f"score:            {score:.6f}")
    for W in WINDOWS:
        line(f"w{W}", out[W])
    if w0:
        line("w0_attrs_only", w0)
    for W in WINDOWS:
        line(f"ref_naive_w{W}", naive[W])
    line("ref_dept_prior", dept)
    for W in WINDOWS:
        line(f"aa_w{W}", aa[W])
    for W in sorted(pg):
        line(f"pg_w{W}", pg[W])
    print(f"winner_groups:    {gs.nunique()} scored departments (>= {MIN_GROUP_TEST} test articles), "
          f"{int(sc.sum())} of {len(ids)} test articles scored")
    print(f"wall_seconds:     {time.time() - _T0:.1f}")
    print(f"peak_rss_gb:      {max(_PEAK[0], _rss_gb()):.2f}")
    print(f"n_train:          {len(tr)}")
    print(f"n_test:           {len(ids)}")
    hi = _STATE['test_hi']
    print(f"test_window:      {_STATE['test_lo']} .. {hi if hi is not None else 'end'}")
    print(f"mode:             {_STATE['mode']}")
    print(f"seed:             {SEED}")
    sys.stdout.flush()
    return score
