"""Fixed harness for the H&M churn and short-term customer value loop (the agent never edits this file).

Task, at each cutoff date T (rolling windows):
  population : customers with >= 1 purchase in the LOOKBACK = 180 days before T
  churn      : no purchase in the HORIZON = 56 days from T (days T .. T+55)
  value      : spend in those 56 days

Windows: cutoffs every 56 days ending at 2020-07-28 (the last T that leaves 56 days of outcome). The first three
cutoffs are training-only; the last six are test windows. Each test window's model may train only on cutoffs t with
t + HORIZON <= T (their outcome ended before T), and its features may only use transactions before T.

Primary score: the mean over test windows of churn average precision (PR-AUC).
Also: ROC-AUC, top-decile lift, value Spearman (predicted vs actual 56-day spend), and worth_saving (below).

worth_saving ("who is worth saving"): the valuable segment is the top 20% of the population by spend in the 180 days
before T (fixed, model independent). Lost value of a customer = churn x their trailing-180-day spend x 56/180, i.e.
the spend that would have come in a normal 56 days and did not. The model's targeting score ranks the valuable
segment; worth_saving = the share of the segment's lost value held by its top 10% by that score (random = 0.10).

The agent edits churn_train.py, which must define fit_predict(ctx) -> dict with
  "p_churn": array aligned with ctx.test_ids (higher = more likely to churn)          [required]
  "value"  : predicted 56-day spend, aligned with ctx.test_ids                         [required]
  "target" : retention targeting score (default p_churn), used only for worth_saving   [optional]

Usage:
  python churn_prepare.py screen|full --bet C1 --desc "..." [--status keep|discard|base] [--no-log] [--ci]
  python churn_prepare.py baselines screen|full          (logs the recency and RFM rows)
  python churn_prepare.py selftest                       (leakage and reproducibility checks)
Env: CHURN_SEED (default 0) is passed as ctx.seed.
"""
import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/.cache/hm")
CACHE = os.path.join(HERE, ".cache")

DATA_START = np.datetime64("2018-09-20")
LOOKBACK = 180
HORIZON = 56
CUTOFF_DATES = ["2019-05-07", "2019-07-02", "2019-08-27",                     # training only
                "2019-10-22", "2019-12-17", "2020-02-11", "2020-04-07", "2020-06-02", "2020-07-28"]
TEST_DATES = CUTOFF_DATES[3:]
PHASE = {"2019-10-22": "pre-covid", "2019-12-17": "pre-covid (Xmas, Jan sale)",
         "2020-02-11": "covid onset (outcome spans Mar lockdowns)", "2020-04-07": "covid lockdown",
         "2020-06-02": "covid reopening", "2020-07-28": "covid summer"}
SCREEN_DATES = ["2019-12-17", "2020-06-02"]
SCREEN_FRAC = 10                      # screen keeps customers with _hash(cid) % 10 == 0
VALUABLE_SHARE = 0.20
TARGET_SHARE = 0.10
MEM_HARD_GB = 3.5
NUM_THREADS = 3
TIME_BUDGET = {"screen": 150, "full": 900}
SEED = int(os.environ.get("CHURN_SEED", "0"))

RESULTS = os.path.join(HERE, "results.tsv")
WINDOWS_TSV = os.path.join(HERE, "results_windows.tsv")
CI_TSV = os.path.join(HERE, "results_ci.tsv")
HEADER = ["commit", "score", "roc_auc", "top_decile_lift", "value_spearman", "peak_rss_gb", "wall_s", "status",
          "description", "mode", "bet"]
WHEADER = ["commit", "mode", "bet", "seed", "window", "phase", "n", "churn_rate", "ap", "roc_auc", "top_decile_lift",
           "value_spearman", "worth_saving", "ap_recency", "ap_rfm"]


def day(d):
    return int((np.datetime64(d) - DATA_START).astype(int))


def date(dy):
    return str(DATA_START + np.timedelta64(int(dy), "D"))


# ----------------------------------------------------------------------------------------------------------------
# watchdog

_PEAK = [0.0]
_T0 = [time.time()]


def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9       # bytes on macOS


def _watchdog(limit_s):
    def run():
        while True:
            _PEAK[0] = max(_PEAK[0], _rss_gb())
            if _PEAK[0] > MEM_HARD_GB:
                print(f"BUDGET_KILL: memory {_PEAK[0]:.2f} GB > {MEM_HARD_GB}", flush=True)
                os._exit(3)
            if time.time() - _T0[0] > limit_s:
                print(f"BUDGET_KILL: time {time.time() - _T0[0]:.0f}s > {limit_s:.0f}s", flush=True)
                os._exit(3)
            time.sleep(0.5)
    threading.Thread(target=run, daemon=True).start()


# ----------------------------------------------------------------------------------------------------------------
# data

def _hash(cid):
    return ((cid.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32)) >> np.uint64(7)


class Tx:
    """Columnar transactions sorted by day. Arrays: day int16, cid int32, art int32, price float32, ch int8."""
    COLS = ("day", "cid", "art", "price", "ch")

    def __init__(self, **cols):
        for k in self.COLS:
            setattr(self, k, cols[k])

    def __len__(self):
        return len(self.day)

    def head_before(self, T):
        """A Tx view of rows with day < T (the arrays are read-only views)."""
        i = int(np.searchsorted(self.day, T, side="left"))
        return Tx(**{k: getattr(self, k)[:i] for k in self.COLS})

    def between(self, lo, hi):
        """Rows with lo <= day < hi."""
        a, b = np.searchsorted(self.day, [lo, hi], side="left")
        return Tx(**{k: getattr(self, k)[a:b] for k in self.COLS})

    def frame(self):
        return pd.DataFrame({k: getattr(self, k) for k in self.COLS})


def _load(mode):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"tx_{mode}.npz")
    if not os.path.exists(path):
        import pyarrow.parquet as pq
        t = pq.read_table(os.path.join(DATA, "transactions.parquet"))
        d = t.column("t_dat").to_numpy().astype("datetime64[D]")
        cols = {"day": (d - DATA_START).astype(np.int16)}
        del d
        cols["cid"] = t.column("cid").to_numpy().astype(np.int32)
        cols["art"] = t.column("article_id").to_numpy().astype(np.int32)
        cols["price"] = t.column("price").to_numpy().astype(np.float32)
        cols["ch"] = t.column("sales_channel_id").to_numpy().astype(np.int8)
        del t
        assert np.all(np.diff(cols["day"]) >= 0)
        if mode == "screen":
            keep = _hash(cols["cid"]) % SCREEN_FRAC == 0
            cols = {k: v[keep] for k, v in cols.items()}
        np.savez(path, **cols)
    z = np.load(path)
    cols = {k: z[k] for k in Tx.COLS}
    for v in cols.values():
        v.setflags(write=False)
    return Tx(**cols)


def _customers(mode):
    c = pd.read_parquet(os.path.join(DATA, "customers.parquet"),
                        columns=["cid", "FN", "Active", "club_member_status", "fashion_news_frequency", "age",
                                 "postal_code"])
    if mode == "screen":
        c = c[(_hash(c.cid.values) % SCREEN_FRAC == 0)]
    for k in ("club_member_status", "fashion_news_frequency", "postal_code"):
        c[k] = c[k].astype("category")
    return c.reset_index(drop=True)


def _articles():
    return pd.read_parquet(os.path.join(DATA, "articles.parquet"))


# ----------------------------------------------------------------------------------------------------------------
# population and labels

def population(tx, t):
    """Sorted int32 cids with >= 1 purchase in [t - LOOKBACK, t)."""
    return np.unique(tx.between(t - LOOKBACK, t).cid).astype(np.int32)


def _outcome(tx, t, ids):
    w = tx.between(t, t + HORIZON)
    n = int(max(ids.max(), w.cid.max() if len(w) else 0)) + 1
    spend = np.bincount(w.cid, weights=w.price, minlength=n)[ids]
    cnt = np.bincount(w.cid, minlength=n)[ids]
    return (cnt == 0).astype(np.int8), spend.astype(np.float32)


def trailing_spend(tx, t, ids, days=LOOKBACK):
    w = tx.between(t - days, t)
    n = int(max(ids.max(), w.cid.max())) + 1
    return np.bincount(w.cid, weights=w.price, minlength=n)[ids].astype(np.float32)


class Ctx:
    """What churn_train.fit_predict sees for one test window. Everything here is known at time T."""

    def __init__(self, tx_full, T, mode, customers, articles):
        self.T = T
        self.T_date = date(T)
        self.mode = mode
        self.seed = SEED
        self.num_threads = NUM_THREADS
        self.tx = tx_full.head_before(T)                 # only rows with day < T
        self.test_ids = population(self.tx, T)
        self.train_cutoffs = [day(d) for d in CUTOFF_DATES if day(d) + HORIZON <= T]
        self.customers = customers
        self.articles = articles

    def population(self, t):
        assert t <= self.T
        return population(self.tx, t)

    def labels(self, t, ids):
        """(churn int8, spend float32) at cutoff t for ids; only for t whose outcome ended before T."""
        assert t + HORIZON <= self.T, "outcome window of t reaches past T"
        assert t - LOOKBACK >= 0
        return _outcome(self.tx, t, ids)


# ----------------------------------------------------------------------------------------------------------------
# metrics

def _ap_setup(y, s):
    order = np.argsort(-s, kind="mergesort")
    ss = s[order]
    ends = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1]
    return order, ends


def average_precision(y, s, w=None, setup=None):
    """sklearn-equivalent AP with tied scores grouped; optional case weights (for the Poisson bootstrap)."""
    order, ends = setup if setup is not None else _ap_setup(y, s)
    ys = y[order].astype(np.float64)
    if w is None:
        tp = np.cumsum(ys)[ends]
        fp = (ends + 1) - tp
    else:
        ws = w[order]
        tp = np.cumsum(ws * ys)[ends]
        fp = np.cumsum(ws * (1 - ys))[ends]
    den = tp + fp
    prec = np.divide(tp, den, out=np.ones_like(tp), where=den > 0)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def roc_auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s)
    npos = y.sum()
    nneg = len(y) - npos
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def top_decile_lift(y, s):
    k = int(np.ceil(TARGET_SHARE * len(y)))
    top = np.argsort(-s, kind="mergesort")[:k]
    return float(y[top].mean() / y.mean())


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def worth_saving(y, trail, target):
    k_val = int(np.ceil(VALUABLE_SHARE * len(y)))
    val = np.argsort(-trail, kind="mergesort")[:k_val]
    lost = y[val] * trail[val] * (HORIZON / LOOKBACK)
    k = int(np.ceil(TARGET_SHARE * len(val)))
    flag = np.argsort(-target[val], kind="mergesort")[:k]
    return float(lost[flag].sum() / lost.sum())


def score_window(y, spend, trail, p, value, target):
    return {"n": int(len(y)), "churn_rate": float(y.mean()), "ap": average_precision(y, p),
            "roc_auc": roc_auc(y, p), "top_decile_lift": top_decile_lift(y, p),
            "value_spearman": spearman(value, spend), "worth_saving": worth_saving(y, trail, target)}


def bootstrap(y, scores, B=200, seed=0):
    """Poisson bootstrap over customers: 95% intervals of AP for each score and of AP(model) - AP(each other)."""
    rng = np.random.default_rng(seed)
    setups = {k: _ap_setup(y, s) for k, s in scores.items()}
    draws = {k: [] for k in scores}
    for _ in range(B):
        w = rng.poisson(1.0, len(y)).astype(np.float64)
        for k, s in scores.items():
            draws[k].append(average_precision(y, s, w, setups[k]))
    out = {}
    for k, v in draws.items():
        v = np.array(v)
        out[k] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        if k != "model":
            d = np.array(draws["model"]) - v
            out[f"model-{k}"] = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
    return out


# ----------------------------------------------------------------------------------------------------------------
# baselines (fixed)

def rfm_features(tx, t, ids):
    """R = days since last purchase, F = distinct purchase days, M = spend, all over [t - LOOKBACK, t)."""
    w = tx.between(t - LOOKBACK, t)
    n = int(max(ids.max(), w.cid.max())) + 1
    last = np.full(n, -1, np.int32)
    np.maximum.at(last, w.cid, w.day.astype(np.int32))
    key = np.unique(w.cid.astype(np.int64) * 1024 + w.day.astype(np.int64))
    F = np.bincount((key // 1024).astype(np.int64), minlength=n)
    M = np.bincount(w.cid, weights=w.price, minlength=n)
    R = (t - last[ids]).astype(np.float32)
    return R, F[ids].astype(np.float32), M[ids].astype(np.float32)


def recency_baseline(ctx):
    R, _, _ = rfm_features(ctx.tx, ctx.T, ctx.test_ids)
    return {"p_churn": R, "value": -R}


def rfm_baseline(ctx, per_cutoff=200_000):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)

    def X(t, ids):
        R, F, M = rfm_features(ctx.tx, t, ids)
        return np.column_stack([np.log1p(R), np.log1p(F), np.log1p(M * 100)])
    Xs, ys, vs = [], [], []
    for t in ctx.train_cutoffs:
        ids = ctx.population(t)
        if len(ids) > per_cutoff:
            ids = np.sort(rng.choice(ids, per_cutoff, replace=False))
        c, s = ctx.labels(t, ids)
        Xs.append(X(t, ids)); ys.append(c); vs.append(np.log1p(s * 100))
    Xtr = np.vstack(Xs)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=1.0, max_iter=200).fit(sc.transform(Xtr), np.concatenate(ys))
    reg = Ridge(alpha=1.0).fit(sc.transform(Xtr), np.concatenate(vs))
    Xte = sc.transform(X(ctx.T, ctx.test_ids))
    return {"p_churn": clf.predict_proba(Xte)[:, 1], "value": reg.predict(Xte)}


# ----------------------------------------------------------------------------------------------------------------
# driver

def _commit():
    return subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True,
                          cwd=HERE).stdout.strip()


def _check(out, n):
    for k in ("p_churn", "value"):
        assert k in out, f"fit_predict must return {k}"
        a = np.asarray(out[k], dtype=np.float64)
        assert a.shape == (n,), f"{k} has shape {a.shape}, expected ({n},)"
        assert np.all(np.isfinite(a)), f"{k} has non-finite values"
        out[k] = a
    out["target"] = np.asarray(out.get("target", out["p_churn"]), dtype=np.float64)
    assert out["target"].shape == (n,)
    return out


def evaluate(mode, fit_predict, with_baselines=True, ci=False, log_every=True):
    tx = _load(mode)
    customers, articles = _customers(mode), _articles()
    dates = SCREEN_DATES if mode == "screen" else TEST_DATES
    res = []
    for d in dates:
        T = day(d)
        t1 = time.time()
        ctx = Ctx(tx, T, mode, customers, articles)
        out = _check(fit_predict(ctx), len(ctx.test_ids))
        y, spend = _outcome(tx, T, ctx.test_ids)          # private: the test outcome, from the full data
        trail = trailing_spend(tx, T, ctx.test_ids)
        r = score_window(y, spend, trail, out["p_churn"], out["value"], out["target"])
        r["window"], r["phase"], r["wall_s"] = d, PHASE[d], time.time() - t1
        if with_baselines:
            rec = recency_baseline(ctx)
            rfm = rfm_baseline(ctx)
            r["recency"] = score_window(y, spend, trail, rec["p_churn"], rec["value"], rec["p_churn"])
            r["rfm"] = score_window(y, spend, trail, rfm["p_churn"], rfm["value"], rfm["p_churn"])
            r["ap_recency"], r["ap_rfm"] = r["recency"]["ap"], r["rfm"]["ap"]
            if ci:
                r["ci"] = bootstrap(y, {"model": out["p_churn"], "recency": rec["p_churn"], "rfm": rfm["p_churn"]})
        res.append(r)
        if log_every:
            extra = (f"  | recency ap {r['ap_recency']:.4f}  rfm ap {r['ap_rfm']:.4f}  d_rec {r['ap'] - r['ap_recency']:+.4f}"
                     if with_baselines else "")
            print(f"  {d} n={r['n']} churn={r['churn_rate']:.3f}: ap {r['ap']:.4f} auc {r['roc_auc']:.4f} "
                  f"lift {r['top_decile_lift']:.3f} vsp {r['value_spearman']:.4f} ws {r['worth_saving']:.4f}"
                  f"{extra}  {r['wall_s']:.0f}s", flush=True)
        del ctx, out
    return res


def _mean(res, k, sub=None):
    return float(np.mean([(r[sub] if sub else r)[k] for r in res]))


def _log(res, mode, bet, status, desc, sub=None):
    commit = _commit()
    row = [commit, f"{_mean(res, 'ap', sub):.6f}", f"{_mean(res, 'roc_auc', sub):.6f}",
           f"{_mean(res, 'top_decile_lift', sub):.4f}", f"{_mean(res, 'value_spearman', sub):.4f}",
           f"{max(_PEAK[0], _rss_gb()):.2f}", f"{time.time() - _T0[0]:.0f}", status, desc.replace("\t", " "), mode, bet]
    if not os.path.exists(RESULTS):
        open(RESULTS, "w").write("\t".join(HEADER) + "\n")
    open(RESULTS, "a").write("\t".join(row) + "\n")
    if not os.path.exists(WINDOWS_TSV):
        open(WINDOWS_TSV, "w").write("\t".join(WHEADER) + "\n")
    with open(WINDOWS_TSV, "a") as f:
        for r in res:
            v = r[sub] if sub else r
            f.write("\t".join([commit, mode, bet, str(SEED), r["window"], r["phase"], str(v["n"]),
                               f"{v['churn_rate']:.4f}", f"{v['ap']:.6f}", f"{v['roc_auc']:.6f}",
                               f"{v['top_decile_lift']:.4f}", f"{v['value_spearman']:.4f}",
                               f"{v['worth_saving']:.4f}", f"{r.get('ap_recency', float('nan')):.6f}",
                               f"{r.get('ap_rfm', float('nan')):.6f}"]) + "\n")


def _summary(res, mode):
    for name, sub in (("model", None), ("recency", "recency"), ("rfm", "rfm")):
        if sub and sub not in res[0]:
            continue
        print(f"{name + '_' + mode + ':':18s} ap {_mean(res, 'ap', sub):.6f}  auc {_mean(res, 'roc_auc', sub):.4f}  "
              f"lift {_mean(res, 'top_decile_lift', sub):.3f}  vsp {_mean(res, 'value_spearman', sub):.4f}  "
              f"ws {_mean(res, 'worth_saving', sub):.4f}")
    if "recency" in res[0]:
        d = [r["ap"] - r["ap_recency"] for r in res]
        print(f"d_recency:         mean {np.mean(d):+.6f}  windows better {sum(x > 0 for x in d)}/{len(d)}")
    print(f"score: {_mean(res, 'ap'):.6f}")
    print(f"peak_rss_gb: {max(_PEAK[0], _rss_gb()):.2f}")
    print(f"wall_seconds: {time.time() - _T0[0]:.0f}")


def _write_ci(res, mode, bet):
    new = not os.path.exists(CI_TSV)
    with open(CI_TSV, "a") as f:
        if new:
            f.write("commit\tmode\tbet\tseed\twindow\tphase\tseries\tap\tlo\thi\n")
        for r in res:
            for k, (lo, hi) in r["ci"].items():
                ap = {"model": r["ap"], "recency": r["ap_recency"], "rfm": r["ap_rfm"]}.get(k)
                if ap is None:
                    ap = r["ap"] - (r["ap_recency"] if k.endswith("recency") else r["ap_rfm"])
                f.write(f"{_commit()}\t{mode}\t{bet}\t{SEED}\t{r['window']}\t{r['phase']}\t{k}\t{ap:.6f}\t{lo:.6f}\t{hi:.6f}\n")
                print(f"  ci {r['window']} {k:15s} {ap:.4f} [{lo:.4f}, {hi:.4f}]")


def selftest():
    """1) ctx.tx never reaches T; 2) predictions are unchanged when all data from T on is deleted;
    3) labels refuse cutoffs whose outcome reaches past T; 4) baselines reproduce run to run;
    5) the AP implementation matches sklearn (ties included)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    tx = _load("screen")
    cust, art = _customers("screen"), _articles()
    T = day(SCREEN_DATES[1])
    ctx = Ctx(tx, T, "screen", cust, art)
    assert ctx.tx.day.max() < T and len(ctx.tx) < len(tx)
    print("1 ok: ctx.tx max day", date(ctx.tx.day.max()), "< T", date(T))
    cut = tx.head_before(T)
    ctx2 = Ctx(cut, T, "screen", cust, art)
    a, b = rfm_baseline(ctx), rfm_baseline(ctx2)
    assert np.array_equal(a["p_churn"], b["p_churn"]) and np.array_equal(ctx.test_ids, ctx2.test_ids)
    sys.path.insert(0, HERE)
    import churn_train
    m1 = churn_train.fit_predict(ctx)
    m2 = churn_train.fit_predict(ctx2)
    assert np.allclose(m1["p_churn"], m2["p_churn"]) and np.allclose(m1["value"], m2["value"])
    print("2 ok: baseline and churn_train predictions identical with all data from T deleted")
    try:
        ctx.labels(ctx.train_cutoffs[-1] + 1, ctx.test_ids)
        raise SystemExit("3 FAIL: labels allowed a cutoff whose outcome reaches past T")
    except AssertionError:
        print("3 ok: labels() refuses cutoffs with outcome past T; last train cutoff",
              date(ctx.train_cutoffs[-1]), "+ 56 =", date(ctx.train_cutoffs[-1] + HORIZON))
    c = rfm_baseline(Ctx(tx, T, "screen", cust, art))
    assert np.array_equal(a["p_churn"], c["p_churn"]) and np.array_equal(a["value"], c["value"])
    print("4 ok: RFM baseline reproduces exactly")
    y, _ = _outcome(tx, T, ctx.test_ids)
    rec = recency_baseline(ctx)["p_churn"]
    for s in (rec, a["p_churn"]):
        assert abs(average_precision(y, s) - average_precision_score(y, s)) < 1e-9
        assert abs(roc_auc(y, s) - roc_auc_score(y, s)) < 1e-6
    print("5 ok: AP and ROC-AUC match sklearn (recency has heavy ties)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["screen", "full", "baselines", "selftest"])
    ap.add_argument("bmode", nargs="?", default="full")
    ap.add_argument("--bet", default="base")
    ap.add_argument("--desc", default="")
    ap.add_argument("--status", default="")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--ci", action="store_true")
    a = ap.parse_args()
    if a.mode == "selftest":
        _watchdog(600)
        return selftest()
    if a.mode == "baselines":
        _watchdog(TIME_BUDGET[a.bmode] * 2)
        res = evaluate(a.bmode, recency_baseline, with_baselines=True, ci=a.ci)
        _summary(res, a.bmode)
        if not a.no_log:
            _log(res, a.bmode, "recency", "base", "recency rule: days since last purchase", sub="recency")
            _log(res, a.bmode, "rfm", "base", "RFM logistic (log R, F, M) + ridge value", sub="rfm")
        if a.ci:
            _write_ci(res, a.bmode, "baselines")
        return
    _watchdog(TIME_BUDGET[a.mode] * 1.2 * (2 if a.ci else 1))
    sys.path.insert(0, HERE)
    import churn_train
    try:
        res = evaluate(a.mode, churn_train.fit_predict, with_baselines=True, ci=a.ci)
    except Exception as e:                                   # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("CRASH", e)
        if not a.no_log:
            row = [_commit(), "0.000000", "0", "0", "0", f"{_rss_gb():.2f}", f"{time.time() - _T0[0]:.0f}", "crash",
                   a.desc.replace("\t", " "), a.mode, a.bet]
            open(RESULTS, "a").write("\t".join(row) + "\n")
        sys.exit(1)
    _summary(res, a.mode)
    if a.ci:
        _write_ci(res, a.mode, a.bet)
    if not a.no_log:
        _log(res, a.mode, a.bet, a.status or "?", a.desc)


if __name__ == "__main__":
    main()
