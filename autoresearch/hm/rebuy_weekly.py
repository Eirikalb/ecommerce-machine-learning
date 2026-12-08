"""How predictable is the number of customers who buy again in a given week? (H&M data, weeks starting Wednesday)

Two views of the same question, scored week by week from 6 Nov 2019 to 16 Sep 2020 (the week of 26 Aug 2020 is the
recommender's held-back week and is left out of the scores):

  1. The count. Returning buyers in week W (customers with a purchase before W who buy in W), forecast at the start
     of W by: last week's count; the mean of the six weeks before; last week's count times last year's change from
     the same week to the next; and the sum of the customer model's probabilities, raw and with last year's seasonal
     change applied.
  2. The customer. A LightGBM model gives each previous customer a probability of buying in W, from their purchase
     history up to W (recency, frequency in several windows, spend, tenure, regularity, channel, whether they bought
     in the same week last year, age and membership fields). It is retrained every week on the six weeks before W
     (a 20% sample of customers), so it never sees W.

Aggregates only. Writes autoresearch/hm/rebuy_weekly_out/ (weekly.tsv, scores.tsv, summary.txt, chart.svg/png).
Usage: autoresearch/hm/locked.py <log> autoresearch/hm/rebuy_weekly.py
"""
import os
import time

import numpy as np
import pandas as pd

D = os.path.expanduser("~/.cache/hm")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rebuy_weekly_out")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
ORIGIN = pd.Timestamp("2018-09-20")
LAST_WEEK = pd.Timestamp("2020-09-16")
HELD_BACK = pd.Timestamp("2020-08-26")
EVAL_FROM = pd.Timestamp("2019-11-06")
NTRAIN = 6
THREADS = 8


def log(s):
    print(f"{s}  ({time.time() - T0:.0f}s)", flush=True)


def day(ts):
    return int((ts - ORIGIN).days)


# ---------------------------------------------------------------- data: one row per customer and purchase day
tx = pd.read_parquet(os.path.join(D, "transactions.parquet"), columns=["t_dat", "cid", "price", "sales_channel_id"])
tx["d"] = (tx["t_dat"] - ORIGIN).dt.days.astype(np.int16)
tx["on"] = (tx["sales_channel_id"] == 2).astype(np.float32)
daily = tx.groupby(["cid", "d"], sort=True).agg(n=("price", "size"), s=("price", "sum"), on=("on", "sum")).reset_index()
del tx
cid_a = daily["cid"].to_numpy().astype(np.int64)
d_a = daily["d"].to_numpy().astype(np.int32)
n_a = daily["n"].to_numpy().astype(np.float32)
s_a = daily["s"].to_numpy().astype(np.float32)
on_a = daily["on"].to_numpy().astype(np.float32)
del daily
N = int(cid_a.max()) + 1
first_all = np.full(N, 10 ** 6, dtype=np.int32)
np.minimum.at(first_all, cid_a, d_a)
log(f"{len(d_a):,} customer-days, {N:,} customers")

cus = pd.read_parquet(os.path.join(D, "customers.parquet")).set_index("cid").reindex(np.arange(N))
static = pd.DataFrame({
    "age": cus["age"].to_numpy(np.float32),
    "club": pd.Series(cus["club_member_status"]).map({"ACTIVE": 2, "PRE-CREATE": 1, "LEFT CLUB": 0}).to_numpy(np.float32),
    "news": pd.Series(cus["fashion_news_frequency"]).map({"Regularly": 2, "Monthly": 1, "NONE": 0, "None": 0}).to_numpy(np.float32),
    "fn": cus["FN"].fillna(0).to_numpy(np.float32),
    "active": cus["Active"].fillna(0).to_numpy(np.float32),
})
del cus

# ---------------------------------------------------------------- weekly series, every full week
weeks = pd.date_range(ORIGIN + pd.Timedelta(days=6), LAST_WEEK, freq="7D")       # Wednesdays from 2018-09-26
rows = []
for w in weeks:
    c = day(w)
    m = (d_a >= c) & (d_a < c + 7)
    buyers = np.unique(cid_a[m])
    ret = buyers[first_all[buyers] < c]
    rows.append((w, len(buyers), len(ret), len(buyers) - len(ret), int((first_all < c).sum())))
weekly = pd.DataFrame(rows, columns=["week", "buyers", "returning", "new", "previous_customers"]).set_index("week")
weekly["rate"] = weekly["returning"] / weekly["previous_customers"]
weekly.to_csv(os.path.join(OUT, "weekly.tsv"), sep="\t")
log(f"weekly series: {len(weekly)} weeks")


# ---------------------------------------------------------------- customer features at a cutoff
def features(w):
    c = day(w)
    pre = d_a < c
    ci, di, ni, si, oi = cid_a[pre], d_a[pre], n_a[pre], s_a[pre], on_a[pre]
    pop = np.flatnonzero(first_all < c)
    last = np.full(N, -1, dtype=np.int32)
    np.maximum.at(last, ci, di)
    f = {"rec": c - last, "tenure": c - first_all, "days_all": np.bincount(ci, minlength=N)}
    for wd in (7, 28, 91, 365):
        m = di >= c - wd
        f[f"days{wd}"] = np.bincount(ci[m], minlength=N)
        f[f"items{wd}"] = np.bincount(ci[m], weights=ni[m], minlength=N)
        if wd in (91, 365):
            f[f"spend{wd}"] = np.bincount(ci[m], weights=si[m], minlength=N)
    m = di >= c - 365
    f["online365"] = np.bincount(ci[m], weights=oi[m], minlength=N) / np.maximum(f["items365"], 1)
    first365 = np.full(N, 10 ** 6, dtype=np.int32)
    np.minimum.at(first365, ci[m], di[m])
    f["gap365"] = np.where(f["days365"] >= 2, (last - first365) / np.maximum(f["days365"] - 1, 1), np.nan)
    f["rec_over_gap"] = f["rec"] / f["gap365"]
    wk = np.unique(ci[m] * 64 + (c - 1 - di[m]) // 7)
    f["weeks52"] = np.bincount(wk // 64, minlength=N)
    ly = (di >= c - 364) & (di < c - 357)
    f["same_week_ly"] = np.bincount(ci[ly], minlength=N)
    ly2 = (di >= c - 371) & (di < c - 350)
    f["around_week_ly"] = np.bincount(ci[ly2], minlength=N)
    X = pd.DataFrame({k: np.asarray(v, dtype=np.float32)[pop] for k, v in f.items()})
    for k in static.columns:
        X[k] = static[k].to_numpy()[pop]
    lab = (d_a >= c) & (d_a < c + 7)
    y = np.isin(pop, cid_a[lab]).astype(np.int8)
    return pop, X, y


def fit(frames):
    import lightgbm as lgb
    X = pd.concat([f[0] for f in frames], ignore_index=True)
    y = np.concatenate([f[1] for f in frames])
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, num_threads=THREADS, verbose=-1, seed=1)
    m.fit(X, y)
    return m


def auc_ap(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return roc_auc_score(y, p), average_precision_score(y, p)


# ---------------------------------------------------------------- week by week
eval_weeks = [w for w in weeks if w >= EVAL_FROM]
need = sorted({w - pd.Timedelta(days=7 * k) for w in eval_weeks for k in range(1, NTRAIN + 1)} | set(eval_weeks))
train_cache = {}
res = []
rng = np.random.default_rng(0)
importance = None
for w in need:
    pop, X, y = features(w)
    keep = ((pop * 2654435761) % 1000) < 200
    train_cache[w] = (X[keep].reset_index(drop=True), y[keep])
    if w not in eval_weeks:
        continue
    tw = [w - pd.Timedelta(days=7 * k) for k in range(1, NTRAIN + 1)]
    model = fit([train_cache[t] for t in tw])
    p = model.predict_proba(X)[:, 1]
    if importance is None:
        importance = pd.Series(model.booster_.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    auc, ap = auc_ap(y, p)
    top = np.argsort(-p)[: len(p) // 10]
    rec_only = auc_ap(y, -X["rec"].to_numpy())
    res.append({"week": w, "actual": int(y.sum()), "customers": len(y), "sum_p": float(p.sum()), "auc": auc, "ap": ap,
                "auc_recency": rec_only[0], "ap_recency": rec_only[1], "top10_share": y[top].sum() / y.sum(),
                "top10_rate": y[top].mean(), "top1pct_rate": y[np.argsort(-p)[: len(p) // 100]].mean()})
    log(f"{w.date()}: actual {y.sum():,}  sum p {p.sum():,.0f}  AUC {auc:.3f}  AP {ap:.3f}")
    for t in [t for t in train_cache if t < w - pd.Timedelta(days=7 * NTRAIN)]:
        del train_cache[t]

S = pd.DataFrame(res).set_index("week")
A = weekly["returning"]
R = weekly["rate"]
lag = lambda s, k: s.shift(k)   # noqa: E731  weekly index, k weeks earlier
S["naive"] = lag(A, 1).reindex(S.index)
S["mean6"] = sum(lag(A, k) for k in range(1, NTRAIN + 1)).reindex(S.index) / NTRAIN
S["seasonal_naive"] = (lag(A, 1) * lag(A, 52) / lag(A, 53)).reindex(S.index)
ly_ratio = (lag(R, 52) / (sum(lag(R, 52 + k) for k in range(1, NTRAIN + 1)) / NTRAIN)).reindex(S.index)
S["ly_ratio"] = ly_ratio
S["mean6_seasonal"] = S["mean6"] * ly_ratio
S["model"] = S["sum_p"]
S["model_seasonal"] = S["sum_p"] * ly_ratio
S.to_csv(os.path.join(OUT, "scores.tsv"), sep="\t")

# ---------------------------------------------------------------- summary
sc = S[S.index != HELD_BACK]
methods = [("naive", "Last week's count"), ("mean6", "Mean of the six weeks before"),
           ("seasonal_naive", "Last week x last year's change to this week"),
           ("mean6_seasonal", "Six-week mean x last year's seasonal ratio"),
           ("model", "Sum of customer probabilities"),
           ("model_seasonal", "Sum of customer probabilities x last year's seasonal ratio")]
lines = [f"Returning buyers per week, scored on {len(sc)} weeks from {sc.index[0].date()} to {sc.index[-1].date()} "
         f"(held-back week {HELD_BACK.date()} left out)",
         f"  actual: median {sc['actual'].median():,.0f} a week (range {sc['actual'].min():,} to {sc['actual'].max():,}); "
         f"median share of previous customers {(sc['actual'] / sc['customers']).median():.3%}",
         f"  week-to-week change in the actual count: median {np.median(np.abs(A.pct_change().reindex(sc.index))):.1%}",
         "", "  forecast of the count                                          median APE   mean APE   worst week",
         ]
for k, name in methods:
    ape = (sc[k] / sc["actual"] - 1).abs()
    lines.append(f"  {name:<62} {ape.median():>8.1%} {ape.mean():>10.1%}   {ape.max():.0%} ({ape.idxmax().date()})")
lines += ["", "  customer level (median over weeks)",
          f"    AUC {sc['auc'].median():.3f} (recency alone {sc['auc_recency'].median():.3f}); average precision "
          f"{sc['ap'].median():.3f} (recency alone {sc['ap_recency'].median():.3f}); base rate "
          f"{(sc['actual'] / sc['customers']).median():.3%}",
          f"    the top 10% of customers by probability hold {sc['top10_share'].median():.1%} of the week's returning buyers; "
          f"{sc['top10_rate'].median():.1%} of them buy, and {sc['top1pct_rate'].median():.1%} of the top 1%",
          "", "  largest misses of the best count forecast (model x seasonal ratio):"]
e = (sc["model_seasonal"] / sc["actual"] - 1)
for w in e.abs().sort_values(ascending=False).index[:8]:
    lines.append(f"    {w.date()}: actual {sc.at[w, 'actual']:,}, forecast {sc.at[w, 'model_seasonal']:,.0f} ({e[w]:+.0%}); "
                 f"raw model {sc.at[w, 'model'] / sc.at[w, 'actual'] - 1:+.0%}")
lines += ["", "  feature importance (gain, first model):"] + \
         [f"    {k:<16} {v / importance.sum():.3f}" for k, v in importance.head(12).items()]
txt = "\n".join(lines)
print(txt)
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write(txt + "\n")

# ---------------------------------------------------------------- chart (drawn from the saved TSVs)
import subprocess, sys  # noqa: E401,E402
subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rebuy_weekly_chart.py")],
               check=True)
log("done")
