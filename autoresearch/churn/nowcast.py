"""C131: a nowcast of the churn level (full H&M). The churn model ranks well but its window-level mean misses by 3.3
points on average (C51) and most at the reopening. A budget needs the level.

r(t) = share of customers active in [t - 180, t) with no purchase in [t, t + 56), at weekly cutoffs (C51's series).
Signals known at T:
  last      r(T - 56), the latest fully observed rate (persistence)
  fresh     share of the active base that bought in the 28 days before T; momentum: active customers in the last 28
            days vs the 28 before (log)
  online    online share of units in the 28 days before T
  sale      weeks since the last sale week (C94's weekly discount share in its pre-2020 top quarter)
  yoy       units in the 28 days before T vs the same 28 days a year earlier (from Oct 2019)
In-window signals (a nowcast one or two weeks into the window): b7 / b14 = share of the active base that has bought
in [T, T + 7) / [T, T + 14).
Models: ridge regression on standardised signals, refitted at every T on the weekly cutoffs whose outcome had ended
(t + 56 <= T, or + 7 / 14 for the in-window variants). Compared with the raw model (mean predicted P(churn) of the
best model's dumps at the six test dates), persistence, and "same as last year" r(T - 364) where it exists.

usage: nowcast.py [--out analysis_nowcast.md]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

H = cp.HORIZON


def series(tx, start="2019-03-19"):
    cd = json.load(open(os.path.join(HERE, "case_data.json")))
    pw = cd["c94"]["promotion_weeks"]["weeks"]
    pre = [w["discount_share"] for w in pw if w["week_start"] < "2020-03-01"]
    thr = float(np.quantile(pre, 0.75))
    sale_days = np.array([cp.day(w["week_start"]) for w in pw if w["discount_share"] >= thr])
    rows = []
    for t in range(cp.day(start), int(tx.day.max()) + 1 - H + 1, 7):
        pop = np.unique(tx.between(t - cp.LOOKBACK, t).cid)
        nxt = tx.between(t, t + H)
        back = np.unique(nxt.cid)
        r = 1.0 - np.isin(pop, back, assume_unique=True).mean()
        a28 = np.unique(tx.between(t - 28, t).cid)
        a56 = np.unique(tx.between(t - 56, t - 28).cid)
        w28 = tx.between(t - 28, t)
        prev = tx.between(t - 28 - 364, t - 364) if t - 28 - 364 >= 0 else None
        b7 = np.isin(pop, np.unique(tx.between(t, t + 7).cid), assume_unique=True).mean()
        b14 = np.isin(pop, np.unique(tx.between(t, t + 14).cid), assume_unique=True).mean()
        past_sales = sale_days[sale_days + 7 <= t]
        rows.append({"t": t, "r": r, "fresh": np.isin(pop, a28, assume_unique=True).mean(),
                     "momentum": np.log(len(a28) / max(len(a56), 1)), "online": float((w28.ch == 2).mean()),
                     "sale_weeks": float((t - past_sales.max()) / 7) if len(past_sales) else np.nan,
                     "yoy": float(np.log(len(w28) / len(prev))) if prev is not None and len(prev) else np.nan,
                     "b7": b7, "b14": b14})
    return rows


def value(R, t, k):
    i = {r["t"]: r for r in R}
    if k == "last":
        return i[t - H]["r"] if t - H in i else np.nan
    if k == "lastyear":
        return i[t - 364]["r"] if t - 364 in i else np.nan
    return i[t][k]


SETS = {"market": ["last", "fresh", "momentum", "online", "sale_weeks"],
        "market + yoy sales": ["last", "fresh", "momentum", "online", "sale_weeks", "yoy"],
        "market + first 7 days": ["last", "fresh", "momentum", "online", "sale_weeks", "b7"],
        "market + first 14 days": ["last", "fresh", "momentum", "online", "sale_weeks", "b14"],
        "first 7 days alone": ["b7"]}
LAG = {"market + first 7 days": 7, "market + first 14 days": 14, "first 7 days alone": 7}


def fit_predict(R, T, keys, lag, alpha=1e-2):
    ts = [r["t"] for r in R]
    tr = [t for t in ts if t + H + 0 <= T + lag and t < T]
    X = np.array([[value(R, t, k) for k in keys] for t in tr])
    y = np.array([value(R, t, "r") for t in tr])
    ok = np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    x = np.array([value(R, T, k) for k in keys])
    if len(y) < 8 or not np.isfinite(x).all():
        return np.nan, int(len(y))
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    beta = np.linalg.solve(Z.T @ Z + alpha * len(Z) * np.diag(np.r_[0, np.ones(len(keys))]), Z.T @ y)
    return float(np.r_[1.0, (x - mu) / sd] @ beta), int(len(y))


def ratio_predict(R, T, k, lag, n=4):
    """56-day returners ~ m x early buyers: m = the mean of (1 - r(t)) / b(t) over the n latest cutoffs whose
    outcome had ended by T + lag; r_hat = 1 - m x b(T)."""
    ts = [r["t"] for r in R if r["t"] + H <= T + lag and r["t"] < T]
    if len(ts) < n:
        return np.nan
    m = np.mean([(1 - value(R, t, "r")) / value(R, t, k) for t in ts[-n:]])
    return float(1 - m * value(R, T, k))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=os.path.join(HERE, "analysis_nowcast.md"))
    x = a.parse_args()
    cp._watchdog(585)
    tx = cp._load("full")
    R = series(tx)
    print(f"{len(R)} weekly cutoffs {cp.date(R[0]['t'])} .. {cp.date(R[-1]['t'])}", flush=True)
    raw = {}
    for d in cp.TEST_DATES:
        f = os.path.join(HERE, ".cache", "dumps", f"best_full_{d}_s0.npz")
        if os.path.exists(f):
            raw[cp.day(d)] = float(np.load(f)["p_final"].mean())
    weeks = [r["t"] for r in R if r["t"] >= cp.day("2019-10-22")]
    pred = {nm: {} for nm in ["persistence", "same as last year", *SETS, "first 7 days, ratio", "first 14 days, ratio"]}
    for T in weeks:
        pred["persistence"][T] = value(R, T, "last")
        pred["same as last year"][T] = value(R, T, "lastyear")
        for nm, keys in SETS.items():
            pred[nm][T] = fit_predict(R, T, keys, LAG.get(nm, 0))[0]
        pred["first 7 days, ratio"][T] = ratio_predict(R, T, "b7", 7)
        pred["first 14 days, ratio"][T] = ratio_predict(R, T, "b14", 14)
    act = {r["t"]: r["r"] for r in R}
    out = []
    say = out.append

    def mae(nm, ts):
        e = [abs(pred[nm][t] - act[t]) for t in ts if np.isfinite(pred[nm].get(t, np.nan))]
        return (100 * float(np.mean(e)), len(e)) if e else (np.nan, 0)

    tests = [cp.day(d) for d in cp.TEST_DATES]
    say("# C131: a nowcast of the churn level (full H&M)")
    say("")
    say("The active base's 56-day churn rate at weekly cutoffs (C51's series). Each nowcast is a ridge regression "
        "refitted at every date on past cutoffs whose outcome had ended; the in-window variants are made one or two "
        "weeks into the window. Level error = |predicted − actual| in percentage points.")
    say("")
    say("| at the six test dates | " + " | ".join(cp.date(t) for t in tests) + " | mean absolute error |")
    say("|---|" + "---|" * (len(tests) + 1))
    say("| actual rate | " + " | ".join(f"{act[t]:.1%}" for t in tests) + " | |")
    say("| raw model | " + " | ".join(f"{raw[t] - act[t]:+.1%}" if t in raw else "-" for t in tests)
        + f" | {100 * np.mean([abs(raw[t] - act[t]) for t in tests if t in raw]):.1f} |")
    summ = {"raw_model_test": float(100 * np.mean([abs(raw[t] - act[t]) for t in tests if t in raw]))}
    for nm in pred:
        cells = [f"{pred[nm][t] - act[t]:+.1%}" if np.isfinite(pred[nm].get(t, np.nan)) else "-" for t in tests]
        m, n = mae(nm, tests)
        say(f"| {nm} | " + " | ".join(cells) + f" | {m:.1f}" + (f" ({n} dates)" if n < len(tests) else "") + " |")
        summ[f"{nm}_test"] = m
    say("")
    say(f"| every week, {cp.date(weeks[0])} .. {cp.date(weeks[-1])} | mean absolute error | weeks |")
    say("|---|---|---|")
    for nm in pred:
        m, n = mae(nm, weeks)
        say(f"| {nm} | {m:.1f} | {n} |")
        summ[f"{nm}_weekly"] = m
    ly = [t for t in weeks if np.isfinite(pred["same as last year"][t])]
    say("")
    say(f"On the {len(ly)} weeks where last year exists ({cp.date(ly[0])} .. {cp.date(ly[-1])}): "
        + "; ".join(f"{nm} {mae(nm, ly)[0]:.1f}" for nm in pred) + ".")
    say("")
    pre_w = ["persistence", "market", "market + yoy sales"]
    inw = ["market + first 7 days", "market + first 14 days", "first 7 days alone", "first 7 days, ratio",
           "first 14 days, ratio"]
    bp = min(pre_w, key=lambda k: mae(k, weeks)[0])
    bi = min(inw, key=lambda k: mae(k, weeks)[0])
    say(f"- **Before the window opens, market signals barely help:** the market nowcast misses by "
        f"{mae('market', weeks)[0]:.1f} points every week against {mae('persistence', weeks)[0]:.1f} for the last "
        f"observed rate, and by {mae('market', tests)[0]:.1f} at the six test dates against the raw model's "
        f"{summ['raw_model_test']:.1f}. Sales against a year earlier makes it worse "
        f"({mae('market + yoy sales', weeks)[0]:.1f}): too few points, and 2020 broke the relation.")
    say(f"- **The same week last year is the best level where it exists:** {mae('same as last year', ly)[0]:.1f} "
        f"points over {len(ly)} weeks of 2020, against {mae('persistence', ly)[0]:.1f} for persistence and "
        f"{mae('market', ly)[0]:.1f} for the market nowcast. Villoid, with years of history, can use it from day one.")
    say(f"- **One or two weeks into the window helps less than expected:** the best in-window nowcast ({bi}) misses "
        f"by {mae(bi, weeks)[0]:.1f} points. Early buying explains part of the level, but its link to the 56-day "
        "rate moves with the season and broke at the lockdown and the reopening.")
    say("- **For a budget:** quote the level from the same weeks last year, revise it after the first week of the "
        "window, and carry a ±3–4-point band; nothing known at T foresaw the 2020 closures or the reopening.")
    say("")
    summ["best_pre_window"], summ["best_in_window"] = bp, bi
    summ["lastyear_weeks"] = len(ly)
    summ["lastyear_span"] = [cp.date(ly[0]), cp.date(ly[-1])]
    for nm in pred:
        summ[f"{nm}_lyweeks"] = mae(nm, ly)[0]
    summ["weeks"] = len(weeks)
    open(x.out, "w").write("\n".join(out) + "\n")
    os.makedirs(os.path.join(HERE, ".cache", "nowcast"), exist_ok=True)
    json.dump(summ, open(os.path.join(HERE, ".cache", "nowcast", "summary.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
