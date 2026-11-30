"""C51: level calibration. Forecast the market's next-56-day churn rate and shift the model's probabilities to it.

The churn model ranks well and is calibrated within a window, but its window-level mean misses by up to 7 points:
the market moves (Christmas, lockdowns, the reopening) in ways the training cutoffs cannot show. Here:
  r(t)      market churn rate at a weekly cutoff t: the share of customers active in [t - 180, t) with no purchase in
            [t, t + 56); known at T only for t + 56 <= T
  features  at t, from data before t: r(t - 56) (the latest fully observed rate), the share of the base that bought
            in the last 28 days ("fresh"), and active customers in the last 28 days vs the 28 before ("momentum")
  forecast  ridge regression of r(t) on the features, fitted on the weekly cutoffs whose outcome ended by T
  recalibrate  shift every logit by one constant so that the mean probability equals the forecast (ranking, AP
            and worth_saving are unchanged)
Compared: the raw model, persistence (r(T - 56)), the forecast, and the best possible level (the actual rate).
Scores per test window: level error (mean p - actual rate), ECE (10 bins), and the budget error: expected churners
and expected lost value (sum p x trailing spend x 56/180) vs actual, in %.

usage: level.py [--tag best] [--out analysis_level.md]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def weekly(tx):
    lo = cp.LOOKBACK
    hi = int(tx.day.max()) + 1 - cp.HORIZON
    rows = []
    for t in range(cp.day("2019-03-19"), hi + 1, 7):
        pop = np.unique(tx.between(t - lo, t).cid)
        back = np.unique(tx.between(t, t + cp.HORIZON).cid)
        r = 1.0 - np.isin(pop, back, assume_unique=True).mean()
        a28 = np.unique(tx.between(t - 28, t).cid)
        a56 = np.unique(tx.between(t - 56, t - 28).cid)
        rows.append((t, r, np.isin(pop, a28, assume_unique=True).mean(), len(a28) / max(len(a56), 1)))
    return np.array(rows)


def feats(W, t):
    """[r(t - 56), fresh, log momentum] at cutoff t (r(t - 56) from the weekly table)."""
    i = np.searchsorted(W[:, 0], t)
    j = np.searchsorted(W[:, 0], t - 56)
    rl = W[j, 1] if j < len(W) and W[j, 0] == t - 56 else np.nan
    return np.array([rl, W[i, 2], np.log(W[i, 3])])


def forecast(W, T, alpha=1e-3):
    ts = W[:, 0]
    tr = [t for t in ts if t + cp.HORIZON <= T and (t - 56) in set(ts)]
    X = np.array([feats(W, t) for t in tr])
    y = np.array([W[np.searchsorted(ts, t), 1] for t in tr])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]) * len(Z), Z.T @ y)
    x = (feats(W, T) - mu) / sd
    return float(np.r_[1.0, x] @ beta), len(tr)


def shift(p, level):
    lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lo, hi = -5.0, 5.0
    for _ in range(60):
        c = (lo + hi) / 2
        if (1 / (1 + np.exp(-(lg + c)))).mean() < level:
            lo = c
        else:
            hi = c
    return 1 / (1 + np.exp(-(lg + (lo + hi) / 2)))


def ece(p, y):
    b = np.clip((p * 10).astype(int), 0, 9)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any()))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tag", default="best")
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    tx = cp._load("full")
    W = weekly(tx)
    print(f"weekly market churn rates: {len(W)} cutoffs, {cp.date(int(W[0, 0]))} .. {cp.date(int(W[-1, 0]))}",
          flush=True)
    res = []
    for d in cp.TEST_DATES:
        T = cp.day(d)
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"{x.tag}_full_{d}_s0.npz"))
        ids, p = z["ids"], z["p_final"].astype(np.float64)
        y, _ = cp._outcome(tx, T, ids)
        y = y.astype(np.float64)
        trail = cp.trailing_spend(tx, T, ids).astype(np.float64)
        lost = (y * trail).sum()
        f, ntr = forecast(W, T)
        pers = feats(W, T)[0]
        r = {"window": d, "actual": y.mean(), "n_weeks": ntr, "levels": {}}
        for name, lev in (("raw model", None), ("persistence r(T-56)", pers), ("forecast", f), ("best level", y.mean())):
            q = p if lev is None else shift(p, lev)
            r["levels"][name] = {"mean": q.mean(), "err": q.mean() - y.mean(), "ece": ece(q, y),
                                 "churners": q.sum() / y.sum() - 1, "lost": (q * trail).sum() / lost - 1}
        res.append(r)
        print(f"  {d}: actual {y.mean():.3f}  raw {p.mean():.3f}  persistence {pers:.3f}  forecast {f:.3f} "
              f"({ntr} weekly points)", flush=True)
    names = list(res[0]["levels"])
    say("# C51: level calibration of the churn probabilities\n")
    say("A market-level forecast of the next 56-day churn rate (ridge on the last fully observed rate, the share of the"
        " base that bought in the last 28 days and the weekly active-customer momentum, fitted on weekly cutoffs "
        "whose outcome ended before the date), then one logit shift per window so the mean probability equals the "
        "forecast. Ranking, AP and worth_saving do not change.\n")
    say("| window | actual rate | " + " | ".join(f"{n}: mean (error)" for n in names) + " |")
    say("|---|---|" + "---|" * len(names))
    for r in res:
        say(f"| {r['window']} | {r['actual']:.3f} | " + " | ".join(
            f"{r['levels'][n]['mean']:.3f} ({r['levels'][n]['err']:+.3f})" for n in names) + " |")
    say("\n| metric (mean over windows) | " + " | ".join(names) + " |")
    say("|---|" + "---|" * len(names))
    for k, lab, fmt in (("err", "mean absolute level error (points)", lambda v: f"{100 * v:.1f}"),
                        ("ece", "ECE", lambda v: f"{v:.4f}"),
                        ("churners", "mean absolute error, expected churners", lambda v: f"{100 * v:.1f}%"),
                        ("lost", "mean absolute error, expected lost value", lambda v: f"{100 * v:.1f}%")):
        say(f"| {lab} | " + " | ".join(fmt(np.mean([abs(r['levels'][n][k]) for r in res])) for n in names) + " |")
    say("\nPer window, expected lost value vs actual: " + "; ".join(
        f"{r['window']} " + ", ".join(f"{n} {100 * r['levels'][n]['lost']:+.0f}%" for n in names[:3]) for r in res))
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
