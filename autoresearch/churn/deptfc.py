"""C77: department demand forecast for open-to-buy.

Weekly units per department (7-day weeks from the data start), forecast 1-12 weeks ahead from rolling origins every 4
weeks over the second year (each origin uses only weeks before it). Methods:
  seasonal naive   the same week last year x (units in the last 8 weeks / the same 8 weeks a year earlier)
  exp. smoothing   simple exponential smoothing (alpha 0.3) of the weekly units, flat forecast
  last 4 weeks     the mean of the last 4 weeks, flat
  global LightGBM  one Tweedie model across departments and horizons: lags (last week, means of the last 2/4/8/13
                   weeks), the same week last year and its 8-week ratio, the department's share of units, week of
                   the year of the target, horizon, active customers (last 28 days) and their trend, the
                   department's launches (articles first sold) in the last 4 weeks; trained on origins whose target
                   week is before the test origin
Scores: WAPE = sum |forecast - actual| / sum actual over departments and origins, per horizon; and the budget split:
the error in each department's share of the next 12 weeks' units (half the sum of absolute share errors), against
last year's shares.

usage: deptfc.py [--data hm|villoid] [--out analysis_deptfc.md]
"""
import argparse
import os
import sys
import time

import numpy as np
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

OUT = []
H = 12
FEATS = ["lag1", "m2", "m4", "m8", "m13", "ly", "ly_ratio", "share", "woy", "h", "active", "active_trend", "launches4",
         "lm4"]


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    t0 = time.time()
    if x.data == "villoid":
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
    tx = cp._load("full")
    art = cp._articles().sort_values("article_id")
    aid = art.article_id.values.astype(np.int64)
    dept_of = art.department_no.astype("category").cat.codes.values.astype(np.int64)
    ai = np.searchsorted(aid, tx.art)
    wk = (tx.day.astype(np.int64) // 7)
    nw = int((int(tx.day.max()) + 1) // 7)                           # full weeks only
    ok = wk < nw
    dep = dept_of[ai]
    nd = int(dept_of.max()) + 1
    Y = np.bincount(dep[ok] * nw + wk[ok], minlength=nd * nw).reshape(nd, nw).astype(np.float64)
    keep = Y.sum(1) > 0
    Y, dids = Y[keep], np.nonzero(keep)[0]
    nd = len(Y)
    # market: active customers (a purchase in the 28 days before each week start), launches per department and week
    act = np.zeros(nw)
    for w in range(nw):
        a0, a1 = np.searchsorted(tx.day, [7 * w - 28, 7 * w])
        act[w] = len(np.unique(tx.cid[a0:a1])) if a1 > a0 else np.nan
    first = np.full(len(aid), 1 << 20, np.int64)
    for s in range(0, len(tx), 4_000_000):
        np.minimum.at(first, ai[s:s + 4_000_000], tx.day[s:s + 4_000_000].astype(np.int64))
    sold = first < (1 << 20)
    fw = first[sold] // 7
    remap = np.full(int(dept_of.max()) + 1, -1)
    remap[dids] = np.arange(nd)
    fd = remap[dept_of[sold]]
    good = (fw < nw) & (fd >= 0)
    Lw = np.bincount(fd[good] * nw + fw[good], minlength=nd * nw).reshape(nd, nw).astype(np.float64)
    print(f"{nd} departments x {nw} weeks, {Y.sum():,.0f} units, {time.time() - t0:.0f}s", flush=True)

    def feats(t, h):
        """Feature rows for all departments at origin t (weeks < t known), horizon h (target week t + h - 1)."""
        tg = t + h - 1
        m = lambda k: Y[:, max(0, t - k):t].mean(1)                      # noqa: E731
        ly = Y[:, tg - 52] if tg - 52 >= 0 else np.full(nd, np.nan)
        r8 = (Y[:, max(0, t - 8):t].sum(1) + 1) / (Y[:, max(0, t - 60):max(0, t - 52)].sum(1) + 1) if t - 60 >= 0 \
            else np.full(nd, np.nan)
        tot4 = Y[:, max(0, t - 4):t].sum()
        return np.column_stack([Y[:, t - 1], m(2), m(4), m(8), m(13), ly, r8, Y[:, max(0, t - 4):t].sum(1) / max(tot4, 1),
                                np.full(nd, (tg % 52)), np.full(nd, h), np.full(nd, act[t - 1]),
                                np.full(nd, act[t - 1] / max(act[max(0, t - 5)], 1)), Lw[:, max(0, t - 4):t].sum(1),
                                np.log1p(m(4))]).astype(np.float32)

    origins = list(range(60, nw - H + 1, 4))            # >= 60: the seasonal ratio needs weeks t - 60 .. t - 53
    err = {k: np.zeros(H) for k in ("seasonal naive", "exp. smoothing", "last 4 weeks", "global LightGBM")}
    act_sum = np.zeros(H)
    share_err = {k: [] for k in ("last year's shares", "seasonal naive", "global LightGBM")}
    rows_o = []
    for t in origins:
        # training set: origins t' with target week t' + h - 1 < t
        Xtr, ytr = [], []
        for tp in range(14, t):
            for h in range(1, H + 1):
                if tp + h - 1 >= t:
                    break
                Xtr.append(feats(tp, h))
                ytr.append(Y[:, tp + h - 1])
        model = lgb.train(dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=31,
                               min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                               num_threads=cp.NUM_THREADS, seed=0, verbose=-1, deterministic=True),
                          lgb.Dataset(np.vstack(Xtr), np.concatenate(ytr), feature_name=FEATS), 400)
        # exponential smoothing level at t
        lev = Y[:, 0].copy()
        for w in range(1, t):
            lev = 0.3 * Y[:, w] + 0.7 * lev
        ratio = (Y[:, t - 8:t].sum(1) + 1) / (Y[:, t - 60:t - 52].sum(1) + 1)
        tot = {k: np.zeros(nd) for k in ("seasonal naive", "global LightGBM")}
        actual12 = np.zeros(nd)
        for h in range(1, H + 1):
            tg = t + h - 1
            yt = Y[:, tg]
            fc = {"seasonal naive": Y[:, tg - 52] * ratio, "exp. smoothing": lev, "last 4 weeks": Y[:, t - 4:t].mean(1),
                  "global LightGBM": model.predict(feats(t, h))}
            for k, f in fc.items():
                err[k][h - 1] += np.abs(f - yt).sum()
            act_sum[h - 1] += yt.sum()
            tot["seasonal naive"] += fc["seasonal naive"]
            tot["global LightGBM"] += fc["global LightGBM"]
            actual12 += yt
        s_act = actual12 / actual12.sum()
        ly12 = Y[:, t - 52:t - 52 + H].sum(1)
        share_err["last year's shares"].append(0.5 * np.abs(ly12 / ly12.sum() - s_act).sum())
        for k in ("seasonal naive", "global LightGBM"):
            share_err[k].append(0.5 * np.abs(tot[k] / tot[k].sum() - s_act).sum())
        rows_o.append((t, {k: err[k].copy() for k in err}, act_sum.copy()))
        print(f"  origin {cp.date(7 * t)}: {len(ytr)} x {nd} training rows, {time.time() - t0:.0f}s", flush=True)
    label = "Villoid replica" if x.data == "villoid" else "H&M"
    say(f"# C77: department demand forecast ({label})\n")
    say(f"{nd} departments, weekly units, {len(origins)} rolling origins every 4 weeks from {cp.date(7 * origins[0])} to "
        f"{cp.date(7 * origins[-1])}; {Y[:, origins[0]:].sum() / max(nw - origins[0], 1) / nd:.0f} units per department "
        "and week on average.\n")
    hs = [1, 2, 4, 8, 12]
    say("## WAPE by horizon (weeks ahead)\n")
    say("| method | " + " | ".join(f"h = {h}" for h in hs) + " | h 1–4 | h 5–12 |")
    say("|---|" + "---|" * (len(hs) + 2))
    for k, e in err.items():
        w = e / act_sum
        say(f"| {k} | " + " | ".join(f"{w[h - 1]:.1%}" for h in hs) + f" | {e[:4].sum() / act_sum[:4].sum():.1%} | "
            f"{e[4:].sum() / act_sum[4:].sum():.1%} |")
    say("\n## Budget split: error in the departments' shares of the next 12 weeks\n")
    say("Half the sum of absolute share errors (0 = perfect split; the share of the budget in the wrong department).\n")
    say("| method | mean over origins | worst origin |\n|---|---|---|")
    for k, v in share_err.items():
        say(f"| {k} | {np.mean(v):.1%} | {np.max(v):.1%} |")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")
    print(f"done in {time.time() - t0:.0f}s, peak {max(cp._PEAK[0], cp._rss_gb()):.2f} GB")


if __name__ == "__main__":
    main()
