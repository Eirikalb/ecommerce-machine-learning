"""Loyal, high-spend customers who stop: is there an early signal the model does not already use?

Segment: >= 12 purchase days in the year before T and top 20% trailing-180-day spend. For candidate signals
computed from data before T, report (1) Spearman with churn, (2) Spearman with the model's residual (churn - p) -
a signal the model already uses has ~0 residual correlation - and (3) the AP gain inside the segment from a
logistic stack of logit(p) and the signal (fitted on one window, scored on the next: no in-window fitting).

usage: loyal_check.py <dump tag> [--out file.md]
"""
import argparse
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import churn_train as ct  # noqa: E402

OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def signals(tx, T, ids, articles):
    w = tx.between(T - 365, T)
    n = int(max(ids.max(), w.cid.max())) + 1
    pos = np.full(n, -1, np.int64)
    pos[ids] = np.arange(len(ids))
    p = pos[w.cid]
    k = p >= 0
    p, dy, pr, ch, art = p[k], w.day[k].astype(np.int32), w.price[k].astype(np.float64), w.ch[k], w.art[k]
    m = len(ids)
    A = ct._art_maps(articles)
    dept = A["department_no"][np.searchsorted(A["ids"], art)]
    rec = dy >= T - 90
    prev90 = (dy >= T - 180) & ~rec
    old = ~rec

    def visits(mask):
        key = np.unique(p[mask] * 4096 + (dy[mask] - (T - 400)))
        return np.bincount(key // 4096, minlength=m).astype(np.float64)

    def items(mask):
        return np.bincount(p[mask], minlength=m).astype(np.float64)

    def spend(mask):
        return np.bincount(p[mask], weights=pr[mask], minlength=m)

    def ndept(mask):
        key = np.unique(p[mask] * 4096 + dept[mask])
        return np.bincount(key // 4096, minlength=m).astype(np.float64)

    v_r, v_o = visits(rec), visits(old)
    s = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        s["basket_items_shrink"] = (items(rec) / np.maximum(v_r, 1)) / (items(old) / np.maximum(v_o, 1))
        s["basket_spend_shrink"] = (spend(rec) / np.maximum(v_r, 1)) / (spend(old) / np.maximum(v_o, 1))
        s["visit_rate_ratio"] = (v_r / 90) / (v_o / 275)
        s["dept_breadth_ratio"] = (ndept(rec) + 1) / (ndept(prev90) + 1)
        s["price_ratio"] = (spend(rec) / np.maximum(items(rec), 1)) / (spend(old) / np.maximum(items(old), 1))
        on = (ch == 2).astype(np.float64)
        sh_r = np.bincount(p[rec], weights=on[rec], minlength=m) / np.maximum(items(rec), 1)
        sh_o = np.bincount(p[old], weights=on[old], minlength=m) / np.maximum(items(old), 1)
        s["channel_switch_abs"] = np.abs(sh_r - sh_o)
        s["to_online"] = sh_r - sh_o
        # gap trend: mean of the last 3 gaps / mean of the earlier gaps
        key = np.unique(p * 4096 + (dy - (T - 400)))
        kc, kd = key // 4096, key % 4096
        same = kc[1:] == kc[:-1]
        gap = (kd[1:] - kd[:-1]).astype(np.float64)
        gc = kc[1:][same]
        g = gap[same]
        # rank of each gap from the end within its customer
        ends = np.r_[np.nonzero(np.diff(gc))[0], len(gc) - 1]
        cnt = np.bincount(gc, minlength=m)
        start = np.r_[0, ends[:-1] + 1]
        idx_from_end = np.empty(len(gc), np.int64)
        for a, b in zip(start, ends + 1):
            idx_from_end[a:b] = np.arange(b - a)[::-1]
        late = idx_from_end < 3
        ml = np.bincount(gc[late], weights=g[late], minlength=m) / np.maximum(np.bincount(gc[late], minlength=m), 1)
        me = np.bincount(gc[~late], weights=g[~late], minlength=m) / np.maximum(np.bincount(gc[~late], minlength=m), 1)
        s["gap_trend_last3"] = np.where(cnt >= 6, ml / me, np.nan)
        s["silence_vs_max_gap"] = np.nan
    for kk in s:
        s[kk] = np.where(np.isfinite(s[kk]), s[kk], np.nan) if np.ndim(s[kk]) else np.full(m, np.nan)
    del s["silence_vs_max_gap"]
    return s


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("tag")
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(580)
    tx = cp._load("full")
    art = cp._articles()
    seg = []
    for d in cp.TEST_DATES:
        f = os.path.join(HERE, ".cache", "dumps", f"{x.tag}_full_{d}_s0.npz")
        z = dict(np.load(f))
        T = cp.day(d)
        ids = z["ids"]
        y, _ = cp._outcome(tx, T, ids)
        trail = cp.trailing_spend(tx, T, ids)
        w = tx.between(T - 365, T)
        key = np.unique(w.cid.astype(np.int64) * 1024 + (w.day.astype(np.int64) - (T - 400)))
        nd = np.bincount(key // 1024, minlength=int(ids.max()) + 1)[ids]
        m = (nd >= 12) & (trail >= np.quantile(trail, 0.8))
        s = signals(tx, T, ids[m], art)
        seg.append(dict(window=d, y=y[m].astype(np.float64), p=z["p_final"][m], s=s, share=m.mean()))
        print(f"{d}: loyal high-spend {m.sum()} ({m.mean():.1%}), churn {y[m].mean():.3f}", flush=True)
    say("# Loyal, high-spend customers who stop (>= 12 purchase days in the year, top 20% trailing spend)\n")
    say("| window | share of base | churn | AP model in segment | ROC model in segment |\n|---|---|---|---|---|")
    for r in seg:
        say(f"| {r['window']} | {r['share']:.3f} | {r['y'].mean():.3f} | {cp.average_precision(r['y'].astype(np.int8), r['p']):.4f} "
            f"| {cp.roc_auc(r['y'].astype(np.int8), r['p']):.4f} |")
    say("\n## Candidate signals (pooled mean over windows)\n")
    say("Spearman with churn, with the residual (churn - p), median among stoppers vs stayers, and AP gain of a "
        "logistic stack [logit p, signal, signal missing] fitted on the previous window.\n")
    say("| signal | rho(churn) | rho(residual) | median stoppers | median stayers | AP gain (stack) |")
    say("|---|---|---|---|---|---|")
    from sklearn.linear_model import LogisticRegression
    for name in seg[0]["s"]:
        rc, rr, ms, mt, gain = [], [], [], [], []
        for i, r in enumerate(seg):
            v = r["s"][name]
            ok = np.isfinite(v)
            if ok.sum() < 500:
                continue
            rc.append(spearmanr(v[ok], r["y"][ok]).statistic)
            rr.append(spearmanr(v[ok], (r["y"] - r["p"])[ok]).statistic)
            ms.append(np.nanmedian(v[r["y"] == 1])); mt.append(np.nanmedian(v[r["y"] == 0]))
            if i > 0:
                q = seg[i - 1]
                def F(rr_):
                    vv = rr_["s"][name]
                    fin = np.isfinite(vv)
                    lo, hi = np.nanpercentile(q["s"][name], [1, 99])
                    vv = np.clip(np.where(fin, vv, np.nanmedian(q["s"][name])), lo, hi)
                    return np.column_stack([logit(rr_["p"]), vv, (~fin).astype(float)])
                lr = LogisticRegression(max_iter=300).fit(F(q), q["y"])
                ps = lr.predict_proba(F(r))[:, 1]
                gain.append(cp.average_precision(r["y"].astype(np.int8), ps)
                            - cp.average_precision(r["y"].astype(np.int8), r["p"]))
        say(f"| {name} | {np.mean(rc):+.3f} | {np.mean(rr):+.3f} | {np.mean(ms):.3f} | {np.mean(mt):.3f} | "
            f"{np.mean(gain):+.4f} |")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
