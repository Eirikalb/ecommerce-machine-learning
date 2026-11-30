"""C90: model drift and retrain cadence.

Fit the churn model (churn_train.py, the C35 config) for test date Ti as usual, then score later dates Tj > Ti with
the same fitted trees: the classifier, the log-spend model and the money model stay frozen. Features and their
statistics (BG/NBD fits, postal and product churn rates, market state) are recomputed at Tj, as a deployed pipeline
would do; only the learned weights are stale. Compared with refitting at Tj (the diagonal).
At each (Ti, Tj): PR-AUC, ROC-AUC, the share of the value at risk (churners' trailing 180-day spend) reached by the
top 5% / 10% ranked by expected lost value (P(churn) x trailing spend), the mean predicted churn against the actual
rate (level), and the value model's Spearman with 56-day spend.
Frozen scoring builds the training rows with 2,000 customers per cutoff (they are not used, only the trees are);
that changes the random BG/NBD fitting sample slightly, so each frozen run also re-scores its own date as a check.

usage:
  drift.py train <date> [<date>]                 fit at each date (models saved), score that date
  drift.py score <train date> <date> [...]       the frozen models of <train date>, scored at those dates
  drift.py report [--out analysis_drift.md]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import churn_train as ct  # noqa: E402
import lightgbm as lgb  # noqa: E402

DIR = os.path.join(HERE, ".cache", "drift")
REAL_TRAIN = lgb.train
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def metrics(tx, T, ids, out):
    y, spend = cp._outcome(tx, T, ids)
    trail = cp.trailing_spend(tx, T, ids).astype(np.float64)
    p = np.asarray(out["p_churn"], np.float64)
    lost = y * trail
    tgt = p * trail
    r = {"n": int(len(y)), "churn": float(y.mean()), "p_mean": float(p.mean()),
         "ap": cp.average_precision(y, p), "auc": cp.roc_auc(y, p),
         "vsp": cp.spearman(np.asarray(out["value"], np.float64), spend), "ws": cp.worth_saving(y, trail, tgt)}
    for share in (0.05, 0.10):
        sel = np.argsort(-tgt, kind="mergesort")[:int(np.ceil(share * len(y)))]
        r[f"reach{int(share * 100)}"] = float(lost[sel].sum() / lost.sum())
    return r


def data():
    ct.DUMP_TAG = ""
    return cp._load("full"), cp._customers("full"), cp._articles()


def train(dates):
    os.makedirs(DIR, exist_ok=True)
    tx, cu, ar = data()
    for d in dates:
        t0 = time.time()
        models = []

        def rec(*a, **k):
            m = REAL_TRAIN(*a, **k)
            models.append(m)
            return m
        ct.lgb.train = rec
        ctx = cp.Ctx(tx, cp.day(d), "full", cu, ar)
        out = ct.fit_predict(ctx)
        for i, m in enumerate(models):
            m.save_model(os.path.join(DIR, f"{d}_m{i}.txt"))
        r = metrics(tx, ctx.T, ctx.test_ids, out)
        r.update(train=d, score=d, refit=True)
        json.dump(r, open(os.path.join(DIR, f"{d}__{d}.json"), "w"))
        print(f"  fit {d}: ap {r['ap']:.4f} reach5 {r['reach5']:.3f} level {r['p_mean']:.3f} vs {r['churn']:.3f}, "
              f"{len(models)} models, {time.time() - t0:.0f}s", flush=True)
        del ctx, out


def score(d0, dates):
    tx, cu, ar = data()
    paths = sorted(glob.glob(os.path.join(DIR, f"{d0}_m*.txt")), key=lambda p: int(p.rsplit("_m", 1)[1][:-4]))
    frozen = [lgb.Booster(model_file=p) for p in paths]
    ct.PER_CUTOFF = 2000
    for d in dates:
        t0 = time.time()
        it = iter(frozen)
        ct.lgb.train = lambda *a, **k: next(it)                       # noqa: E731
        ctx = cp.Ctx(tx, cp.day(d), "full", cu, ar)
        out = ct.fit_predict(ctx)
        r = metrics(tx, ctx.T, ctx.test_ids, out)
        r.update(train=d0, score=d, refit=False)
        json.dump(r, open(os.path.join(DIR, f"{d0}__{d}{'_self' if d == d0 else ''}.json"), "w"))
        print(f"  frozen {d0} -> {d}: ap {r['ap']:.4f} reach5 {r['reach5']:.3f} level {r['p_mean']:.3f} vs "
              f"{r['churn']:.3f}, {time.time() - t0:.0f}s", flush=True)
        del ctx, out


def report(out):
    R = {}
    for f in glob.glob(os.path.join(DIR, "*.json")):
        r = json.load(open(f))
        R[(r["train"], r["score"], os.path.basename(f).endswith("_self.json"))] = r
    dates = sorted({k[1] for k in R})
    fit = {d: R[(d, d, False)] for d in dates if (d, d, False) in R}
    say("# C90: drift and retrain cadence (H&M, full data)\n")
    say("The model fitted for date Ti is scored at later dates Tj without refitting (features recomputed at Tj); "
        "the diagonal is the usual refit at each date. 8 weeks between dates.\n")
    say("## Check: frozen models re-scored at their own date (training rows rebuilt with 2,000 per cutoff)\n")
    say("| date | PR-AUC refit | PR-AUC reloaded | 5% reach refit / reloaded |\n|---|---|---|---|")
    for d in dates:
        if (d, d, True) in R and d in fit:
            a, b = fit[d], R[(d, d, True)]
            say(f"| {d} | {a['ap']:.4f} | {b['ap']:.4f} | {a['reach5']:.1%} / {b['reach5']:.1%} |")
    for key, nm, fmt in (("ap", "PR-AUC", "{:.4f}"), ("reach5", "share of value at risk reached by the top 5%",
                                                         "{:.1%}")):
        say(f"\n## {nm}: rows = fitted for, columns = scored at\n")
        say("| fitted for | " + " | ".join(dates) + " |\n|---|" + "---|" * len(dates))
        for d0 in dates:
            cells = []
            for d in dates:
                r = R.get((d0, d, False))
                cells.append(fmt.format(r[key]) if r else "")
            say(f"| {d0} | " + " | ".join(cells) + " |")
    say("\n## Loss from not refitting, by model age\n")
    say("Frozen minus refit at the same scoring date, averaged over the pairs of that age.\n")
    say("| age (weeks) | pairs | PR-AUC | ROC-AUC | 5% reach (points) | 10% reach (points) | value Spearman | level error, "
        "frozen / refit (points) |\n|---|---|---|---|---|---|---|---|")
    ages = {}
    for (d0, d, s), r in R.items():
        if s or d0 == d or d not in fit:
            continue
        age = (cp.day(d) - cp.day(d0)) // 7
        ages.setdefault(age, []).append((r, fit[d]))
    for age in sorted(ages):
        L = ages[age]
        f = lambda k: np.mean([a[k] - b[k] for a, b in L])                          # noqa: E731
        lev = np.mean([abs(a["p_mean"] - a["churn"]) for a, _ in L])
        lev_r = np.mean([abs(b["p_mean"] - b["churn"]) for _, b in L])
        say(f"| {age} | {len(L)} | {f('ap'):+.4f} | {f('auc'):+.4f} | {100 * f('reach5'):+.2f} | {100 * f('reach10'):+.2f} | "
            f"{f('vsp'):+.4f} | {100 * lev:.1f} / {100 * lev_r:.1f} |")
    if out:
        open(out, "w").write("\n".join(OUT) + "\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["train", "score", "report"])
    a.add_argument("dates", nargs="*")
    a.add_argument("--out", default="")
    x = a.parse_args()
    if x.cmd != "report":
        cp._watchdog(585)
    if x.cmd == "train":
        train(x.dates)
    elif x.cmd == "score":
        score(x.dates[0], x.dates[1:])
    else:
        report(x.out)


if __name__ == "__main__":
    main()
