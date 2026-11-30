"""C101 (SIMULATION): what email and app engagement data would be worth, on the Villoid replica.

A synthetic engagement score per customer, available at the cutoff, built as a noisy copy of the truth: with
ret = 1 if the customer buys in the next 56 days, z = standardised ret, the score is r z + sqrt(1 - r^2) e,
e ~ N(0, 1), so its correlation with the outcome is r (0.2 / 0.4 / 0.6; 0 = the model as it is). It is added to
every row the churn model sees (training cutoffs with their own outcomes, the test date with the test outcome) and
the model is refitted (churn_train.py, C35). This prices data Villoid could collect; it is not a result about real
engagement data, whose correlation with returning is unknown until measured.
Reported per r, means over the six test dates: PR-AUC, ROC-AUC, the share of the value at risk reached by 5% and
10% lists ranked by expected lost value, and the contribution per 1,000 contacts of the 5% list at 5 / 10 / 20%
win-back (message, 50% margin, EUR 409 per data unit), plus the EUR 5 voucher break-even.

usage: engagement.py run <r> [<r> ...]      (one fit per test date, results in .cache/engage/)
       engagement.py report [--out analysis_engagement.md]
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

cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
cp.CACHE = os.path.join(HERE, ".cache", "villoid")
import churn_train as ct  # noqa: E402
from case_data import save  # noqa: E402

DIR = os.path.join(HERE, ".cache", "engage")
EUR, MARGIN, VOUCHER = 409.0, 0.5, 5.0
STATE = {"r": 0.0, "full": None}
ORIG_BUILD = ct.build
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def build_sim(tx, t, ids, rng, articles=None, customers=None, pstats=None):
    names, X = ORIG_BUILD(tx, t, ids, rng, articles, customers, pstats)
    r = STATE["r"]
    if r > 0:
        churn, _ = cp._outcome(STATE["full"], t, ids)
        ret = 1.0 - churn.astype(np.float64)
        z = (ret - ret.mean()) / max(ret.std(), 1e-9)
        g = np.random.default_rng(int(t) * 1000 + int(round(r * 100)))
        e = r * z + np.sqrt(1 - r * r) * g.standard_normal(len(ids))
        names, X = names + ["engagement_sim"], np.hstack([X, e[:, None].astype(np.float32)])
    return names, X


def run(rs):
    os.makedirs(DIR, exist_ok=True)
    ct.DUMP_TAG = ""
    ct.build = build_sim
    tx = cp._load("full")
    STATE["full"] = tx
    cu, ar = cp._customers("full"), cp._articles()
    for r in rs:
        STATE["r"] = r
        for d in cp.TEST_DATES:
            t0 = time.time()
            T = cp.day(d)
            ctx = cp.Ctx(tx, T, "full", cu, ar)
            out = ct.fit_predict(ctx)
            ids = ctx.test_ids
            p = np.asarray(out["p_churn"], np.float64)
            y, spend = cp._outcome(tx, T, ids)
            y = y.astype(np.float64)
            trail = cp.trailing_spend(ctx.tx, T, ids).astype(np.float64) * EUR
            lost = y * trail * cp.HORIZON / cp.LOOKBACK
            res = {"r": r, "date": d, "n": int(len(ids)), "ap": cp.average_precision(y, p), "auc": cp.roc_auc(y, p)}
            for share in (0.05, 0.10):
                k = int(np.ceil(share * len(ids)))
                sel = np.argsort(-(p * trail), kind="mergesort")[:k]
                res[f"reach{int(share * 100)}"] = float(lost[sel].sum() / lost.sum())
                if share == 0.05:
                    res["risk_per_1000"] = float(lost[sel].sum() / k * 1000)
                    res["churners_per_1000"] = float(y[sel].mean() * 1000)
            json.dump(res, open(os.path.join(DIR, f"r{int(round(r * 100)):02d}_{d}.json"), "w"))
            print(f"  r {r} {d}: ap {res['ap']:.4f} reach5 {res['reach5']:.3f} {time.time() - t0:.0f}s", flush=True)


def report(out):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(DIR, "*.json")))]
    rs = sorted({r["r"] for r in R})
    say("# C101 (SIMULATION): the value of email and app engagement data, Villoid replica\n")
    say("*A synthetic engagement score built from the true 56-day outcome plus noise, with correlation r. It prices "
        "data Villoid could collect; real engagement data's correlation with returning is unknown until measured.*\n")
    say("| engagement signal | PR-AUC | ROC-AUC | 5% list reaches | 10% list reaches | 5% list, per 1,000 contacts: message at 5% / 10% / 20% win-back | €5 voucher break-even win-back |")
    say("|---|---|---|---|---|---|---|")
    res = {}
    for r in rs:
        L = [x for x in R if x["r"] == r]
        m = lambda k: float(np.mean([x[k] for x in L]))                       # noqa: E731
        risk, nc = m("risk_per_1000"), m("churners_per_1000")
        contrib = [w * risk * MARGIN for w in (0.05, 0.10, 0.20)]
        be = VOUCHER * (1000 - nc) / (risk * MARGIN - VOUCHER * nc)
        res[f"r={r}"] = {"dates": len(L), "ap": m("ap"), "auc": m("auc"), "reach5": m("reach5"), "reach10": m("reach10"),
                         "contribution_per_1000": contrib, "voucher_break_even": be}
        lab = "none (the model as it is)" if r == 0 else f"r = {r}"
        say(f"| {lab} | {m('ap'):.3f} | {m('auc'):.3f} | {m('reach5'):.1%} | {m('reach10'):.1%} | "
            + " / ".join(f"+€{c / 1000:.1f}k" for c in contrib) + f" | {be:.1%} |")
    base = res.get("r=0.0")
    if base:
        say("")
        for r in rs:
            if r == 0:
                continue
            x = res[f"r={r}"]
            say(f"- r = {r}: PR-AUC {x['ap'] - base['ap']:+.3f}, 5% reach {100 * (x['reach5'] - base['reach5']):+.1f} "
                f"points, message at 10% win-back {(x['contribution_per_1000'][1] - base['contribution_per_1000'][1]) / 1000:+.1f}k "
                "per 1,000 contacts")
    save("c101", res)
    if out:
        open(out, "w").write("\n".join(OUT) + "\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "report"])
    a.add_argument("rs", nargs="*", type=float)
    a.add_argument("--out", default="")
    a.add_argument("--sample", type=int, default=0, help="C105: replica sample ~/.cache/hm_villoid_s<n>")
    x = a.parse_args()
    cp._watchdog(585)
    if x.sample:
        global DIR
        cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid_s{x.sample}")
        cp.CACHE = os.path.join(HERE, ".cache", f"villoid_s{x.sample}")
        DIR = os.path.join(HERE, ".cache", f"engage_s{x.sample}")
    if x.cmd == "run":
        run(x.rs)
    else:
        report(x.out)


if __name__ == "__main__":
    main()
