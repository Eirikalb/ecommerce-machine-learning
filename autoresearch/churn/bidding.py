"""C98: what conversion value to send to the ad platforms, and when.

New customers (first purchase in the data on or after 2018-12-20). Value V = spend in the 182 days from the first
purchase (first order included). Candidate conversion values, each calibrated to E[V | signal] by 20 quantile bins
on a training cohort (first purchase 2018-12-20 .. 2019-03-31, outcomes ended by 2019-09-29) and applied to a test
cohort (2019-10-01 .. 2020-03-24):
  day 0   the first order's spend (what the order confirmation knows)
  day 7   spend in the first 7 days (a value adjustment a week later)
Bidding lift at constant cost per acquisition (C50): sum(s V) / (sum(s) mean V); with diminishing returns
(acquisitions grow with spend^0.5): weights s^0.5. Noise caps: the calibrated value capped at the training
cohort's 95th or 99th percentile, and the spread of the values sent (coefficient of variation).
H&M for the ranking numbers, the replica for money (EUR 409 per data unit).

usage: bidding.py [--out analysis_bidding.md]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
from case_data import save  # noqa: E402

EUR = 409.0
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def cohort(tx):
    nc = int(tx.cid.max()) + 1
    first = np.full(nc, 1 << 30, np.int64)
    d = tx.day.astype(np.int64)
    np.minimum.at(first, tx.cid, d)
    age = d - first[tx.cid]
    pr = tx.price.astype(np.float64)
    v0 = np.bincount(tx.cid[age == 0], weights=pr[age == 0], minlength=nc)
    v7 = np.bincount(tx.cid[age < 7], weights=pr[age < 7], minlength=nc)
    v182 = np.bincount(tx.cid[age < 182], weights=pr[age < 182], minlength=nc)
    rep7 = np.bincount(tx.cid[(age > 0) & (age < 7)], minlength=nc) > 0
    return first, v0, v7, v182, rep7


def calib(s_tr, v_tr, s_te, bins=20):
    q = np.unique(np.quantile(s_tr, np.linspace(0, 1, bins + 1)[1:-1]))
    b_tr, b_te = np.digitize(s_tr, q), np.digitize(s_te, q)
    m = pd.Series(v_tr).groupby(b_tr).mean()
    return m.reindex(range(len(q) + 1)).ffill().bfill().values[b_te], m.reindex(range(len(q) + 1)).ffill().bfill().values[b_tr]


def lift(s, v, power=1.0):
    w = s ** power
    return float((w * v).sum() / (w.sum() * v.mean()))


def run(name, tx, money):
    first, v0, v7, v182, rep7 = cohort(tx)
    tr = (first >= cp.day("2018-12-20")) & (first <= cp.day("2019-03-31"))
    te = (first >= cp.day("2019-10-01")) & (first <= cp.day("2020-03-24"))
    V_tr, V = v182[tr], v182[te]
    from scipy.stats import spearmanr
    res = {"test_customers": int(te.sum()), "first_order_share_of_value": float(v0[te].sum() / V.sum()),
           "first_week_share_of_value": float(v7[te].sum() / V.sum()), "repeat_within_7_days": float(rep7[te].mean()),
           "spearman_day0": float(spearmanr(v0[te], V).statistic), "spearman_day7": float(spearmanr(v7[te], V).statistic)}
    rows = {}
    for sig, s_tr, s_te in (("day 0 (first order)", v0[tr], v0[te]), ("day 7 (first week)", v7[tr], v7[te])):
        c_te, c_tr = calib(s_tr, V_tr, s_te)
        for cap in (None, 0.99, 0.95):
            s = c_te if cap is None else np.minimum(c_te, np.quantile(c_tr, cap))
            rows[f"{sig}, {'no cap' if cap is None else f'capped at p{int(cap * 100)}'}"] = {
                "lift_constant_cpa": lift(s, V), "lift_diminishing": lift(s, V, 0.5),
                "cv_of_values_sent": float(s.std() / s.mean())}
    rows["perfect foresight"] = {"lift_constant_cpa": lift(V, V), "lift_diminishing": lift(V, V, 0.5),
                                 "cv_of_values_sent": float(V.std() / V.mean())}
    res["bids"] = rows
    if money:
        res["money_eur"] = {"mean_first_order": float(v0[te].mean() * EUR), "mean_first_week": float(v7[te].mean() * EUR),
                            "mean_6_month_value": float(V.mean() * EUR),
                            "p99_first_order": float(np.quantile(v0[te], 0.99) * EUR)}
    say(f"## {name}: {te.sum():,} new customers acquired 2019-10-01 .. 2020-03-24\n")
    say(f"The first order is {res['first_order_share_of_value']:.0%} of 6-month value, the first week "
        f"{res['first_week_share_of_value']:.0%}; {res['repeat_within_7_days']:.1%} buy again within 7 days. Rank "
        f"correlation with 6-month value: day 0 {res['spearman_day0']:.3f}, day 7 {res['spearman_day7']:.3f}.\n")
    say("| conversion value sent (calibrated E[6-month value]) | value per krone, constant CPA | with diminishing returns | spread of values (CV) |\n|---|---|---|---|")
    for k, r in rows.items():
        say(f"| {k} | {r['lift_constant_cpa']:.2f}× | {r['lift_diminishing']:.2f}× | {r['cv_of_values_sent']:.2f} |")
    if money:
        m = res["money_eur"]
        say(f"\nMoney: mean first order €{m['mean_first_order']:.0f}, first week €{m['mean_first_week']:.0f}, 6-month "
            f"value €{m['mean_6_month_value']:.0f}; the 99th percentile first order is €{m['p99_first_order']:.0f}.\n")
    say("")
    return res


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    say("# C98: the conversion value for value-based bidding\n")
    out = {"hm": run("H&M (all channels)", cp._load("full"), False)}
    cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
    cp.CACHE = os.path.join(HERE, ".cache", "villoid")
    out["villoid"] = run("Villoid replica (online)", cp._load("full"), True)
    save("c98", out)
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
