"""C99: how long before a retention lift is measurable at Villoid's scale.

A lift = percentage points more of the contacted customers buying again within 56 days (the churn rate falls by
that much). Two-sided 5% test, 80% power: n_control = (1.96 + 0.84)^2 p (1 - p) (1 + n_c / n_t) / lift^2.
Inputs (replica):
  segments   customers and 56-day churn per segment, means over six dates (C78, analysis_playbook.md); a segment is
             contacted whole once every 4 weeks (the 28-day cap)
  value list the weekly 5% list of C96 (about 592 customers, list churn about 0.61; RETENTION_PIPELINE.md)
Designs: a persistent 10% holdout (the operating default) and a 50/50 test run for a fixed period. Weeks = weeks
of campaigns until the control arm is big enough. With a persistent holdout the same customers recur every 4
weeks; their repeated outcomes are correlated, so the weeks below are a lower bound for that design.

usage: measure.py [--out analysis_measure.md]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from case_data import save  # noqa: E402

Z2 = (1.96 + 0.84) ** 2
SEGMENTS = {"new": (1816, 0.84), "one-off": (1900, 0.88), "loyal, full price": (1633, 0.37),
            "loyal, deal-seeking": (872, 0.35), "occasional, lapsing": (2561, 0.73),
            "occasional, active": (2098, 0.66)}
LIST_WEEKLY, LIST_CHURN = 592, 0.61
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def n_control(p, lift, ctrl):
    return Z2 * p * (1 - p) * (1 + ctrl / (1 - ctrl)) / lift ** 2


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="")
    x = a.parse_args()
    res = {"segments": {}, "value_list": {}}
    say("# C99: measurement plan at Villoid's scale\n")
    say("Weeks of campaigns until a lift in the 56-day return rate is detectable (5% two-sided, 80% power).\n")
    say("## Whole segments, each contacted once every 4 weeks\n")
    say("| segment | customers | churn | lift 2 points: 10% holdout / 50-50 | lift 5 points: 10% / 50-50 | lift 10 points: 10% / 50-50 |")
    say("|---|---|---|---|---|---|")
    for s, (N, p) in SEGMENTS.items():
        cells, r = [], {}
        for lift in (0.02, 0.05, 0.10):
            w10 = 4 * n_control(p, lift, 0.10) / (0.10 * N)
            w50 = 4 * n_control(p, lift, 0.50) / (0.50 * N)
            r[f"{int(lift * 100)}pt"] = {"weeks_10pct_holdout": w10, "weeks_50_50": w50}
            cells.append(f"{w10:.0f} / {w50:.0f} weeks")
        res["segments"][s] = {"customers": N, "churn": p, **r}
        say(f"| {s} | {N:,} | {p:.0%} | " + " | ".join(cells) + " |")
    say("\n## The weekly value-ranked list (about 592 a week, each customer at most once per 4 weeks)\n")
    say("| lift | 10% holdout: control needed / weeks | 50-50 for a fixed period: per arm / weeks |\n|---|---|---|")
    for lift in (0.02, 0.05, 0.10):
        nc10 = n_control(LIST_CHURN, lift, 0.10)
        nc50 = n_control(LIST_CHURN, lift, 0.50)
        w10, w50 = nc10 / (0.10 * LIST_WEEKLY), nc50 / (0.50 * LIST_WEEKLY)
        res["value_list"][f"{int(lift * 100)}pt"] = {"control_10pct": nc10, "weeks_10pct": w10, "per_arm_50": nc50,
                                                   "weeks_50": w50}
        say(f"| {int(lift * 100)} points | {nc10:,.0f} / {w10:.0f} weeks | {nc50:,.0f} / {w50:.0f} weeks |")
    save("c99", res)
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
