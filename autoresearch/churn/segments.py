"""C76: interpretable customer segments.

Rules, applied in order (each customer in one segment), at each test date T over the customers active in the 180
days before T; features from the 365 days before T:
  1 new                  first purchase less than 90 days before T
  2 one-off              one purchase day in the year (and not new)
  3 loyal, full price    6+ purchase days in the year, under 30% of items bought at a discount
  4 loyal, deal-seeking  6+ purchase days, 30%+ at a discount
  5 occasional, lapsing  2-5 purchase days, the last one 60+ days before T
  6 occasional, active   2-5 purchase days, the last one within 60 days
  (a "family" rule, half the items in Baby/Children, held ~0% of the online customers and was dropped)
Discount = below 95% of the article's 8-week median price (promo.py). Per segment, averaged over the six dates:
share of customers, of trailing-180-day revenue and of the value at risk (churned in the next 56 days x trailing
spend), churn rate, the model's mean P(churn), trailing spend per customer, basket, discount share, online share.
Money at the fixed scale EUR 409 per data unit (4,700 NOK).

usage: segments.py [--data villoid|hm] [--out analysis_segments.md]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

OUT = []
SEGS = ["new", "one-off", "loyal, full price", "loyal, deal-seeking", "occasional, lapsing", "occasional, active"]
DESC = {"new": "first purchase in the last 90 days", "one-off": "one purchase day in the year",
        "loyal, full price": "6+ purchase days a year, mostly full price",
        "loyal, deal-seeking": "6+ purchase days a year, 30%+ on discount",
        "occasional, lapsing": "2–5 purchase days, none in the last 60 days",
        "occasional, active": "2–5 purchase days, one in the last 60 days"}


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="villoid", choices=["hm", "villoid"])
    a.add_argument("--eur-per-unit", type=float, default=409.0)
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    t0 = time.time()
    tag = "best"
    if x.data == "villoid":
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
        tag = "villoid"
    import promo
    tx = cp._load("full")
    art = cp._articles().sort_values("article_id")
    aid = art.article_id.values.astype(np.int64)
    kids = (art.index_group_name.values == "Baby/Children")
    flag = promo.discount_flags(tx, aid)
    ai = np.searchsorted(aid, tx.art)
    n = int(tx.cid.max()) + 1
    first = np.full(n, 1 << 20, np.int64)
    for s in range(0, len(tx), 4_000_000):
        np.minimum.at(first, tx.cid[s:s + 4_000_000], tx.day[s:s + 4_000_000].astype(np.int64))
    acc = {s: [] for s in SEGS}
    for d in cp.TEST_DATES:
        T = cp.day(d)
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"{tag}_full_{d}_s0.npz"))
        ids, p = z["ids"], z["p_final"]
        y, _ = cp._outcome(tx, T, ids)
        R, F, M = cp.rfm_features(tx, T, ids)
        trail = M.astype(np.float64)
        pos = np.full(n, -1, np.int64)
        pos[ids] = np.arange(len(ids))
        b0, b1 = np.searchsorted(tx.day, [T - 365, T])
        q = pos[tx.cid[b0:b1]]
        k = q >= 0
        q, dy = q[k], tx.day[b0:b1][k].astype(np.int64)
        m = len(ids)
        items = np.bincount(q, minlength=m).astype(np.float64)
        disc = np.bincount(q, weights=flag[b0:b1][k].astype(np.float64), minlength=m) / np.maximum(items, 1)
        kid = np.bincount(q, weights=kids[ai[b0:b1][k]].astype(np.float64), minlength=m) / np.maximum(items, 1)
        onl = np.bincount(q, weights=(tx.ch[b0:b1][k] == 2).astype(np.float64), minlength=m) / np.maximum(items, 1)
        nd = np.bincount(np.unique(q * 1024 + (dy - (T - 400))) // 1024, minlength=m)
        new = (T - first[ids]) < 90
        seg = np.where(new, 0, np.where(nd <= 1, 1, np.where(nd >= 6, np.where(disc < 0.3, 2, 3),
                                                              np.where(R >= 60, 4, 5))))
        lost = y * trail
        for j, s in enumerate(SEGS):
            mm = seg == j
            acc[s].append(dict(cust=mm.mean(), rev=trail[mm].sum() / trail.sum(), var=lost[mm].sum() / lost.sum(),
                               churn=y[mm].mean(), pred=p[mm].mean(), spend=trail[mm].mean() * x.eur_per_unit,
                               basket=(trail[mm].sum() / max(F[mm].sum(), 1)) * x.eur_per_unit,
                               disc=disc[mm].mean(), online=onl[mm].mean(), days=nd[mm].mean(), kids=kid[mm].mean()))
        print(f"  {d}: {m:,} customers, {time.time() - t0:.0f}s", flush=True)
    say(f"# C76: customer segments ({'Villoid replica' if x.data == 'villoid' else 'H&M'})\n")
    say("Rule-based, each active customer in one segment; means over the six test dates. Value at risk = trailing "
        f"spend of the customers who did not buy in the next 56 days. Money at the fixed scale of €{x.eur_per_unit:.0f} "
        "per data unit (4,700 NOK), as in the payback section.\n")
    say("| segment | who | customers | revenue (180 days) | value at risk | churn rate (model) | spend per customer, "
        "180 days | basket | purchase days a year | bought on discount | children's wear | online |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in SEGS:
        g = lambda k: np.mean([r[k] for r in acc[s]])                    # noqa: E731
        say(f"| {s} | {DESC[s]} | {g('cust'):.0%} | {g('rev'):.0%} | {g('var'):.0%} | {g('churn'):.0%} "
            f"({g('pred'):.0%}) | €{g('spend'):,.0f} | €{g('basket'):,.0f} | {g('days'):.1f} | {g('disc'):.0%} | "
            f"{g('kids'):.0%} | {g('online'):.0%} |")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
