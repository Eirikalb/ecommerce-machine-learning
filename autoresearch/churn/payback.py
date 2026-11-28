"""C70: cohort payback curves for acquisition budgets.

Cumulative gross margin per new customer by month since the first order (months 1-12, 30.4-day months, first order
included), by acquisition quarter and first-order channel, and the payback month at assumed acquisition costs (CAC)
of 100 / 200 / 400 NOK: the first month where the average customer's cumulative margin reaches the CAC.

Money: H&M prices in the data are rescaled. ASSUMPTION: 1 data price unit = NOK_PER_UNIT NOK (default 4,700), which
makes the mean basket (spend per purchase day) about 460 NOK = EUR 40 at 11.5 NOK/EUR, the basket used in the
retention tables; the script prints the implied mean item price. Gross margin 50% of spend (flag).

Value-based bidding (C50): for the 12-month test cohorts of newcust.py, the acquired mix changes when bids follow the
predicted 6-month value E (Tweedie). Constant cost per acquisition: each customer type is bought in proportion to
its bid, so the curve is the E-weighted mean and the CAC stays c. Diminishing returns (acquisitions grow with
spend^0.5): weights E^0.5 and a higher average CAC, c / mean((E / mean E)^0.5). "Top 20% only": bid only for the
predicted top 20% at the same CAC.

usage: payback.py [--data hm|villoid] [--nok-per-unit 4700] [--margin 0.5] [--out analysis_payback.md]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

MONTH = 365.25 / 12
CACS = (100, 200, 400)
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def curves(D, ids, months=12):
    """Cumulative spend (data units) per customer at the end of months 1..months since the first order."""
    f = D.first[ids].astype(np.int64)
    w = D.tx.between(int(f.min()), int(f.max()) + int(np.ceil(months * MONTH)) + 1)
    pos = np.full(len(D.first), -1, np.int64)
    pos[ids] = np.arange(len(ids))
    p = pos[w.cid]
    k = p >= 0
    p, dy, pr = p[k], w.day[k].astype(np.int64), w.price[k].astype(np.float64)
    m = ((dy - f[p]) // MONTH).astype(np.int64)
    ok = (m >= 0) & (m < months)
    C = np.bincount(p[ok] * months + m[ok], weights=pr[ok], minlength=len(ids) * months).reshape(len(ids), months)
    return np.cumsum(C, axis=1)


def payback(curve, cac):
    hit = np.nonzero(curve >= cac)[0]
    return f"{hit[0] + 1}" if len(hit) else f"> {len(curve)}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    a.add_argument("--nok-per-unit", type=float, default=4700.0)
    a.add_argument("--margin", type=float, default=0.5)
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    t0 = time.time()
    import newcust as nc
    if x.data == "villoid":
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
        nc.STORE = nc.STORE + "_villoid"
    D = nc.Data()
    nok = x.nok_per_unit * x.margin                          # NOK of gross margin per data unit of spend
    end = int(D.tx.day.max()) + 1
    item = float(D.tx.price.mean()) * x.nok_per_unit
    say(f"# C70: cohort payback curves ({'Villoid replica' if x.data == 'villoid' else 'H&M'})\n")
    say(f"Scale assumption: 1 data price unit = {x.nok_per_unit:,.0f} NOK (mean item {item:,.0f} NOK; chosen so the "
        f"mean basket is ~460 NOK = EUR 40). Gross margin {x.margin:.0%} of spend. Month = 30.4 days from the first "
        "order; the first order is in month 1.\n")
    segs = []
    for q, lo, hi in (("2019 Q1", "2019-01-01", "2019-04-01"), ("2019 Q2", "2019-04-01", "2019-07-01"),
                      ("2019 Q3", "2019-07-01", "2019-09-22"), ("2019 Q4", "2019-10-01", "2020-01-01"),
                      ("2020 Q1", "2020-01-01", "2020-04-01")):
        ids = D.cohort(cp.day(lo), cp.day(hi))
        months = int(min(12, (end - cp.day(hi)) // MONTH))
        if months < 3 or not len(ids):
            continue
        cur = curves(D, ids, months)
        names, X, _, _ = D.feats(ids)
        online = X[:, names.index("online")] >= 0.5
        segs.append((q, "all", len(ids), cur.mean(0) * nok))
        if x.data == "hm":
            segs.append((q, "first order online", int(online.sum()), cur[online].mean(0) * nok))
            segs.append((q, "first order in store", int((~online).sum()), cur[~online].mean(0) * nok))
        print(f"  {q}: {len(ids)} new customers, {months} months, {time.time() - t0:.0f}s", flush=True)
    show = [1, 2, 3, 6, 9, 12]
    say("## Cumulative gross margin per new customer (NOK) and payback month\n")
    say("| acquired | first order | new customers | " + " | ".join(f"month {m}" for m in show) + " | " +
        " | ".join(f"payback at CAC {c}" for c in CACS) + " |")
    say("|---|---|---|" + "---|" * (len(show) + len(CACS)))
    for q, seg, n, cur in segs:
        cells = [f"{cur[m - 1]:,.0f}" if m <= len(cur) else "" for m in show]
        say(f"| {q} | {seg} | {n:,} | " + " | ".join(cells) + " | " + " | ".join(payback(cur, c) for c in CACS) + " |")
    # value-based bidding on the C50 12-month cohorts
    store = nc.STORE + "_extra" if os.path.exists(nc.STORE + "_extra") else nc.STORE
    rows = []
    for A in ("2019-07-02", "2019-08-27"):
        f = os.path.join(store, f"{A}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        ids = D.cohort(cp.day(A), cp.day(A) + 28)
        E = z["s_mon"]
        assert len(E) == len(ids), (len(E), len(ids))
        cur = curves(D, ids, 12) * nok
        w = np.maximum(E, 1e-9) / np.maximum(E, 1e-9).mean()
        wf = np.maximum(z["s_fb"], 1e-9) / np.maximum(z["s_fb"], 1e-9).mean()     # E[V | order value] (ROAS)
        top = np.argsort(-E, kind="mergesort")[:int(np.ceil(0.2 * len(E)))]
        pol = {"flat bids": (cur.mean(0), 1.0),
               "bids ∝ order value (ROAS), constant CAC": ((wf[:, None] * cur).sum(0) / wf.sum(), 1.0),
               "bids ∝ predicted value, constant CAC": ((w[:, None] * cur).sum(0) / w.sum(), 1.0),
               "bids ∝ predicted value, diminishing returns": (((w ** 0.5)[:, None] * cur).sum(0) / (w ** 0.5).sum(),
                                                               1.0 / (w ** 0.5).mean()),
               "bid only for the predicted top 20%": (cur[top].mean(0), 1.0)}
        rows.append((A, len(ids), pol, float(np.std(E) / max(np.mean(E), 1e-9))))
    if rows:
        say("\n## Payback with value-based bids (C50's predicted 6-month value; 12-month cohorts)\n")
        say("Diminishing returns raise the average cost per acquired customer (the CAC column is multiplied by the "
            "factor shown).\n")
        say("| cohort (customers) | bidding | margin month 3 | month 6 | month 12 | CAC factor | " +
            " | ".join(f"payback at CAC {c}" for c in CACS) + " |")
        say("|---|---|---|---|---|---|" + "---|" * len(CACS))
        for A, n, pol, cv in rows:
            for nm, (cur, fac) in pol.items():
                say(f"| {A} ({n:,}) | {nm} | {cur[2]:,.0f} | {cur[5]:,.0f} | {cur[11]:,.0f} | {fac:.2f} | " +
                    " | ".join(payback(cur, c * fac) for c in CACS) + " |")
            if cv < 1e-6:
                say(f"| {A} | (the model's predictions are constant here: too few training customers) | | | | | |"
                    + " |" * (len(CACS) - 1))
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")
    print(f"done in {time.time() - t0:.0f}s, peak {max(cp._PEAK[0], cp._rss_gb()):.2f} GB")


if __name__ == "__main__":
    main()
