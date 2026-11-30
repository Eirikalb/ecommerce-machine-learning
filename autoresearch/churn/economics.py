"""C18: who-to-target economics. Expected contribution saved per 1,000 contacts at assumed win-back rates.

For a list of the top 5% of the base by a ranking, per 1,000 contacts and averaged over the test windows:
  churners      : listed customers who did not buy in the horizon (from the real outcome)
  value at risk : their trailing-180-day spend x horizon / 180 (what a normal period would have brought)
  saved         : win-back rate x value at risk x gross margin (win-back = share of contacted churners kept)
  voucher cost  : with a voucher of VOUCHER x one basket, every listed customer who buys redeems it: all
                  non-churners (they buy anyway) and the won-back churners
  net           : saved - voucher cost; break-even = the win-back rate where net = 0
Money is in "baskets": the base's mean spend per purchase day (H&M prices in the data are rescaled), and in EUR
with an assumed basket of EUR BASKET_EUR. Assumptions are flags.

usage: economics.py [--margin 0.5] [--voucher 0.10] [--basket-eur 40] [--budget 0.05] [--out analysis_economics.md]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

RATES = (0.05, 0.10, 0.20)
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def lists(p, trail, R, rng):
    return {"expected lost value (model)": p * trail, "P(churn) only": p, "recency": R,
            "top trailing spend": trail, "random": rng.random(len(p))}


def per_1000(y, lost, basket, sel):
    k = len(sel)
    c = y[sel] == 1
    return {"churners": 1000 * c.mean(), "risk": 1000 * lost[sel][c].sum() / k,
            "basket_nc": 1000 * basket[sel][~c].sum() / k, "basket_c": 1000 * basket[sel][c].sum() / k,
            "cover": lost[sel].sum() / lost.sum()}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--margin", type=float, default=0.5)
    a.add_argument("--voucher", type=float, default=0.10)
    a.add_argument("--voucher-eur", type=float, default=5.0)
    a.add_argument("--tag6", default="c14c")
    a.add_argument("--basket-eur", type=float, default=40.0)
    a.add_argument("--budget", type=float, default=0.05)
    a.add_argument("--out", default="")
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    a.add_argument("--eur-per-unit", type=float, default=0.0, help="fixed price scale instead of basket = EUR 40")
    x = a.parse_args()
    cp._watchdog(580)
    x.tag = "best"
    if x.data == "villoid":                # C72: the replica, its own model dumps; no 6-month dumps there
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
        x.tag, x.tag6 = "villoid", "none"
    tx = cp._load("full")
    rng = np.random.default_rng(0)
    horizons = {"56 days": [], "6 months": []}
    unit, sizes = [], []
    for d in cp.TEST_DATES + ["2020-03-24"]:
        T = cp.day(d)
        f56 = os.path.join(HERE, ".cache", "dumps", f"{x.tag}_full_{d}_s0.npz")
        f6 = os.path.join(HERE, ".cache", "dumps6", f"{x.tag6}_{d}_s0.npz")
        for hname, f in (("56 days", f56), ("6 months", f6)):
            if not os.path.exists(f):
                continue
            z = np.load(f)
            ids = z["ids"]
            R, F, M = cp.rfm_features(tx, T, ids)
            trail, F = M.astype(np.float64), F.astype(np.float64)
            basket = trail / np.maximum(F, 1)
            B = trail.sum() / F.sum()                      # the base's mean spend per purchase day
            if hname == "56 days":
                y, _ = cp._outcome(tx, T, ids)
                p, h = z["p_final"], cp.HORIZON
                unit.append(B)
                sizes.append(int(np.ceil(x.budget * len(ids))))
            else:                                          # 6-month dumps carry their own outcome
                y, p, h = z["y"], z["p"], 182
            if x.eur_per_unit:                             # money at a fixed scale: values stay in data units
                B = 1.0
            y = y.astype(np.int8)
            lost = y * trail * h / cp.LOOKBACK
            k = int(np.ceil(x.budget * len(ids)))
            row = {}
            for name, s in lists(p, trail, R, rng).items():
                r = per_1000(y, lost / B, basket / B, np.argsort(-s, kind="mergesort")[:k])
                row[name] = r
            horizons[hname].append((d, row))
    eur = x.eur_per_unit or x.basket_eur
    scale = (f"prices at a fixed scale of EUR {x.eur_per_unit:,.0f} per data unit (= {x.eur_per_unit * 11.5:,.0f} NOK at "
             f"11.5 NOK/EUR; mean basket EUR {x.eur_per_unit * np.mean(unit):.0f})" if x.eur_per_unit else
             f"one basket = the base's mean spend per purchase day (data units {np.mean(unit):.4f}; EUR {eur:.0f} "
             "assumed)")
    say(f"# C18: contribution saved per 1,000 contacts (list = top {x.budget:.0%} of the base"
        + (f"; Villoid replica, {np.mean(sizes):,.0f} contacts per wave" if x.data == "villoid" else "") + ")\n")
    say(f"Assumptions: gross margin {x.margin:.0%} on recovered spend; {scale}. Value at risk = trailing-180-day spend × "
        "horizon/180 of the listed customers who churned. Win-back rate = share of contacted would-be churners "
        "kept by the contact; it must be measured with a holdout. Three offers: a message with no incentive "
        f"(cost ~0), a fixed EUR {x.voucher_eur:.0f} voucher and a {x.voucher:.0%}-of-one-basket voucher; a voucher "
        "is redeemed by every listed customer who buys, i.e. all non-churners (who would have bought anyway) and "
        "the won-back churners. Means over the test windows (56 days: 6 windows; 6 months: 4).\n")
    for hname, rows in horizons.items():
        if not rows:
            continue
        say(f"## Horizon {hname}: net contribution per 1,000 contacts, EUR\n")
        say("| list | churners per 1,000 | value at risk per 1,000 (EUR) | share of all value at risk | "
            + " | ".join(f"message, {w:.0%}" for w in RATES) + " | "
            + " | ".join(f"EUR {x.voucher_eur:.0f} voucher, {w:.0%}" for w in RATES)
            + f" | break-even win-back: EUR {x.voucher_eur:.0f} / {x.voucher:.0%} voucher |")
        say("|---|---|---|---|" + "---|" * (2 * len(RATES)) + "---|")
        names = list(rows[0][1])
        for name in names:
            m = {k: np.mean([r[1][name][k] for r in rows]) for k in rows[0][1][name]}
            saved = lambda w: eur * w * m["risk"] * x.margin                                 # noqa: E731
            fixed = lambda w: x.voucher_eur * (1000 - m["churners"] + w * m["churners"])     # noqa: E731
            den_f = eur * m["risk"] * x.margin - x.voucher_eur * m["churners"]
            be_f = x.voucher_eur * (1000 - m["churners"]) / den_f if den_f > 0 else float("inf")
            den_p = m["risk"] * x.margin - x.voucher * m["basket_c"]
            be_p = x.voucher * m["basket_nc"] / den_p if den_p > 0 else float("inf")
            say(f"| {name} | {m['churners']:.0f} | {eur * m['risk']:,.0f} | {m['cover']:.1%} | "
                + " | ".join(f"{saved(w):+,.0f}" for w in RATES) + " | "
                + " | ".join(f"{saved(w) - fixed(w):+,.0f}" for w in RATES) + f" | {be_f:.1%} / {be_p:.1%} |")
        say()
    power(tx, x)
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


def power(tx, x):
    """Holdout size: customers per arm to detect a win-back rate w on the value-ranked 5% list (two-sided 5%,
    80% power). On the churn rate: churn p -> p (1 - w). On spend: the next-56-day spend rises by
    w x (mean value at risk of a listed churner) x churn rate, against the spread of the list's actual spend."""
    z = 1.959964 + 0.841621
    ps, mus, sds = [], [], []
    for d in cp.TEST_DATES:
        T = cp.day(d)
        zz = np.load(os.path.join(HERE, ".cache", "dumps", f"{x.tag}_full_{d}_s0.npz"))
        ids, p = zz["ids"], zz["p_final"]
        trail = cp.trailing_spend(tx, T, ids).astype(np.float64)
        top = np.argsort(-p * trail, kind="mergesort")[:int(np.ceil(x.budget * len(ids)))]
        y, spend = cp._outcome(tx, T, ids[top])
        ps.append(y.mean())
        mus.append((trail[top] * y)[y == 1].mean() * cp.HORIZON / cp.LOOKBACK)
        sds.append(spend.astype(np.float64).std())
    p0, lost, sd = float(np.mean(ps)), float(np.mean(mus)), float(np.mean(sds))
    say("## Holdout size for measuring the win-back (value-ranked 5% list)\n")
    say(f"List churn rate {p0:.1%}; two-sided 5% test, 80% power; customers per arm (treated and holdout).\n")
    say("| win-back rate | churn rate treated | per arm, on the churn rate | per arm, on 56-day spend |")
    say("|---|---|---|---|")
    for w in RATES:
        p1 = p0 * (1 - w)
        n_rate = z ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p0 - p1) ** 2
        delta = w * p0 * lost
        n_val = 2 * z ** 2 * sd ** 2 / delta ** 2
        say(f"| {w:.0%} | {p1:.1%} | {n_rate:,.0f} | {n_val:,.0f} |")
    say("\nThe spend test needs far more customers than the churn-rate test: spend is very spread out. Measure the "
        "win-back on the churn rate, then convert to money with the list's value at risk.")


if __name__ == "__main__":
    main()
