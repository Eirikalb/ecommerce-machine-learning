"""C71: promotion-responsive customers and voucher targeting.

Discount flag: an item is bought at a discount if its price is below 95% of the article's median price over the 8
weeks before the week of the purchase (the 5% tolerance ignores rounding noise; an article with no sales in those
8 weeks is never flagged). Responsiveness of a customer at T: the share of their items in the 365 days before T
bought at a discount.
Population: the value-ranked retention list (top 5% of the base by the model's expected lost value at T).
Reported: the win-back rate (a purchase in the 56 days after T) by responsiveness tercile, per date, next to the
market's discount share in those 56 days; the weekly return hazard by tercile in discount-heavy vs light weeks
(weeks above / below the median market discount share over all weeks); and the share of the first return basket
bought at a discount.

usage: promo.py [--data hm|villoid] [--out analysis_promo.md]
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


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def discount_flags(tx, aid):
    """Bool per transaction row: price < 0.95 x the article's median price in the 56 days before its week."""
    ai = np.searchsorted(aid, tx.art)
    flag = np.zeros(len(tx), bool)
    end = int(tx.day.max()) + 1
    for s in range(56, end, 7):
        a0, a1 = np.searchsorted(tx.day, [s - 56, s])
        b0, b1 = np.searchsorted(tx.day, [s, s + 7])
        if b1 <= b0 or a1 <= a0:
            continue
        wa, wp = ai[a0:a1], tx.price[a0:a1]
        o = np.lexsort((wp, wa))
        wa, wp = wa[o], wp[o]
        starts = np.r_[0, np.nonzero(np.diff(wa))[0] + 1]
        cnt = np.diff(np.r_[starts, len(wa)])
        med = np.full(len(aid), np.nan, np.float32)
        med[wa[starts]] = wp[starts + (cnt - 1) // 2]
        m = med[ai[b0:b1]]
        flag[b0:b1] = np.isfinite(m) & (tx.price[b0:b1] < 0.95 * m)
    return flag


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    t0 = time.time()
    tag = "best"
    if x.data == "villoid":
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
        tag = "villoid"
    tx = cp._load("full")
    aid = np.sort(cp._articles().article_id.values.astype(np.int64))
    flag = discount_flags(tx, aid)
    print(f"discount flags: {flag.mean():.1%} of items, {time.time() - t0:.0f}s", flush=True)
    wk_share = {}                                                    # market discount share per week start
    rows, hz = [], {g: {"heavy": [0, 0], "light": [0, 0]} for g in range(3)}
    pend = []
    for d in cp.TEST_DATES:
        T = cp.day(d)
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"{tag}_full_{d}_s0.npz"))
        ids, p = z["ids"], z["p_final"]
        trail = cp.trailing_spend(tx, T, ids).astype(np.float64)
        y, _ = cp._outcome(tx, T, ids)
        top = np.argsort(-p * trail, kind="mergesort")[:int(np.ceil(0.05 * len(ids)))]
        L, yL, pL = ids[top], y[top], p[top]
        order = np.argsort(L)
        L, yL, pL = L[order], yL[order], pL[order]
        n = int(max(tx.cid.max(), L.max())) + 1
        pos = np.full(n, -1, np.int64)
        pos[L] = np.arange(len(L))
        a0, a1 = np.searchsorted(tx.day, [T - 365, T])
        pp = pos[tx.cid[a0:a1]]
        k = pp >= 0
        items = np.bincount(pp[k], minlength=len(L)).astype(np.float64)
        disc = np.bincount(pp[k], weights=flag[a0:a1][k].astype(np.float64), minlength=len(L))
        resp = disc / np.maximum(items, 1)
        terc = np.empty(len(L), np.int64)
        terc[np.argsort(resp, kind="mergesort")] = np.arange(len(L)) * 3 // len(L)
        b0, b1 = np.searchsorted(tx.day, [T, T + 56])
        op = pos[tx.cid[b0:b1]]
        k2 = op >= 0
        od = tx.day[b0:b1][k2].astype(np.int64)
        oc = op[k2]
        of = flag[b0:b1][k2]
        firstday = np.full(len(L), 1 << 20, np.int64)
        np.minimum.at(firstday, oc, od)
        fb = od == firstday[oc]
        fb_disc = np.bincount(oc[fb], weights=of[fb].astype(np.float64), minlength=len(L)) / \
            np.maximum(np.bincount(oc[fb], minlength=len(L)), 1)
        mkt = float(flag[b0:b1].mean())
        for w in range(8):
            s0, s1 = np.searchsorted(tx.day, [T + 7 * w, T + 7 * w + 7])
            wk_share[(d, w)] = float(flag[s0:s1].mean())
        r = {"window": d, "n": len(L), "mkt": mkt, "back": float((yL == 0).mean())}
        for g in range(3):
            m = terc == g
            r[f"resp{g}"] = float(resp[m].mean())
            r[f"back{g}"] = float((yL[m] == 0).mean())
            r[f"pred{g}"] = float(1 - pL[m].mean())                 # the model's predicted win-back (1 - P(churn))
            r[f"items{g}"] = float(items[m].mean())
            r[f"fbdisc{g}"] = float(fb_disc[m & (yL == 0)].mean())
        rows.append(r)
        pend.append((d, terc, firstday, T))
        print(f"  {d}: list {len(L)}, market discount share {mkt:.1%}, {time.time() - t0:.0f}s", flush=True)
    cut = np.median(list(wk_share.values()))
    for d, terc, firstday, T in pend:
        wk = np.where(firstday < (1 << 20), (firstday - T) // 7, 99)
        for w in range(8):
            heavy = "heavy" if wk_share[(d, w)] > cut else "light"
            at_risk = wk >= w
            for g in range(3):
                m = (terc == g) & at_risk
                hz[g][heavy][0] += int((wk[m] == w).sum())
                hz[g][heavy][1] += int(m.sum())
    say(f"# C71: promotion-responsive customers ({'Villoid replica' if x.data == 'villoid' else 'H&M'})\n")
    say("Discount = price below 95% of the article's median price in the 8 weeks before the week of purchase; "
        f"{flag.mean():.1%} of all items. Responsiveness = a customer's share of items bought at a discount in the "
        "year before T. Population: the value-ranked 5% retention list; terciles of responsiveness within the list.\n")
    say("| date | list | market discount share, next 56 days | responsiveness low / mid / high (mean share) | "
        "win-back rate low / mid / high | first return basket at a discount, low / mid / high |")
    say("|---|---|---|---|---|---|")
    for r in rows:
        say(f"| {r['window']} | {r['n']:,} | {r['mkt']:.1%} | {r['resp0']:.0%} / {r['resp1']:.0%} / {r['resp2']:.0%} |"
            f" {r['back0']:.1%} / {r['back1']:.1%} / {r['back2']:.1%} | {r['fbdisc0']:.0%} / {r['fbdisc1']:.0%} / "
            f"{r['fbdisc2']:.0%} |")
    m = lambda k: np.mean([r[k] for r in rows])                              # noqa: E731
    say(f"| mean | | {m('mkt'):.1%} | {m('resp0'):.0%} / {m('resp1'):.0%} / {m('resp2'):.0%} | {m('back0'):.1%} / "
        f"{m('back1'):.1%} / {m('back2'):.1%} | {m('fbdisc0'):.0%} / {m('fbdisc1'):.0%} / {m('fbdisc2'):.0%} |")
    say(f"\nThe model already expects most of the difference: predicted win-back (1 − P(churn)) low / mid / high "
        f"{m('pred0'):.1%} / {m('pred1'):.1%} / {m('pred2'):.1%} vs actual {m('back0'):.1%} / {m('back1'):.1%} / "
        f"{m('back2'):.1%}. Items in the year before T: {m('items0'):.1f} / {m('items1'):.1f} / {m('items2'):.1f}.")
    say(f"\n## Weekly return rate (first return in the week, of those still away), discount-heavy vs light weeks\n")
    say(f"Heavy week = market discount share above the median week ({cut:.1%}).\n")
    say("| responsiveness tercile | light weeks | heavy weeks | heavy ÷ light |\n|---|---|---|---|")
    for g, lab in enumerate(("low", "mid", "high")):
        hl = hz[g]["light"][0] / max(hz[g]["light"][1], 1)
        hh = hz[g]["heavy"][0] / max(hz[g]["heavy"][1], 1)
        say(f"| {lab} | {hl:.2%} | {hh:.2%} | {hh / max(hl, 1e-9):.2f} |")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")
    print(f"done in {time.time() - t0:.0f}s, peak {max(cp._PEAK[0], cp._rss_gb()):.2f} GB")


if __name__ == "__main__":
    main()
