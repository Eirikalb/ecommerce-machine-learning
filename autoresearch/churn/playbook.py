"""C78: a segment playbook. For each C76 segment (segments.py rules), the economics of contacting the whole segment.

Per 1,000 customers of a segment, means over the six test dates:
  churners and value at risk per churner (trailing-180-day spend x 56/180)
  message (cost ~0)      contribution = win-back x churners x value at risk x margin, win-back 5% / 10%
  EUR 5 voucher          the same with win-back 10% / 20% (assumed to work twice as well as a message), minus
                         EUR 5 for every customer who buys: all non-churners (who would buy anyway) and the won-back
  break-even win-back of the voucher
  holdout                customers per arm to detect a 10% win-back on the segment's churn rate (two-sided 5%, 80%
                         power) and the number of waves of the segment's size that takes (both arms)
Money at the fixed scale EUR 409 per data unit (4,700 NOK), gross margin 50%.

usage: playbook.py [--data villoid|hm] [--out analysis_playbook.md]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import segments as sg  # noqa: E402

OUT = []
Z = 1.959964 + 0.841621


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="villoid", choices=["hm", "villoid"])
    a.add_argument("--eur-per-unit", type=float, default=409.0)
    a.add_argument("--margin", type=float, default=0.5)
    a.add_argument("--voucher", type=float, default=5.0)
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    tag = "best"
    if x.data == "villoid":
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
        tag = "villoid"
    import promo
    tx = cp._load("full")
    art = cp._articles().sort_values("article_id")
    aid = art.article_id.values.astype(np.int64)
    flag = promo.discount_flags(tx, aid)
    n = int(tx.cid.max()) + 1
    first = np.full(n, 1 << 20, np.int64)
    for s in range(0, len(tx), 4_000_000):
        np.minimum.at(first, tx.cid[s:s + 4_000_000], tx.day[s:s + 4_000_000].astype(np.int64))
    acc = {s: [] for s in sg.SEGS}
    for d in cp.TEST_DATES:
        T = cp.day(d)
        ids = np.load(os.path.join(HERE, ".cache", "dumps", f"{tag}_full_{d}_s0.npz"))["ids"]
        y, _ = cp._outcome(tx, T, ids)
        R, F, M = cp.rfm_features(tx, T, ids)
        trail = M.astype(np.float64) * x.eur_per_unit
        pos = np.full(n, -1, np.int64)
        pos[ids] = np.arange(len(ids))
        b0, b1 = np.searchsorted(tx.day, [T - 365, T])
        q = pos[tx.cid[b0:b1]]
        k = q >= 0
        q, dy = q[k], tx.day[b0:b1][k].astype(np.int64)
        m = len(ids)
        items = np.bincount(q, minlength=m).astype(np.float64)
        disc = np.bincount(q, weights=flag[b0:b1][k].astype(np.float64), minlength=m) / np.maximum(items, 1)
        nd = np.bincount(np.unique(q * 1024 + (dy - (T - 400))) // 1024, minlength=m)
        new = (T - first[ids]) < 90
        seg = np.where(new, 0, np.where(nd <= 1, 1, np.where(nd >= 6, np.where(disc < 0.3, 2, 3),
                                                              np.where(R >= 60, 4, 5))))
        for j, s in enumerate(sg.SEGS):
            mm = seg == j
            c = y[mm] == 1
            acc[s].append(dict(size=int(mm.sum()), p=float(c.mean()),
                               var=float((trail[mm][c] * 56 / 180).mean()) if c.any() else 0.0))
    say(f"# C78: segment playbook ({'Villoid replica' if x.data == 'villoid' else 'H&M'})\n")
    say(f"Per 1,000 customers of the segment, contacting all of them; gross margin {x.margin:.0%}; message win-back "
        f"5% / 10%, €{x.voucher:.0f} voucher win-back 10% / 20% (assumed twice a message's), redeemed by everyone who "
        "buys. Holdout: per arm, to detect a 10% win-back on the churn rate; waves = how many waves of the segment "
        "(both arms) that takes.\n")
    say("| segment | customers per wave | churn | value at risk per churner | message, 5% / 10% | €5 voucher, 10% / "
        "20% | voucher break-even | holdout per arm (10% win-back) | waves |")
    say("|---|---|---|---|---|---|---|---|---|")
    for s in sg.SEGS:
        g = lambda k: np.mean([r[k] for r in acc[s]])                    # noqa: E731
        p, var, size = g("p"), g("var"), g("size")
        ch, nc = 1000 * p, 1000 * (1 - p)
        msg = [w * ch * var * x.margin for w in (0.05, 0.10)]
        vou = [w * ch * var * x.margin - x.voucher * (nc + w * ch) for w in (0.10, 0.20)]
        den = ch * (var * x.margin - x.voucher)
        be = x.voucher * nc / den if den > 0 else float("inf")
        p1 = p * 0.9
        nper = Z ** 2 * (p * (1 - p) + p1 * (1 - p1)) / (p - p1) ** 2
        say(f"| {s} | {size:,.0f} | {p:.0%} | €{var:,.0f} | +€{msg[0]:,.0f} / +€{msg[1]:,.0f} | {vou[0]:+,.0f} / "
            f"{vou[1]:+,.0f} | {'never' if not np.isfinite(be) or be > 1 else f'{be:.0%}'} | {nper:,.0f} | "
            f"{2 * nper / size:.1f} |")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
