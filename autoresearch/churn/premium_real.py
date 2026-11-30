"""C146: a realistic premium scenario. The premium-shaped bases (C113: basket x1.5 and purchase gap x1.6; strong:
x2 and x2.5), scored on 6 months (C125's model and waves: seven 4-weekly dates 2019-09-24 .. 2020-03-10, 182-day
windows, 28-day cap, 10% holdout, annualised x 52/28), with:
  consent    email only to customers with the newsletter flag (C121's proxy)
  channels   email EUR 0.002; the unconsented by paid social at EUR 1 or not at all (C118 / C121)
  returns    value net of 35% (C119)
Each wave lists every eligible customer whose expected lost value x win-back x 50% pays for the channel's cost
(C121's threshold rule); the day-14 nudge goes to whoever the channel reaches where it pays. Sample 0 only: the
premium bases were built from it. The same on the standard replica's 6-month scores, and C121's five-sample 56-day
figures, for comparison.

usage: premium_real.py run | report
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import annual as an  # noqa: E402
import annual6 as a6  # noqa: E402

DIR = os.path.join(HERE, ".cache", "premium_real")
SOCIAL = 1.0


def waves(data):
    d = a6.setup(data)
    W, allc = [], set()
    for T in a6.DATES:
        z = np.load(os.path.join(d, f"{cp.date(T)}.npz"))
        W.append({"T": T, "ids": z["ids"].astype(np.int64),
                  "elv": z["p"] * z["trail"] * a6.H6 / cp.LOOKBACK * (1 - an.RET),
                  "y": z["y"], "rate": z["trail"].astype(np.float64) / cp.LOOKBACK * (1 - an.RET)})
        allc |= set(map(int, z["ids"]))
    cids = np.array(sorted(allc))
    hm = dict(zip(cids, an.holdout_arm(cids)))
    for w in W:
        w["hold"] = np.array([hm[int(c)] for c in w["ids"]])
    return W


def nudge6(tx):
    """annual6.programme's day-14 nudge base over the same 28 weeks, valued over 6 months."""
    H6 = a6.H6
    last = int(tx.day.max())
    key = tx.cid.astype(np.int64) * 2048 + tx.day
    o = np.argsort(key, kind="stable")
    ks = key[o]
    st = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
    ek = ks[st]
    es = np.add.reduceat(tx.price[o].astype(np.float64), st)
    ec, ed = ek // 2048, ek % 2048
    cs = np.concatenate([[0.0], np.cumsum(es)])
    i0 = np.flatnonzero(np.searchsorted(ek, ec * 2048, side="left") == np.arange(len(ek)))
    c, f0 = ec[i0], ed[i0]
    nx = np.minimum(i0 + 1, len(ek) - 1)
    second = np.where((i0 + 1 < len(ek)) & (ec[nx] == c), ed[nx], 1 << 20)
    dn = f0 + an.NUDGE_DAY
    wait = (f0 >= an.BURN) & (second > dn)
    buy = wait & (second <= dn + H6)
    a = np.searchsorted(ek, c * 2048 + dn, side="right")
    v182 = cs[np.searchsorted(ek, c * 2048 + dn + H6, side="right")] - cs[a]
    V = float(v182[buy & (dn + H6 <= last)].mean())
    iy = wait & (dn >= a6.DATES[0]) & (dn < a6.DATES[-1] + 28) & (dn + H6 <= last)
    hold = an.holdout_arm(c[iy])
    return {"c": c[iy][~hold], "d": dn[iy][~hold], "buy": buy[iy][~hold]}, V


def run():
    os.makedirs(DIR, exist_ok=True)
    an.H = a6.H6
    scale = 52 / 28
    out = {}
    for data in a6.DATA:
        W = waves(data)
        tx = cp._load("full")
        flag = an.consent_flag()
        nb, V = nudge6(tx)
        nbf = flag[np.minimum(nb["c"], len(flag) - 1)]
        lo, hi = cp.day(an.T0), cp.day(an.T0) + 364
        a2, b2 = np.searchsorted(tx.day, [lo, hi])
        rev_net = float(tx.price[a2:b2].astype(np.float64).sum() * an.EUR) * (1 - an.RET)
        r = {"flag_share": float(np.mean([flag[w["ids"]].mean() for w in W])), "revenue_net": rev_net}
        for social in (None, SOCIAL):
            for wb in an.WINBACK:
                tf = an.EMAIL / (wb * an.MARGIN) / an.EUR
                tu = social / (wb * an.MARGIN) / an.EUR if social else np.inf
                for w in W:
                    w["thr"] = np.where(flag[w["ids"]], tf, tu)
                L, _ = an.run_cadence(W, 1, None, 28, thr="per")
                risk, _, _ = an.no_overlap(L)
                tr = L[L.treated]
                fl = flag[tr.cid.values]
                ml = wb * an.MARGIN * risk * an.EUR - an.EMAIL * fl.sum() - (social or 0) * (~fl).sum()
                both = an.on_list(nb, L)
                pc = wb * an.MARGIN * (1 - nb["buy"].mean()) * V * (1 - an.RET) * an.EUR
                mn = 0.0
                for grp, c_ in ((nbf, an.EMAIL), (~nbf, social)):
                    if c_ is None or pc <= c_:
                        continue
                    k = grp & ~both
                    mn += wb * an.MARGIN * float((~nb["buy"][k]).sum()) * V * (1 - an.RET) * an.EUR - c_ * int(k.sum())
                tot = (ml + mn) * scale
                r[f"{'social' if social else 'email'}|{int(wb * 100)}"] = {"margin": tot, "share_net": tot / rev_net}
        out[data] = r
        print(f"{data}: flagged {r['flag_share']:.1%}; " + "; ".join(
            f"{k} {v['share_net']:.2%}" for k, v in r.items() if "|" in k), flush=True)
    json.dump(out, open(os.path.join(DIR, "run.json"), "w"), indent=1)


def report(out_md=os.path.join(HERE, "analysis_premium_real.md")):
    R = json.load(open(os.path.join(DIR, "run.json")))
    P = json.load(open(os.path.join(HERE, ".cache", "annual6", "programme.json")))
    C = json.load(open(os.path.join(HERE, ".cache", "annual", "consent.json")))
    S = json.load(open(os.path.join(HERE, ".cache", "annual", "combined.json")))
    ss = sorted(C)
    lab = {"villoid": "standard replica", "villoid_premium": "premium-shaped (basket ×1.5, gap ×1.6)",
           "villoid_premium2": "strong premium (×2, ×2.5)"}
    out = []
    say = out.append
    say("# C146: a realistic premium scenario")
    say("")
    say("The programme's margin a year as a share of net revenue, at 5 / 10 / 20% win-back. It is a 4-weekly list "
        "plus the day-14 nudge, value net of 35% returns, 50% margin. With consent (C121's proxy), email at €0.002 "
        "goes only to the flagged, and the unconsented get paid social at €1 or nothing; each wave lists whoever "
        "pays for the channel. The premium bases are scored on 6 months (C125), one sample each.")
    say("")
    say("| base | scoring | everyone reachable, messages free (5% list) | consent, email only | consent + paid social €1 |")
    say("|---|---|---|---|---|")
    g = lambda k: [np.mean([C[s][f"{k}|{wb}"]["share_net"] for s in ss]) for wb in (5, 10, 20)]   # noqa: E731
    std56 = [np.mean([S[s][f"combined56_margin_{wb}_share_rev"] for s in ss]) for wb in (5, 10, 20)]
    fmt = lambda v: " / ".join(f"{x:.2%}" for x in v)   # noqa: E731
    say(f"| standard replica, five samples | 56 days (C112, C121) | {fmt(std56)} | {fmt(g('flagged only'))} | "
        f"{fmt(g('social 1'))} |")
    summ = {"std56": {"reach": std56, "email": g("flagged only"), "social": g("social 1")}}
    for data in a6.DATA:
        r = R[data]
        ev = [P[data][f"share_net_{wb}"] for wb in (5, 10, 20)]
        em = [r[f"email|{wb}"]["share_net"] for wb in (5, 10, 20)]
        so = [r[f"social|{wb}"]["share_net"] for wb in (5, 10, 20)]
        say(f"| {lab[data]}, sample 0 | 6 months (C125) | {fmt(ev)} | {fmt(em)} | {fmt(so)} |")
        summ[data] = {"reach": ev, "email": em, "social": so, "flag_share": r["flag_share"],
                      "margin_social_10": r["social|10"]["margin"], "margin_email_10": r["email|10"]["margin"]}
    say("")
    p1, p2, sd = summ["villoid_premium"], summ["villoid_premium2"], summ["villoid"]
    say(f"- **With consent and costs, at 10% win-back, the share of net revenue (email only to paid social added) is:**")
    say(f"  - premium-shaped base: {p1['email'][1]:.2%} to {p1['social'][1]:.2%};")
    say(f"  - strong premium: {p2['email'][1]:.2%} to {p2['social'][1]:.2%};")
    say(f"  - standard replica, same 6-month scoring: {sd['email'][1]:.2%} to {sd['social'][1]:.2%};")
    say(f"  - standard replica, C121's 56-day scoring over five samples: {summ['std56']['email'][1]:.2%} to "
        f"{summ['std56']['social'][1]:.2%}.")
    say(f"- **Consent is the main limit.** With email only to the {p1['flag_share']:.0%} who consent, the premium "
        f"base keeps {p1['email'][1] / p1['reach'][1]:.0%} of what a 5% list to everyone would earn "
        f"({p1['reach'][1]:.2%}).")
    say("- **Paid social helps more on a premium base.** It adds "
        f"{p1['social'][1] - p1['email'][1]:+.2%} there against {sd['social'][1] - sd['email'][1]:+.2%} on the "
        "standard one, because more unconsented customers are worth a €1 contact. That gain rests on win-back "
        "holding for every customer the threshold list reaches, as in C118. It is a ceiling, not a forecast.")
    say(f"- **For the case page:** about 0.9–1.3% of net revenue for a standard online base (C121, five samples) and "
        f"{p1['email'][1]:.1%}–{p1['social'][1]:.1%} for a premium-shaped one (one sample), at 10% win-back. The "
        "win-back rate is still assumed.")
    say("")
    json.dump(summ, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "report"])
    x = a.parse_args()
    cp._watchdog(585)
    run() if x.cmd == "run" else report()


if __name__ == "__main__":
    main()
