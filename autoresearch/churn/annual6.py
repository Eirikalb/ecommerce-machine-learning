"""C125: the retention programme scored on 6 months, for the premium-shaped replicas (C113) and the standard one.

score      fit horizon6m.py's 6-month churn model (no purchase in 182 days; training cutoffs every 28 days from
           2019-03-26 whose 182-day outcome ended before T; BG/NBD over 26 weeks) at seven 4-weekly dates T =
           2019-09-24 .. 2020-03-10 (the first date with a training cutoff; all with a full 6-month outcome);
           saves each active customer's P(churn), trailing-180-day spend and 6-month outcome (cache only).
programme  the C112 cadence logic on those dates: a 5% list every 4 weeks by expected lost value (P x trailing spend x
           182/180), a 28-day cap on both arms, a persistent 10% hashed holdout, value at risk = trailing spend / 180 per
           day over the 182-day window if the customer buys nothing in it, each customer-day counted once. Plus the
           day-14 second-purchase nudge for new customers in the same 28 weeks, valued over 6 months: 1[no purchase in
           the 182 days after the nudge] x the mean 6-month spend of those who do buy; customers on both counted on
           the list. Net of an assumed 35% returns, 50% margin, messages free; 28 weeks annualised (x 52 / 28).

usage: annual6.py score <villoid | villoid_premium | villoid_premium2>
       annual6.py programme
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import annual as an  # noqa: E402

H6 = 182
DATES = [cp.day("2019-09-24") + 28 * k for k in range(7)]
DATA = ("villoid", "villoid_premium", "villoid_premium2")
DIR = os.path.join(HERE, ".cache", "annual6")


def setup(data):
    s = data[len("villoid"):]
    cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
    cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")
    d = os.path.join(DIR, data)
    os.makedirs(d, exist_ok=True)
    return d


def score(data):
    d = setup(data)
    import churn_train as ct
    import horizon6m as h6
    ct.TAU_W, ct.PROD_H, ct.DUMP_TAG = H6 / 7.0, H6, ""
    tx = cp._load("full")
    cu, ar = cp._customers("full"), cp._articles()
    t0 = time.time()
    for T in DATES:
        f = os.path.join(d, f"{cp.date(T)}.npz")
        if os.path.exists(f):
            continue
        ctx = h6.Ctx6(tx, T, "full", cu, ar)
        out = ct.fit_predict(ctx)
        ids = ctx.test_ids.astype(np.int32)
        y, _ = h6.outcome(tx, T, ids)
        np.savez(f, ids=ids, p=np.asarray(out["p_churn"], np.float32),
                 trail=cp.trailing_spend(ctx.tx, T, ids).astype(np.float32), y=y)
        print(f"  {data} {cp.date(T)}: {len(ids):,} active, churn6 {y.mean():.3f}, {time.time() - t0:.0f}s", flush=True)


def programme():
    an.H = H6                                  # the annual.py helpers read the window length from this global
    out = {}
    scale = 52 / 28
    for data in DATA:
        d = setup(data)
        files = [os.path.join(d, f"{cp.date(T)}.npz") for T in DATES]
        if not all(os.path.exists(f) for f in files):
            print(f"{data}: not scored yet")
            continue
        W, allc = [], set()
        for T, f in zip(DATES, files):
            z = np.load(f)
            W.append({"T": T, "ids": z["ids"].astype(np.int64),
                      "elv": z["p"] * z["trail"] * H6 / cp.LOOKBACK * (1 - an.RET),
                      "y": z["y"], "rate": z["trail"].astype(np.float64) / cp.LOOKBACK * (1 - an.RET)})
            allc |= set(map(int, z["ids"]))
        cids = np.array(sorted(allc))
        hm = dict(zip(cids, an.holdout_arm(cids)))
        for w in W:
            w["hold"] = np.array([hm[int(c)] for c in w["ids"]])
        L, waves = an.run_cadence(W, 1, 0.05, 28)
        risk, _, _ = an.no_overlap(L)
        tr = int(L.treated.sum())
        # the day-14 nudge over the same 28 weeks, valued over 6 months
        tx = cp._load("full")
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
        iy = wait & (dn >= DATES[0]) & (dn < DATES[-1] + 28) & (dn + H6 <= last)
        hold = an.holdout_arm(c[iy])
        nb = {"c": c[iy][~hold], "d": dn[iy][~hold], "buy": buy[iy][~hold]}
        both = an.on_list(nb, L)
        nudge_risk = float((~nb["buy"][~both]).sum() * V * (1 - an.RET))
        lo, hi = cp.day(an.T0), cp.day(an.T0) + 364
        a2, b2 = np.searchsorted(tx.day, [lo, hi])
        revenue = float(tx.price[a2:b2].astype(np.float64).sum() * an.EUR)
        r = {"waves": len(waves), "list_contacts_year": tr * scale, "nudge_contacts_year": int((~both).sum()) * scale,
             "on_both": int(both.sum()), "V182_eur": V * an.EUR, "list_risk_year_eur": risk * an.EUR * scale,
             "nudge_risk_year_eur": nudge_risk * an.EUR * scale, "revenue_year_eur": revenue,
             "churn6": float(np.mean([w["y"].mean() for w in W])),
             "per_1000_list_eur": risk * an.EUR / max(tr, 1) * 1000}
        for wb in an.WINBACK:
            m = wb * an.MARGIN * (risk + nudge_risk) * an.EUR * scale
            r[f"margin_{int(wb * 100)}"] = m
            r[f"share_gross_{int(wb * 100)}"] = m / revenue
            r[f"share_net_{int(wb * 100)}"] = m / (revenue * (1 - an.RET))
        out[data] = r
        print(f"{data}: churn6 {r['churn6']:.3f}; list {r['list_contacts_year']:,.0f} contacts/yr, net value at risk "
              f"EUR {r['list_risk_year_eur']:,.0f}/yr (EUR {r['per_1000_list_eur']:,.0f} per 1,000); nudge "
              f"{r['nudge_contacts_year']:,.0f}/yr, V182 EUR {V * an.EUR:.0f}, EUR {r['nudge_risk_year_eur']:,.0f}; "
              f"margin at 5/10/20% EUR {r['margin_5']:,.0f} / {r['margin_10']:,.0f} / {r['margin_20']:,.0f} = "
              f"{r['share_net_5']:.2%} / {r['share_net_10']:.2%} / {r['share_net_20']:.2%} of net revenue", flush=True)
    json.dump(out, open(os.path.join(DIR, "programme.json"), "w"), indent=1)


def report(out_md=os.path.join(HERE, "analysis_programme6.md")):
    P = json.load(open(os.path.join(DIR, "programme.json")))
    RT = json.load(open(os.path.join(HERE, ".cache", "annual", "returns_summary.json")))
    lab = {"villoid": "standard replica", "villoid_premium": "premium (basket ×1.5, gap ×1.6)",
           "villoid_premium2": "strong premium (×2, ×2.5)"}
    out = []
    say = out.append
    say("# C125: the programme for a premium-shaped base, scored on 6 months")
    say("")
    say("The 5% value list every 4 weeks (28-day cap on both arms, 10% holdout, each customer-day counted once) and "
        "the day-14 second-purchase nudge, scored on 6 months as C113 recommends for a premium base: churn = no "
        "purchase in 182 days, value at risk over 182 days, the nudge valued at the 6-month spend of those who buy. "
        "Seven 4-weekly dates, 2019-09-24 .. 2020-03-10 (the only stretch with both training and full 6-month "
        "outcomes; it includes Christmas and the January sale), annualised ×52/28. Net of an assumed 35% returns; 50% "
        "margin; messages free; everyone reachable; one sample per base.")
    say("")
    say("| base | 6-month churn | list contacts a year | net value at risk per 1,000 | nudge contacts a year | "
        "margin a year at 5 / 10 / 20% | share of net revenue at 5 / 10 / 20% |")
    say("|---|---|---|---|---|---|---|")
    for d in DATA:
        if d not in P:
            continue
        r = P[d]
        say(f"| {lab[d]} | {r['churn6']:.1%} | {r['list_contacts_year']:,.0f} | €{r['per_1000_list_eur'] / 1000:,.1f}k | "
            f"{r['nudge_contacts_year']:,.0f} | " + " / ".join(f"€{r[f'margin_{w}'] / 1000:,.1f}k" for w in (5, 10, 20))
            + " | " + " / ".join(f"{r[f'share_net_{w}']:.2%}" for w in (5, 10, 20)) + " |")
    say("")
    s, p1, p2 = P["villoid"], P["villoid_premium"], P["villoid_premium2"]
    f35 = RT["flat 35%"]
    say(f"- **Scoring on 6 months hardly changes the standard case:** €{s['margin_10'] / 1000:,.1f}k a year at 10% "
        f"({s['share_net_10']:.2%} of net revenue) against €{f35['combined_10'] / 1000:,.1f}k "
        f"({f35['share_net_10']:.2%}) on 56 days with the same returns (C119, the full Aug 2019 – Jul 2020 year; this "
        "run annualises Sep – Mar, so part of the gap is season).")
    say(f"- **A premium-shaped base is worth more:** €{p1['margin_10'] / 1000:,.1f}k and €{p2['margin_10'] / 1000:,.1f}k a "
        f"year at 10% ({p1['share_net_10']:.2%} and {p2['share_net_10']:.2%} of net revenue), because each contact "
        f"carries more value (€{p1['per_1000_list_eur'] / 1000:,.0f}k and €{p2['per_1000_list_eur'] / 1000:,.0f}k per 1,000 "
        f"against €{s['per_1000_list_eur'] / 1000:,.0f}k) while the list's size stays the same.")
    say(f"- **The case's range:** standard {s['share_net_5']:.2%}–{s['share_net_20']:.2%} of net revenue at 5–20% "
        f"win-back; premium-shaped {p1['share_net_5']:.2%}–{p2['share_net_20']:.2%}. Before consent: with email only to "
        "consented customers, scale these down as in CASE_NUMBERS §12.")
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["score", "programme", "report"])
    a.add_argument("data", nargs="?", default="villoid")
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "score":
        score(x.data)
    elif x.cmd == "programme":
        programme()
    else:
        report()


if __name__ == "__main__":
    main()
