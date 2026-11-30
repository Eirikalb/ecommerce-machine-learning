"""C114: when to nudge a new customer towards a second purchase (Villoid replica, five samples, full H&M for
reference).

New customers: first purchase in the data on day f >= 2018-12-20 (C50's burn-in), cohorts up to the last f whose
day f + k + 56 + 182 is in the data for every k. "Waiting at day k": no purchase on days f+1 .. f+k. For each k:
  P_k        P(buy in days f+k+1 .. f+k+56 | waiting at k), the natural conversion a nudge sent on day k competes with
  V_k        the 6-month value (spend in days f+k+1 .. f+k+182) of the waiting customers who do buy in that window:
             what a customer won back from this state is worth
  at risk    (1 - P_k) x V_k per contact: the value a nudge could win back (as the churn lists' value at risk)
  message    win-back x at risk x 50% margin per contact (messages free); win-back = share of the would-be
             non-buyers who buy because of the nudge
  voucher    a voucher is also redeemed by those who would buy anyway: break-even win-back
             = voucher x P_k / ((1 - P_k) x (V_k x 50% - voucher)), for EUR 5 and for 10% of the mean basket
  per year   waiting customers per year at the data's size (the contacts a day-k rule would send)

usage: nudge.py run [--data villoid | villoid_s1 .. | hm]
       nudge.py report
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

EUR, MARGIN = 409.0, 0.5
BURN = cp.day("2018-12-20")
KS = [7, 14, 21, 28, 35, 42, 49, 56, 70, 84]
SHOW = [7, 14, 28, 42, 56]
W, V6 = 56, 182
KM = 2048
DIR = os.path.join(HERE, ".cache", "nudge")
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def setup(data):
    if data != "hm":
        s = data[len("villoid"):]
        cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
        cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")


def run(data):
    setup(data)
    tx = cp._load("full")
    last = int(tx.day.max())
    key = tx.cid.astype(np.int64) * KM + tx.day
    o = np.argsort(key, kind="stable")
    ks = key[o]
    st = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
    ek = ks[st]
    es = np.add.reduceat(tx.price[o].astype(np.float64), st)
    del ks, o, key
    ec, ed = ek // KM, ek % KM
    cs = np.concatenate([[0.0], np.cumsum(es)])
    j0 = np.searchsorted(ek, ec * KM, side="left")
    first_ev = j0 == np.arange(len(ek))
    f = ed[first_ev]
    c = ec[first_ev]
    i0 = np.flatnonzero(first_ev)
    nxt = np.where(i0 + 1 < len(ek), i0 + 1, i0)
    second = np.where((i0 + 1 < len(ek)) & (ec[nxt] == c), ed[nxt], 1 << 20)
    kmax = max(KS)
    coh = (f >= BURN) & (f + kmax + W + V6 <= last)
    f, c, second, fb = f[coh], c[coh], second[coh], es[first_ev][coh]
    years = (f.max() - f.min() + 1) / 365.25
    basket = float(es.sum() / len(es) * EUR)
    v10 = 0.10 * basket
    res = {"data": data, "new_customers": int(len(f)), "cohort_from": cp.date(int(f.min())),
           "cohort_to": cp.date(int(f.max())), "years": float(years), "basket_eur": basket, "voucher10_eur": v10,
           "first_basket_eur": float(fb.mean() * EUR), "k": {}}

    def fwd(lo, hi):           # spend in days (lo, hi] per customer
        a = np.searchsorted(ek, c * KM + lo, side="right")
        b = np.searchsorted(ek, c * KM + hi, side="right")
        return cs[b] - cs[a]

    for k in KS:
        wait = second > f + k
        buy = wait & (second <= f + k + W)
        v = fwd(f + k, f + k + V6)
        n = int(wait.sum())
        P = float(buy.sum() / max(n, 1))
        Vk = float(v[buy].mean()) if buy.any() else 0.0
        risk = (1 - P) * Vk
        r = {"waiting": n, "waiting_share": n / len(f), "per_year": n / years, "P": P, "V_eur": Vk * EUR,
             "at_risk_eur": risk * EUR, "natural_eur": P * Vk * EUR,
             "message10_eur": 0.10 * risk * MARGIN * EUR, "value6_all_waiting_eur": float(v[wait].mean() * EUR)}
        for nm, vv in (("eur5", 5.0), ("v10", v10)):
            den = (1 - P) * (Vk * EUR * MARGIN - vv)
            r[f"break_even_{nm}"] = vv * P / den if den > 0 else float("inf")
        res["k"][str(k)] = r
        print(f"{data} k={k:>2}: waiting {n:>7,} ({n / len(f):.1%}), {n / years:,.0f}/yr, P {P:.3f}, V EUR "
              f"{Vk * EUR:.0f}, at risk EUR {risk * EUR:.1f}/contact, message@10% EUR "
              f"{0.10 * risk * MARGIN * EUR:.2f}, voucher BE {r['break_even_eur5']:.1%} / {r['break_even_v10']:.1%}")
    os.makedirs(DIR, exist_ok=True)
    json.dump(res, open(os.path.join(DIR, f"{data}.json"), "w"), indent=1)


def power(data):
    """C117: the flow of new customers still waiting at day 14 (first purchases 2019-08-06 .. 2020-07-28) and their
    natural second-purchase rate within 56 and 182 days of the nudge; saved for power_report."""
    if data.startswith("premium"):
        cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid_{data}")
        cp.CACHE = os.path.join(HERE, ".cache", f"villoid_{data}")
    else:
        setup(data)
    tx = cp._load("full")
    last = int(tx.day.max())
    key = tx.cid.astype(np.int64) * KM + tx.day
    ek = np.unique(key)
    ec, ed = ek // KM, ek % KM
    first = np.searchsorted(ek, ec * KM, side="left") == np.arange(len(ek))
    i0 = np.flatnonzero(first)
    nx = np.minimum(i0 + 1, len(ek) - 1)
    f = ed[i0]
    s2 = np.where((i0 + 1 < len(ek)) & (ec[nx] == ec[i0]), ed[nx], 1 << 20)
    d14 = f + 14
    wait = (f >= BURN) & (s2 > d14)
    lo, hi = cp.day("2019-08-06"), cp.day("2019-08-06") + 364
    flow = float((wait & (f >= lo) & (f < hi)).sum() / 52)
    res = {"data": data, "waiting14_per_week": flow,
           "new_per_week": float(((f >= BURN) & (f >= lo) & (f < hi)).sum() / 52)}
    for h in (56, 182):
        m = wait & (d14 + h <= last)
        res[f"p{h}"] = float((s2[m] <= d14[m] + h).mean())
        res[f"n{h}"] = int(m.sum())
    os.makedirs(DIR, exist_ok=True)
    json.dump(res, open(os.path.join(DIR, f"power_{data}.json"), "w"), indent=1)
    print(json.dumps(res))


def n_needed(p0, d, share_t=0.5, za=1.959964, zb=0.841621):
    """Total customers for a two-sided 5% test with 80% power of p0 -> p0 + d, share_t treated."""
    p1 = p0 + d
    lo, hi = 1, 10 ** 8
    while lo < hi:
        n = (lo + hi) // 2
        nt, nc = n * share_t, n * (1 - share_t)
        se = np.sqrt(p1 * (1 - p1) / nt + p0 * (1 - p0) / nc)
        if d / se >= za + zb:
            hi = n
        else:
            lo = n + 1
    return lo


def power_report(out_md=os.path.join(HERE, "analysis_nudge_power.md")):
    R = {d: json.load(open(os.path.join(DIR, f"power_{d}.json"))) for d in
         ("villoid", "villoid_s1", "villoid_s2", "villoid_s3", "villoid_s4", "premium", "premium2")
         if os.path.exists(os.path.join(DIR, f"power_{d}.json"))}
    reps = [d for d in R if d.startswith("villoid")]
    out = []
    say = out.append
    flow = float(np.mean([R[d]["waiting14_per_week"] for d in reps]))
    newpm = float(np.mean([R[d]["new_per_week"] for d in reps])) * 52 / 12
    say("# C117: how long a test of the second-purchase nudge takes")
    say("")
    say(f"New customers still waiting at day 14 are nudged; a test splits them 50/50 (or holds out 10%). The flow is "
        f"measured on first purchases 2019-08-06 .. 2020-07-28: on the replica {newpm:,.0f} new customers a month, "
        f"{flow:,.1f} a week still waiting at day 14 (means of the five samples). Two-sided 5% test, 80% power, on the "
        "second-purchase rate within the window after the nudge. Weeks = the enrolment needed; the readout comes one "
        "window later.")
    say("")
    say("| base | window | natural rate | waiting a week | lift | customers needed, 50/50 | weeks to enrol, 50/50 | "
        "weeks to enrol, 10% holdout | weeks to readout, 50/50 |")
    say("|---|---|---|---|---|---|---|---|---|")
    summ = {}
    rows = [("Villoid replica (five samples)", reps, 56), ("Villoid replica (five samples)", reps, 182),
            ("premium (basket x1.5, gap x1.6)", ["premium"], 56), ("premium (basket x1.5, gap x1.6)", ["premium"], 182),
            ("strong premium (x2, x2.5)", ["premium2"], 56), ("strong premium (x2, x2.5)", ["premium2"], 182)]
    for lab, ds, h in rows:
        if not all(d in R for d in ds):
            continue
        p0 = float(np.mean([R[d][f"p{h}"] for d in ds]))
        fl = float(np.mean([R[d]["waiting14_per_week"] for d in ds]))
        for d_ in (0.03, 0.05, 0.10):
            n5 = n_needed(p0, d_)
            n9 = n_needed(p0, d_, 0.9)
            w5, w9 = n5 / fl, n9 / fl
            say(f"| {lab} | {h} days | {p0:.1%} | {fl:,.0f} | +{d_ * 100:.0f} points | {n5:,} | {w5:,.0f} | {w9:,.0f} | "
                f"{w5 + h / 7:,.0f} |")
            summ[f"{lab}|{h}|{d_}"] = {"p0": p0, "flow": fl, "n_5050": n5, "weeks_5050": w5, "n_9010": n9,
                                       "weeks_9010": w9, "readout_weeks": w5 + h / 7}
    say("")
    r56 = summ.get(f"Villoid replica (five samples)|56|0.05")
    pr = summ.get(f"premium (basket x1.5, gap x1.6)|182|0.05")
    if r56 and pr:
        say(f"- **On the replica a 5-point lift needs {r56['weeks_5050']:.0f} weeks of new customers at 50/50** "
            f"({r56['n_5050']:,} customers), read out {r56['readout_weeks']:.0f} weeks after the start; a 10-point lift "
            "a few weeks, a 3-point lift most of a year. With only a 10% holdout every figure is about 2.8 times "
            f"longer: test the nudge 50/50 first, then keep a holdout. At about 450 new customers a month instead of "
            f"the replica's {newpm:,.0f}, every enrolment figure is {newpm / 450:.1f} times longer.")
        say(f"- **A premium base, scored on 6 months:** about as many new customers wait at day 14, but the natural "
            f"rate over 6 months is {pr['p0']:.0%} and its variance is larger: a 5-point lift needs "
            f"{pr['weeks_5050']:.0f} weeks of enrolment and {pr['readout_weeks']:.0f} weeks to the readout, almost a "
            "year. On 56 days a premium base reads faster (lower natural rate), but 56 days is too short for its "
            "gaps (C113); judge the nudge on 6 months and decide early only on a 10-point effect.")
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump(summ, open(os.path.join(DIR, "power_summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


def early(data):
    """C129 (association only): new customers still waiting at day 14; 'early' = second purchase in days 15-70,
    'not yet' = no purchase by day 70. Outcomes over the 12 months after day 70 (days 71-435): spend and no purchase
    at all. Matched on first-basket spend fifth x items (1, 2, 3-4, 5+) x first-purchase month; the 'not yet' group is
    reweighted to the early group's strata."""
    setup(data)
    tx = cp._load("full")
    last = int(tx.day.max())
    key = tx.cid.astype(np.int64) * KM + tx.day
    o = np.argsort(key, kind="stable")
    ks = key[o]
    st = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
    ek = ks[st]
    es = np.add.reduceat(tx.price[o].astype(np.float64), st)
    ei = np.diff(np.append(st, len(ks)))
    ec, ed = ek // KM, ek % KM
    cs = np.concatenate([[0.0], np.cumsum(es)])
    i0 = np.flatnonzero(np.searchsorted(ek, ec * KM, side="left") == np.arange(len(ek)))
    c, f = ec[i0], ed[i0]
    nx = np.minimum(i0 + 1, len(ek) - 1)
    second = np.where((i0 + 1 < len(ek)) & (ec[nx] == c), ed[nx], 1 << 20)
    m = (f >= BURN) & (second > f + 14) & (f + 435 <= last)
    c, f, second, fb, fi = c[m], f[m], second[m], es[i0][m], ei[i0][m]
    a = np.searchsorted(ek, c * KM + f + 70, side="right")
    b = np.searchsorted(ek, c * KM + f + 435, side="right")
    v12 = (cs[b] - cs[a]) * EUR
    none12 = (b - a) == 0
    early_ = second <= f + 70
    q = np.quantile(fb, [0.2, 0.4, 0.6, 0.8])
    sb = np.searchsorted(q, fb)
    ib = np.select([fi == 1, fi == 2, fi <= 4], [0, 1, 2], 3)
    mo = np.array([int(cp.date(int(x))[5:7]) for x in f])
    strata = sb * 100 + ib * 20 + mo
    res = {"data": data, "customers": int(len(f)), "early": int(early_.sum()), "not_yet": int((~early_).sum()),
           "cohort": [cp.date(int(f.min())), cp.date(int(f.max()))]}
    for nm, sel in (("early", early_), ("not_yet", ~early_)):
        res[f"{nm}_value12_raw"] = float(v12[sel].mean())
        res[f"{nm}_none12_raw"] = float(none12[sel].mean())
    # reweight 'not yet' to the early group's strata
    se = np.bincount(np.unique(strata, return_inverse=True)[1][early_], minlength=len(np.unique(strata)))
    u, inv = np.unique(strata, return_inverse=True)
    ne = np.bincount(inv[early_], minlength=len(u)).astype(float)
    nn = np.bincount(inv[~early_], minlength=len(u)).astype(float)
    ok = (ne > 0) & (nn > 0)
    wv = np.where(ok, ne / np.maximum(nn, 1), 0)[inv]
    e_ok = early_ & ok[inv]
    n_ok = ~early_ & ok[inv]
    res["matched_share_of_early"] = float(e_ok.sum() / max(early_.sum(), 1))
    res["early_value12"] = float(v12[e_ok].mean())
    res["not_yet_value12_matched"] = float((v12[n_ok] * wv[n_ok]).sum() / wv[n_ok].sum())
    res["early_none12"] = float(none12[e_ok].mean())
    res["not_yet_none12_matched"] = float((none12[n_ok] * wv[n_ok]).sum() / wv[n_ok].sum())
    del se
    os.makedirs(DIR, exist_ok=True)
    json.dump(res, open(os.path.join(DIR, f"early_{data}.json"), "w"), indent=1)
    print(json.dumps(res))


def early_report(out_md=os.path.join(HERE, "analysis_early_second.md")):
    R = {d: json.load(open(os.path.join(DIR, f"early_{d}.json"))) for d in
         ("villoid", "villoid_s1", "villoid_s2", "villoid_s3", "villoid_s4", "hm")
         if os.path.exists(os.path.join(DIR, f"early_{d}.json"))}
    reps = [d for d in R if d.startswith("villoid")]
    out = []
    say = out.append
    g = lambda f: np.array([R[d][f] for d in reps])   # noqa: E731
    say("# C129: does an early second purchase go with a better customer? (association only)")
    say("")
    say("**This cannot show what a nudge causes.** Customers who come back early differ from those who do not in "
        "ways purchase data does not record. It bounds how much a nudged second purchase might be worth beyond the "
        "56 days the programme counts: the true effect of converting a customer is somewhere between zero and the "
        "matched gap below.")
    say("")
    say(f"New customers still waiting at day 14 (first purchase {R[reps[0]]['cohort'][0]} .. {R[reps[0]]['cohort'][1]}, "
        f"{int(g('customers').sum()):,} over five replica samples). Early = second purchase in days 15–70 "
        f"({g('early').sum() / g('customers').sum():.0%}); not yet = no purchase by day 70. Outcomes over the 12 months "
        "after day 70 (days 71–435), so the early second purchase itself is not counted. Matched on first-basket "
        "spend fifth × items × first-purchase month (the not-yet group reweighted to the early group's mix; "
        f"{g('matched_share_of_early').mean():.0%} of early customers have a match).")
    say("")
    say("| | early second purchase | not yet by day 70, raw | not yet, matched | gap, matched |")
    say("|---|---|---|---|---|")
    ev, nv, nr = g("early_value12"), g("not_yet_value12_matched"), g("not_yet_value12_raw")
    en, nn, nnr = g("early_none12"), g("not_yet_none12_matched"), g("not_yet_none12_raw")
    say(f"| spend in the 12 months after day 70 (replica) | €{ev.mean():.0f} | €{nr.mean():.0f} | €{nv.mean():.0f} | "
        f"€{(ev - nv).mean():+.0f} (€{(ev - nv).min():+.0f} – €{(ev - nv).max():+.0f}) |")
    say(f"| no purchase in those 12 months | {en.mean():.0%} | {nnr.mean():.0%} | {nn.mean():.0%} | "
        f"{(en - nn).mean() * 100:+.0f} points |")
    if "hm" in R:
        h = R["hm"]
        say(f"| full H&M (stores + online): spend / no purchase | €{h['early_value12']:.0f} / {h['early_none12']:.0%} | "
            f"€{h['not_yet_value12_raw']:.0f} / {h['not_yet_none12_raw']:.0%} | €{h['not_yet_value12_matched']:.0f} / "
            f"{h['not_yet_none12_matched']:.0%} | €{h['early_value12'] - h['not_yet_value12_matched']:+.0f} / "
            f"{(h['early_none12'] - h['not_yet_none12_matched']) * 100:+.0f} points |")
    say("")
    gap = float((ev - nv).mean())
    say(f"- **Early returners keep buying.** Over the following year they spend €{ev.mean():.0f} against "
        f"€{nv.mean():.0f} for comparable customers who had not come back by day 70, and "
        f"{(nn - en).mean() * 100:.0f} points fewer of them stop buying altogether.")
    say(f"- **The bound for the nudge:** the programme values a won-back new customer at €60 (56 days) or €116 (6 "
        f"months) (CASE_NUMBERS §4). If a nudged second purchase carried the whole matched gap, it would be worth "
        f"up to about €{gap:.0f} more over the next year (€{gap * (1 - 0.35):.0f} net of 35% returns). Treat that as a "
        "ceiling, not a forecast: part of the gap is who these customers were before any email.")
    say("- **How to learn the truth:** the 50/50 nudge test (CASE_NUMBERS §14) can follow both arms for 12 months; "
        "their difference in later spend is the causal answer this table cannot give.")
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump({"early_value12": float(ev.mean()), "not_yet_value12_matched": float(nv.mean()), "gap": gap,
               "gap_min": float((ev - nv).min()), "gap_max": float((ev - nv).max()),
               "early_none12": float(en.mean()), "not_yet_none12_matched": float(nn.mean()),
               "hm": R.get("hm")}, open(os.path.join(DIR, "early_summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


def report(out_md=os.path.join(HERE, "analysis_nudge.md")):
    R = {d: json.load(open(os.path.join(DIR, f"{d}.json"))) for d in
         ("villoid", "villoid_s1", "villoid_s2", "villoid_s3", "villoid_s4", "hm")
         if os.path.exists(os.path.join(DIR, f"{d}.json"))}
    v = R["villoid"]
    reps = [d for d in R if d.startswith("villoid")]
    say("# C114: when to nudge a new customer towards a second purchase")
    say()
    say(f"New customers on the Villoid replica: first purchase {v['cohort_from']} .. {v['cohort_to']} "
        f"({v['new_customers']:,}, {v['new_customers'] / v['years']:,.0f} a year; first basket EUR "
        f"{v['first_basket_eur']:.0f}). Waiting at day k = no purchase in the k days after the first. P = chance of "
        "buying in the next 56 days anyway; V = the 6-month value of those who do; value at risk per contact = "
        "(1 - P) x V, what a nudge could win back. Message margin at a 10% win-back (messages free); vouchers are "
        f"also redeemed by the customers who would buy anyway (EUR 5, or 10% of the mean basket = EUR "
        f"{v['voucher10_eur']:.2f}). Means over the five replica samples (min - max for value at risk).")
    say()
    say("| waiting at day | share of new customers still waiting | contacts a year | P(buy in next 56 days) | V of those "
        "who buy | value at risk per contact | message margin per contact at 10% | voucher break-even, EUR 5 / 10% of "
        "basket | full H&M: P / value at risk |")
    say("|---|---|---|---|---|---|---|---|---|")
    summ = {}
    for k in KS:
        ks_ = str(k)
        g = lambda f: float(np.mean([R[d]["k"][ks_][f] for d in reps]))   # noqa: E731
        ar = [R[d]["k"][ks_]["at_risk_eur"] for d in reps]
        h = R.get("hm", {}).get("k", {}).get(ks_)
        hcell = f"{h['P']:.1%} / EUR {h['at_risk_eur']:.0f}" if h else "-"
        say(f"| {k} | {g('waiting_share'):.1%} | {g('per_year'):,.0f} | {g('P'):.1%} | EUR {g('V_eur'):.0f} | "
            f"EUR {np.mean(ar):.1f} ({min(ar):.1f} - {max(ar):.1f}) | EUR {g('message10_eur'):.2f} | "
            f"{g('break_even_eur5'):.1%} / {g('break_even_v10'):.1%} | {hcell} |")
        summ[ks_] = {f: g(f) for f in ("waiting_share", "per_year", "P", "V_eur", "at_risk_eur", "message10_eur",
                                       "break_even_eur5", "break_even_v10")}
        summ[ks_]["at_risk_min"], summ[ks_]["at_risk_max"] = min(ar), max(ar)
        if h:
            summ[ks_]["hm_P"], summ[ks_]["hm_at_risk_eur"] = h["P"], h["at_risk_eur"]
    say()
    best = max(summ, key=lambda q: summ[q]["at_risk_eur"])
    tot = {q: summ[q]["at_risk_eur"] * summ[q]["per_year"] for q in summ}
    bt = max(tot, key=tot.get)
    top = summ[best]["at_risk_eur"]
    plateau = [int(q) for q in summ if summ[q]["at_risk_eur"] >= 0.97 * top]
    say(f"- **Value at risk per contact is a plateau, not a peak:** within 3% of its maximum (EUR {top:.0f}) from day "
        f"{min(plateau)} to day {max(plateau)}, inside the samples' spread. It is lower at day 7 (EUR "
        f"{summ['7']['at_risk_eur']:.0f}: one in five would buy anyway) and falls after day 70 as the late returners "
        f"are worth less. Full H&M has the same shape (EUR {summ['7'].get('hm_at_risk_eur', 0):.0f} at day 7, "
        f"EUR {max(summ[q].get('hm_at_risk_eur', 0) for q in summ):.0f} at most).")
    say(f"- **Summed over the customers still waiting, the earliest days carry the most** (day {bt}: EUR "
        f"{tot[bt]:,.0f} a year of value at risk at the replica's size; a message at a 10% win-back is worth EUR "
        f"{tot[bt] * 0.10 * MARGIN:,.0f} a year), because later rules reach fewer people.")
    say(f"- **The window is therefore day {min(plateau)} to about day {max(plateau)}:** early enough to reach most "
        "waiting customers, after the first week's quick returners have bought by themselves. A voucher breaks even "
        f"at a {summ[str(min(plateau))]['break_even_eur5']:.1%} win-back at day {min(plateau)} and "
        f"{summ[str(max(plateau))]['break_even_eur5']:.1%} at day {max(plateau)}, against 6.0% on the churn list. "
        "This assumes a won-back new customer is worth as much as one who returned unprompted, which is optimistic. "
        "Whether a nudge works better early or late is not in the data: a 50/50 test of day 14 against day 42 "
        "settles it.")
    open(out_md, "w").write("\n".join(OUT) + "\n")
    json.dump({"by_k": summ, "best_per_contact": int(best), "best_total": int(bt),
               "total_at_risk_year_eur": tot}, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "report", "power", "power_report", "early", "early_report"])
    a.add_argument("--data", default="villoid")
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "run":
        run(x.data)
    elif x.cmd == "power":
        power(x.data)
    elif x.cmd == "power_report":
        power_report()
    elif x.cmd == "early":
        early(x.data)
    elif x.cmd == "early_report":
        early_report()
    else:
        report()


if __name__ == "__main__":
    main()
