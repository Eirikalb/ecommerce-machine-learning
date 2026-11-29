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
    a.add_argument("cmd", choices=["run", "report"])
    a.add_argument("--data", default="villoid")
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "run":
        run(x.data)
    else:
        report()


if __name__ == "__main__":
    main()
