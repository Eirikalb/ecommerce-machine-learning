"""C145: what email consent is worth. The C121 replay (the C112 year, five samples, waves every 4 weeks with a
28-day cap and the 10% holdout, every customer listed whose expected lost value x win-back x 50% pays for the
email at EUR 0.002, plus the day-14 nudge; value net of 35% returns) run with every active customer emailable,
its margin split by the newsletter flag (C121's consent proxy). Each customer's list and nudge decisions depend on
that customer alone (a threshold and a per-customer cap), so the year's margin adds up over customers:
  margin(consent share c) = flagged customers' margin + extra consented customers x the margin per customer of
  whom they resemble, either today's flagged (version A) or today's unflagged (version B).
The flagged part alone is C121's "email only" figure (a check). Consent share and customer counts over the
distinct customers active at any of the year's 13 waves. No cost of winning the opt-ins is included: the figure per
extra consented customer is what a campaign could spend per opt-in at most, per year of consent.

usage: consentval.py run | report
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

DIR = os.path.join(HERE, ".cache", "consentval")
SHARES = (0.50, 0.60, 0.75)


def run():
    os.makedirs(DIR, exist_ok=True)
    out = {}
    for s in range(5):
        W = an.load_weeks(s)
        flag = an.consent_flag()
        Wn = an.net_weeks(W)
        nb = an.nudge_base(s)
        nbf = flag[np.minimum(nb["c"], len(flag) - 1)]
        pool = np.unique(np.concatenate([w["ids"] for w in W[::4]]))
        pf = flag[np.minimum(pool, len(flag) - 1)]
        r = {"n_pool": int(len(pool)), "n_flagged": int(pf.sum()), "share_flagged": float(pf.mean()),
             "share_active_mean": float(np.mean([flag[w["ids"]].mean() for w in W[::4]]))}
        for wb in an.WINBACK:
            tf = an.EMAIL / (wb * an.MARGIN) / an.EUR
            for w in Wn:
                w["thr"] = np.full(len(w["ids"]), tf)
            L, _ = an.run_cadence(Wn, 4, None, 28, thr="per")
            both = an.on_list(nb, L)
            pc = wb * an.MARGIN * (1 - nb["buy"].mean()) * nb["V56"] * (1 - an.RET) * an.EUR
            g = {}
            for nm, sel_l, sel_n in (("flagged", flag[L.cid.values], nbf), ("unflagged", ~flag[L.cid.values], ~nbf)):
                Lg = L[sel_l]
                risk, _, _ = an.no_overlap(Lg)
                contacts = int(Lg.treated.sum())
                ml = wb * an.MARGIN * risk * an.EUR - an.EMAIL * contacts
                k = sel_n & ~both
                mn = (wb * an.MARGIN * float((~nb["buy"][k]).sum()) * nb["V56"] * (1 - an.RET) * an.EUR
                      - an.EMAIL * int(k.sum())) if pc > an.EMAIL else 0.0
                g[nm] = {"list": ml, "nudge": mn, "total": ml + mn, "contacts": contacts + int(k.sum())}
            nf, nu = r["n_flagged"], r["n_pool"] - r["n_flagged"]
            g["per_flagged"] = g["flagged"]["total"] / nf
            g["per_unflagged"] = g["unflagged"]["total"] / nu
            g["revenue_net"] = nb["revenue"] * (1 - an.RET)
            r[str(int(wb * 100))] = g
        out[str(s)] = r
        g10 = r["10"]
        print(f"s{s}: flagged {r['share_flagged']:.1%} of {r['n_pool']:,} (active-mean {r['share_active_mean']:.1%}); at 10% "
              f"flagged EUR {g10['flagged']['total']:,.0f} (EUR {g10['per_flagged']:.2f} each), unflagged if emailable "
              f"EUR {g10['unflagged']['total']:,.0f} (EUR {g10['per_unflagged']:.2f} each)", flush=True)
    json.dump(out, open(os.path.join(DIR, "run.json"), "w"), indent=1)


def report(out_md=os.path.join(HERE, "analysis_consentval.md")):
    R = json.load(open(os.path.join(DIR, "run.json")))
    ss = list(R)
    c121 = json.load(open(os.path.join(HERE, ".cache", "annual", "consent.json")))
    out = []
    say = out.append
    f0 = np.mean([R[s]["share_active_mean"] for s in ss])
    # extra opt-ins needed to lift the share at an average wave from today's to c: the fraction q of today's
    # unflagged customers, q = (c - f) / (1 - f)
    extra_n = lambda s, c: (c - R[s]["share_active_mean"]) / (1 - R[s]["share_active_mean"]) * (   # noqa: E731
        R[s]["n_pool"] - R[s]["n_flagged"])
    say("# C145: what email consent is worth")
    say("")
    say(f"The C121 replay with every customer emailable, split by the newsletter flag. Today {f0:.0%} of the base at an "
        f"average wave carries it ({np.mean([R[s]['share_flagged'] for s in ss]):.0%} of the "
        f"{np.mean([R[s]['n_pool'] for s in ss]):,.0f} customers active at any wave of the year). The programme is the "
        "4-weekly threshold list plus the day-14 nudge, email at €0.002, value net of 35% returns, 50% margin, five "
        "samples (mean; lowest – highest). Raising consent to a share c means converting the fraction (c − today) / "
        "(1 − today) of today's unconsented customers.")
    say("")
    say("**Check:** the flagged customers' part reproduces C121's email-only figure: " + "; ".join(
        f"{wb}% €{np.mean([R[s][wb]['flagged']['total'] for s in ss]) / 1e3:,.1f}k against "
        f"€{np.mean([c121[s]['flagged only|' + wb]['total'] for s in ss]) / 1e3:,.1f}k" for wb in ("5", "10", "20")) + ".")
    say("")
    say("| consent share | new opt-ins look like | margin a year at 5% | 10% | 20% | share of net revenue at 10% |")
    say("|---|---|---|---|---|---|")
    summ = {"f0": float(f0), "rows": []}
    base = {wb: np.array([R[s][wb]["flagged"]["total"] for s in ss]) for wb in ("5", "10", "20")}
    rev = np.array([R[s]["10"]["revenue_net"] for s in ss])
    say(f"| {f0:.0%} (today) | | €{base['5'].mean() / 1e3:,.1f}k | €{base['10'].mean() / 1e3:,.1f}k | "
        f"€{base['20'].mean() / 1e3:,.1f}k | {(base['10'] / rev).mean():.2%} |")
    for c in SHARES:
        for ver, key in (("today's flagged", "per_flagged"), ("today's unflagged", "per_unflagged")):
            cells, m10 = [], None
            for wb in ("5", "10", "20"):
                extra = np.array([extra_n(s, c) * R[s][wb][key] for s in ss])
                m = base[wb] + extra
                cells.append(f"€{m.mean() / 1e3:,.1f}k (+€{extra.mean() / 1e3:,.1f}k)")
                if wb == "10":
                    m10 = m
            say(f"| {c:.0%} | {ver} | " + " | ".join(cells) + f" | {(m10 / rev).mean():.2%} |")
            summ["rows"].append({"share": c, "version": ver, "margin_10": float(m10.mean()),
                                 "share_net_10": float((m10 / rev).mean())})
    say("")
    say("**Per extra consented customer, a year** (the most an opt-in campaign could spend per opt-in for one year "
        "of consent):")
    say("")
    say("| new opt-ins look like | at 5% win-back | 10% | 20% |")
    say("|---|---|---|---|")
    for ver, key in (("today's flagged", "per_flagged"), ("today's unflagged", "per_unflagged")):
        vals = {wb: np.array([R[s][wb][key] for s in ss]) for wb in ("5", "10", "20")}
        say(f"| {ver} | " + " | ".join(f"€{v.mean():.2f} (€{v.min():.2f} – €{v.max():.2f})" for v in vals.values()) + " |")
        summ[key] = {wb: float(v.mean()) for wb, v in vals.items()}
    say("")
    pf, pu = summ["per_flagged"]["10"], summ["per_unflagged"]["10"]
    n_extra = np.mean([extra_n(s, 0.75) for s in ss])
    say(f"- **An extra consented customer is worth about €{min(pf, pu):.2f}–€{max(pf, pu):.2f} a year at 10% "
        f"win-back,** net of returns. The flagged and the unflagged are worth about the same per customer: the "
        "unflagged hold their share of the value at risk.")
    say(f"- **Raising consent to 75%** adds about {n_extra:,.0f} consented customers and €{n_extra * pu / 1e3:,.1f}k–"
        f"€{n_extra * pf / 1e3:,.1f}k a year at 10% win-back. That is roughly as much as the list and nudge earn from "
        "today's consented base.")
    soc = np.mean([c121[s]["social 1|10"]["total"] - c121[s]["flagged only|10"]["total"] for s in ss])
    allu = np.mean([R[s]["10"]["unflagged"]["total"] for s in ss])
    cpc = np.mean([R[s]["10"]["flagged"]["contacts"] / R[s]["n_flagged"] for s in ss])
    say(f"- **For the CRM lead:** an opt-in campaign pays if it costs less than about €{min(pf, pu):.2f} per new opt-in "
        "for each year the consent lasts, at 10% win-back (half that at 5%, twice at 20%).")
    say(f"- **Consent beats paid social for the same customers.** Reaching today's unconsented by paid social at €1 "
        f"adds €{soc / 1e3:,.1f}k a year at 10% (C121, CASE_NUMBERS §12); emailing all of them would add "
        f"€{allu / 1e3:,.1f}k. A consented customer is emailed about {cpc:.1f} times a year at €0.002 each. At €1 a "
        "contact, paid social pays only for the highest-value few.")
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
