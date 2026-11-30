"""C115: one reconciled money table for the retention case -> CASE_NUMBERS.md.

Reads the saved results (no model is refitted here):
  case_data.json c105         five-sample headline figures (replica_sweep.py), engagement and uplift per 1,000
  case_data.json c101         the engagement signals' contributions (sample 0)
  .cache/annual/simulate.json C112 cadences over a year, value at risk without overlap
  .cache/annual/combined.json C115 list + day-14 nudge, customers on both counted once
  .cache/nudge/*.json         C114 per-contact nudge figures
  .cache/premium/summary.json C113 premium-shaped bases (one sample each)
Engagement and uplift per year are recomputed on C112's contact counts: gain per 1,000 (an isolated wave) x contacts
a year / 1,000 x the cadence's depth factor (value at risk per 1,000 without overlap / isolated wave), per sample.

usage: case_numbers.py [--out CASE_NUMBERS.md]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, ".cache")
MARGIN = 0.5
SEGS = ["new", "one-off", "loyal, full price", "loyal, deal-seeking", "occasional, lapsing", "occasional, active"]


def rng(v, fmt):
    v = np.asarray(v, float)
    return f"{fmt(v.mean())} ({fmt(v.min())} – {fmt(v.max())})"


def eur(x):
    return f"€{x:,.0f}"


def eurk(x):
    return f"€{x / 1000:,.1f}k"


def pct(x):
    return f"{x:.1%}"


def pct2(x):
    return f"{x:.2%}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=os.path.join(HERE, "CASE_NUMBERS.md"))
    x = a.parse_args()
    cd = json.load(open(os.path.join(HERE, "case_data.json")))
    c105, c101 = cd["c105"], cd["c101"]
    S = json.load(open(os.path.join(C, "annual", "simulate.json")))
    K = json.load(open(os.path.join(C, "annual", "combined.json")))
    P = json.load(open(os.path.join(C, "premium", "summary.json")))
    N = json.load(open(os.path.join(C, "nudge", "summary.json")))
    ss = sorted(S, key=int)
    out = []
    say = out.append
    v = lambda k: np.asarray(c105[k]["values"], float)   # noqa: E731
    rev = np.array([S[s]["revenue_year_eur"] for s in ss])
    say("# Retention case: the money in one place (C115; updated through C146)")
    say("")
    say("Every headline euro figure of the retention case on the Villoid replica: €409 per data price unit (4,700 NOK), "
        "50% gross margin, messages free. Each figure is the mean of the five disjoint 2% samples (C104), with the "
        "lowest and highest sample in brackets. **One wave** figures are per 1,000 contacts of an isolated list; "
        "**per year** figures replay a full year of weekly-refitted waves (C112: 2019-08-06 .. 2020-07-28, 28-day "
        f"cap on both arms, 10% persistent holdout) and count each customer-day of lost spend once. Annual online "
        f"revenue of the replica in that year: {rng(rev, eurk)}.")
    say("")
    say("## 1. The value list: one wave, per 1,000 contacts")
    say("")
    say("| figure | five samples | source |")
    say("|---|---|---|")
    msg = v("message at 10% win-back, per 1,000 contacts (EUR)")
    say(f"| value at risk reached by the 5% list | {rng(msg * 20, eurk)} | replica_sweep.py run, [c105] |")
    for wb in (0.05, 0.10, 0.20):
        say(f"| message, {wb:.0%} win-back | {rng(msg * wb / 0.10, eurk)} | the same × win-back × 50% |")
    say(f"| €5 voucher break-even win-back | {rng(v('EUR 5 voucher break-even win-back'), pct)} | [c105] |")
    say(f"| share of the value at risk reached: 5% / 10% list | {rng(v('5% list reaches (value at risk)'), pct)} / "
        f"{rng(v('10% list reaches'), pct)} | [c105] |")
    say(f"| PR-AUC, model / RFM | {rng(v('churn PR-AUC, model'), lambda q: f'{q:.3f}')} / "
        f"{rng(v('churn PR-AUC, RFM'), lambda q: f'{q:.3f}')} | [c105] |")
    say("")
    say("## 2. Segments: per 1,000 customers of a segment, all contacted")
    say("")
    say("| segment | message at 10% | €5 voucher break-even | source |")
    say("|---|---|---|---|")
    for g in SEGS:
        say(f"| {g} | {rng(v(f'segment {g}: message at 10%, per 1,000 (EUR)'), eur)} | "
            f"{rng(v(f'segment {g}: voucher break-even'), pct)} | [c105] |")
    say("")
    say("## 3. A year of lists (C112, `annual.py simulate`)")
    say("")
    say("| cadence | contacts a year | value at risk a year | per 1,000 (isolated wave) | margin at 5 / 10 / 20% | "
        "share of revenue at 5 / 10 / 20% |")
    say("|---|---|---|---|---|---|")
    lab = {"a": "(a) 5% every 4 weeks, 28-day cap", "b": "(b) 5% every 8 weeks",
           "c": "(c) 1.25% every week, 28-day cap", "a10": "10% every 4 weeks, 28-day cap",
           "a0": "5% every 4 weeks, no cap"}
    g = lambda k, f: np.array([S[s][k][f] for s in ss])   # noqa: E731
    for k in ("a", "b", "c", "a10", "a0"):
        say(f"| {lab[k]} | {rng(g(k, 'contacts_year'), lambda q: f'{q:,.0f}')} | "
            f"{rng(g(k, 'risk_nooverlap_eur_year'), eurk)} | {eurk(g(k, 'risk_per_1000_nooverlap_eur').mean())} "
            f"({eurk(g(k, 'risk_per_1000_fresh_eur').mean())}) | "
            + " / ".join(eurk(g(k, f'margin_{w}').mean()) for w in (5, 10, 20)) + " | "
            + " / ".join(pct2(g(k, f'margin_{w}_share_rev').mean()) for w in (5, 10, 20)) + " |")
    say("")
    say(f"Cadence (a) at 10%: {rng(g('a', 'margin_10'), eurk)}. The old shorthand \"~7,000 contacts × €3.7k per "
        f"1,000\" (€26.2k) is 34% too high: it counts the holdout as contacts and ignores that the cap pushes "
        "alternate waves down the ranking.")
    say("")
    say("## 4. The second-purchase nudge (C114)")
    say("")
    n14 = N["by_k"]["14"]
    say(f"- **Per contact, day 14** (five samples, `nudge.py`): value at risk {eur(n14['at_risk_eur'])} "
        f"({eur(n14['at_risk_min'])} – {eur(n14['at_risk_max'])}), message at 10% {eur(n14['message10_eur'])}, €5 "
        f"voucher break-even {pct(n14['break_even_eur5'])}. The value of a won-back customer is the 6-month spend of "
        "those who return unprompted (€120).")
    kk = lambda f: np.array([K[s][f] for s in sorted(K, key=int)])   # noqa: E731
    say(f"- **Per year, in the C112 year** (`annual.py combined`): {rng(kk('nudge_contacts'), lambda q: f'{q:,.0f}')} "
        "contacts after the 10% holdout (C114's 8,500 a year was all waiting customers of the Dec 2018 – Nov 2019 "
        "cohorts, holdout included).")
    say("")
    say("| nudge valued at | value of a won-back customer | margin at 5 / 10 / 20% | share of revenue at 10% |")
    say("|---|---|---|---|")
    rv = kk("revenue_year_eur")
    for hz, lab_ in (("56", "56 days after the nudge (like the list)"), ("182", "6 months (C114)")):
        say(f"| {lab_} | {rng(kk(f'V{hz}_eur'), eur)} | "
            + " / ".join(eurk(kk(f'nudge{hz}_margin_{w}').mean()) for w in (5, 10, 20))
            + f" | {pct2((kk(f'nudge{hz}_margin_10') / rv).mean())} |")
    say("")
    say("## 5. The combined programme: list (a) + day-14 nudge, customers on both counted once")
    say("")
    say(f"{rng(kk('nudge_on_both'), lambda q: f'{q:,.0f}')} nudge contacts a year are also treated on the value list "
        "within 56 days of the nudge; they are counted on the list only.")
    say("")
    say("| nudge valued at | margin at 5% | 10% | 20% | share of revenue at 5 / 10 / 20% |")
    say("|---|---|---|---|---|")
    comb = {}
    for hz, lab_ in (("56", "56 days (like-for-like with the list)"), ("182", "6 months")):
        cells = [rng(kk(f"combined{hz}_margin_{w}"), eurk) for w in (5, 10, 20)]
        shares = " / ".join(pct2(kk(f"combined{hz}_margin_{w}_share_rev").mean()) for w in (5, 10, 20))
        say(f"| {lab_} | " + " | ".join(cells) + f" | {shares} |")
        comb[hz] = {w: float(kk(f"combined{hz}_margin_{w}").mean()) for w in (5, 10, 20)}
    say("")
    say("## 6. Engagement and uplift per year, on C112's contact counts")
    say("")
    depth = lambda k: g(k, "risk_per_1000_nooverlap_eur") / g(k, "risk_per_1000_fresh_eur")   # noqa: E731
    eg = v("simulated engagement r = 0.4: message at 10%, gain per 1,000 (EUR)")
    eng = eg * g("a", "contacts_year") / 1000 * depth("a")
    strong = (c101["r=0.6"]["contribution_per_1000"][1] - c101["r=0.0"]["contribution_per_1000"][1])
    strong_y = strong * g("a", "contacts_year")[0] / 1000 * depth("a")[0]
    up_m = v("simulated uplift (mid-risk): best model on risk and value minus today's list (EUR)")
    up_s = v("simulated uplift (sleeping dogs): best model on risk and value minus today's list (EUR)")
    upm = up_m * g("a10", "contacts_year") / 1000 * depth("a10")
    ups = up_s * g("a10", "contacts_year") / 1000 * depth("a10")
    say("Simulations (C101, C102), not measured effects. Gain per 1,000 contacts of an isolated wave × contacts a year × "
        f"the cadence's depth factor (5% list {depth('a').mean():.2f}, 10% list {depth('a10').mean():.2f}).")
    say("")
    say("| figure | per 1,000 (isolated wave) | per year, recomputed | the outline had |")
    say("|---|---|---|---|")
    say(f"| moderate engagement signal (r = 0.4), messages at 10%, 5% list | {rng(eg, eur)} | {rng(eng, eurk)} | "
        "about €3.5k (€2.9k–3.9k), on ~7,000 contacts |")
    say(f"| strong engagement signal (r = 0.6), one sample | {eur(strong)} | {eurk(strong_y)} | about €8k |")
    say(f"| uplift model vs today's list, mid-risk effects, 10% list | {rng(up_m, eur)} | {rng(upm, eurk)} | up to €4.6k "
        "(€4.3k–4.7k), on ~14,000 contacts |")
    say(f"| the same, sleeping-dog effects | {rng(up_s, eur)} | {rng(ups, eurk)} | |")
    say("")
    say("## 7. Acquisition: bidding and payback")
    say("")
    say("| figure | five samples | source |")
    say("|---|---|---|")
    say(f"| value per krone, bids ∝ calibrated value, day 0 / day 7 (constant CPA) | "
        f"{rng(v('bidding lift, day 0 (constant CPA)'), lambda q: f'{q:.2f}×')} / "
        f"{rng(v('bidding lift, day 7 (constant CPA)'), lambda q: f'{q:.2f}×')} | bidding.py, [c105] |")
    say(f"| the same with diminishing returns, day 7 | {rng(v('bidding lift, day 7 (diminishing returns)'), lambda q: f'{q:.2f}×')} | [c105] |")
    for q in ("Q1", "Q3"):
        say(f"| 2019 {q} cohort: 12-month margin per new customer / payback month at 400 NOK | "
            f"{rng(v(f'2019 {q} cohort: 12-month margin per new customer (NOK)'), lambda z: f'{z:,.0f} NOK')} / "
            f"month {int(v(f'2019 {q} cohort: payback month at 400 NOK').min())}–"
            f"{int(v(f'2019 {q} cohort: payback month at 400 NOK').max())} | payback.py, [c105] |")
    say("")
    say("## 8. Sensitivity: a premium-shaped base (C113, one sample each)")
    say("")
    say("| | replica | premium (basket ×1.5, gap ×1.6) | strong (×2, ×2.5) |")
    say("|---|---|---|---|")
    pn = ("base", "premium", "premium2")
    say("| message at 10%, per 1,000, 56 days | " + " | ".join(eurk(P[n]["message10"]) for n in pn) + " |")
    say("| voucher of 10% of the basket: break-even, 56 days | " + " | ".join(pct(P[n]["break_even_v10"]) for n in pn) + " |")
    say("| the same on 6 months: message at 10% / break-even | " + " | ".join(
        f"{eurk(P[n]['six_month']['message10'])} / {pct(P[n]['six_month']['break_even_v10'])}" for n in pn) + " |")
    say("")
    CH = json.load(open(os.path.join(C, "annual", "channels_summary.json")))
    say("## 9. Contact cost per channel (C118, `annual.py channels`; assumed costs)")
    say("")
    say("Email €0.002, app push €0, SMS €0.05–0.10, paid social €0.50–2.00 per customer reached; everyone reachable; "
        "win-back assumed equal at every depth (a ceiling for deep lists). Each 4-weekly wave lists every eligible "
        "customer whose expected lost value × win-back × 50% exceeds the cost; plus the day-14 nudge where it pays.")
    say("")
    say("| channel | list per wave (share of the active) at 10% | margin a year, list + nudge, at 5 / 10 / 20% | share "
        "of revenue at 10% (min – max) |")
    say("|---|---|---|---|")
    for name, cost in (("app push", 0), ("email", 0.002), ("SMS, low", 0.05), ("SMS, high", 0.10),
                       ("paid social, low", 0.5), ("paid social, mid", 1.0), ("paid social, high", 2.0)):
        q = CH[f"{name}|10"]
        say(f"| {name}, €{cost:.3f} | {q['list_per_wave']:,.0f} ({q['list_share_active']:.0%}) | "
            + " / ".join(eurk(CH[f'{name}|{w}']['total']) for w in (5, 10, 20))
            + f" | {q['share_rev']:.2%} ({q['share_rev_min']:.2%} – {q['share_rev_max']:.2%}) |")
    say("")
    RT = json.load(open(os.path.join(C, "annual", "returns_summary.json")))
    say("## 10. Net of returns (C119, `annual.py returns`; assumed return rates)")
    say("")
    say("No returns in the data. Flat 25 / 35 / 50% of spend, or a per-basket rate rising with items and with repeated "
        "product types in the basket (a multi-size stand-in), scaled to a 35% mean.")
    say("")
    say("| returns | 5% list reach of net value at risk | €5 voucher break-even | programme at 10% a year | share of "
        "gross / net revenue at 10% |")
    say("|---|---|---|---|---|")
    for nm in ("none", "flat 25%", "flat 35%", "flat 50%", "variable, mean 35%"):
        q = RT[nm]
        say(f"| {nm} | {q['reach5_gross']:.1%} | {q['break_even_eur5']:.1%} | {eurk(q['combined_10'])} | "
            f"{q['share_gross_10']:.2%} / {q['share_net_10']:.2%} |")
    say("")
    SB = json.load(open(os.path.join(C, "secondbasket", "summary.json")))
    say("## 11. What the second-purchase email shows (C116, C120, `secondbasket.py`)")
    say("")
    best = SB["rankers"]["own + variants + department"]
    say(f"4 first-order articles + 4 other colours of those styles + 4 department best sellers: MAP@12 "
        f"{best['map12']:.4f} ({best['map12_min']:.4f} – {best['map12_max']:.4f}), at least one hit {best['hit']:.1%}; "
        f"global best sellers {SB['rankers']['global best sellers']['map12']:.4f}, CLIP-similar "
        f"{SB['rankers']['CLIP-similar']['map12']:.4f}. On the premium bases (one sample each) the same mix wins: "
        + " / ".join(f"{SB['premium'][d]['own + variants + department']['map12']:.4f}"
                     for d in ("villoid_premium", "villoid_premium2") if d in SB.get("premium", {})) + ".")
    say("")
    CS = json.load(open(os.path.join(C, "annual", "consent_summary.json")))
    say("## 12. Consent (C121, `annual.py consent`; the newsletter flag as a proxy, 35% returns)")
    say("")
    say(f"{CS['flag_share']:.0%} of the active base carries the newsletter flag; the unflagged hold "
        f"{CS['unflagged_value_share']:.0%} of the year's value at risk ({CS['unflagged_list5_share']:.0%} of the 5% "
        "list's). Email (€0.002) to the flagged only; the rest by paid social or not at all; win-back flat over depth.")
    say("")
    say("| unflagged reached by | margin a year at 5 / 10 / 20% | share of net revenue at 5 / 10 / 20% |")
    say("|---|---|---|")
    for tag, lab in (("flagged only", "nobody (email only)"), ("social 1", "paid social at €1"),
                     ("social 2", "paid social at €2")):
        say(f"| {lab} | " + " / ".join(eurk(CS[f'{tag}|{w}']['total']) for w in (5, 10, 20)) + " | "
            + " / ".join(pct2(CS[f'{tag}|{w}']['share_net']) for w in (5, 10, 20)) + " |")
    say("")
    say("## 13. Unsubscribes (C122, `annual.py fatigue`; assumed rates, consented customers, 35% returns)")
    say("")
    say("| unsubscribe per email | best cadence and depth | margin a year at 10% | unsubscribed by year end | "
        "4-weekly, as deep as the cap allows |")
    say("|---|---|---|---|---|")
    for u in ("0.0", "0.001", "0.003", "0.005"):
        q = CS.get(f"unsub {u}")
        if q:
            b = q["best"].split("|")
            say(f"| {float(u):.1%} | {b[1]}, {float(b[2]):.0%} | {eurk(q['margin_10'])} | {pct(q['unsubscribed'])} | "
                f"{eurk(q['cap_limited_4weekly'])} |")
    say("")
    PW = json.load(open(os.path.join(C, "nudge", "power_summary.json")))
    say("## 14. How long the tests take (C117 `nudge.py power`; C99 `measure.py`, MEASUREMENT_PLAN.md)")
    say("")
    say("Two-sided 5% test, 80% power. Nudge: about 120 new customers a week still waiting at day 14 (five samples).")
    say("")
    say("| test | natural rate | lift | weeks to enrol, 50/50 | with a 10% holdout | weeks to the readout, 50/50 |")
    say("|---|---|---|---|---|---|")
    for h in (56, 182):
        for d_ in (0.03, 0.05, 0.10):
            q = PW[f"Villoid replica (five samples)|{h}|{d_}"]
            say(f"| second-purchase nudge, {h} days | {q['p0']:.1%} | +{d_ * 100:.0f} points | {q['weeks_5050']:.0f} | "
                f"{q['weeks_9010']:.0f} | {q['readout_weeks']:.0f} |")
    say("| the weekly value list (C99) | | +2 points | 32 | 88 | |")
    say("| the weekly value list (C99) | | +5 points | 5 | | |")
    say("")
    DM = json.load(open(os.path.join(C, "dormant", "summary.json")))
    say("## 15. The dormant base (C124, `dormant.py`; 35% returns, win-back assumed as for the active list)")
    say("")
    say(f"Dormant 6–12 months: {DM['dormant_6_12']:,.0f} customers (active {DM['active']:,.0f}), "
        f"{DM['rev_share_6_12']:.1%} of the last year's revenue, {DM['react56_6_12']:.1%} buy again within 56 days and "
        f"{DM['react182_6_12']:.1%} within 6 months unprompted (1–2 years: {DM['react56_1_2']:.1%} in 56 days). Ranking "
        f"who comes back (average precision, base {DM['base']:.3f}): refitted model {DM['ap_model']:.3f}, frequency "
        f"{DM['ap_days']:.3f}, recency {DM['ap_recency']:.3f}, BG/NBD {DM['ap_bg']:.3f}.")
    say("")
    say("| quarterly win-back email to the top 10% of the dormant base | 5% | 10% | 20% |")
    say("|---|---|---|---|")
    say("| message per 1,000 contacts | " + " | ".join(eur(DM["message_per_1000"][k]) for k in ("5", "10", "20")) + " |")
    say(f"| margin a year ({DM['year_contacts']:,.0f} contacts) | " + " | ".join(
        f"{eurk(DM['year_margin'][k])} ({eurk(DM['year_margin_min'][k])} – {eurk(DM['year_margin_max'][k])})"
        for k in ("5", "10", "20")) + " |")
    say("| share of net revenue | " + " | ".join(pct2(DM["share_net"][k]) for k in ("5", "10", "20")) + " |")
    say("")
    say(f"€5 voucher break-even {pct(DM['voucher_break_even'])}; {DM['flag_share_list']:.0%} of the list carries the "
        "newsletter flag.")
    say("")
    P6 = json.load(open(os.path.join(C, "annual6", "programme.json")))
    say("## 16. The programme scored on 6 months, standard and premium-shaped (C125, `annual6.py`; 35% returns)")
    say("")
    say("5% list every 4 weeks + day-14 nudge, 182-day windows, Sep 2019 – Mar 2020 annualised, one sample per base, "
        "everyone reachable.")
    say("")
    say("| base | margin a year at 5 / 10 / 20% | share of net revenue at 5 / 10 / 20% |")
    say("|---|---|---|")
    for d, lab in (("villoid", "standard replica"), ("villoid_premium", "premium (basket ×1.5, gap ×1.6)"),
                   ("villoid_premium2", "strong premium (×2, ×2.5)")):
        q = P6[d]
        say(f"| {lab} | " + " / ".join(eurk(q[f"margin_{w}"]) for w in (5, 10, 20)) + " | "
            + " / ".join(pct2(q[f"share_net_{w}"]) for w in (5, 10, 20)) + " |")
    say("")
    BO = json.load(open(os.path.join(C, "annual", "bgonly_summary.json")))
    say("## 17. The simple model: BG/NBD × trailing spend (C127, `annual.py bgonly`; 35% returns)")
    say("")
    say("| | full model | BG/NBD × spend |")
    say("|---|---|---|")
    say(f"| programme margin a year at 5 / 10 / 20% | " + " / ".join(eurk(BO["full"][f"margin_{w}"]) for w in (5, 10, 20))
        + " | " + " / ".join(eurk(BO["bg"][f"margin_{w}"]) for w in (5, 10, 20)) + " |")
    say(f"| share of net revenue at 10% | {pct2(BO['full']['share_net_10'])} | {pct2(BO['bg']['share_net_10'])} "
        f"({BO['diff10']:+.1%}, {BO['diff10_min']:+.1%} – {BO['diff10_max']:+.1%} per sample) |")
    say(f"| fit time per refit / inputs | {BO['fit_full_s']:.0f} s / {BO['features_full']} features | "
        f"{BO['fit_bg_s']:.2f} s / the purchase log (4 numbers per customer) |")
    say("")
    TM = json.load(open(os.path.join(C, "annual", "timing_summary.json")))
    say("## 18. When in the year (C128, `annual.py timing`; 35% returns, list only)")
    say("")
    mo = {r["month"]: r["risk"] for r in TM["by_month"]}
    say(f"One wave's net value at risk per 1,000 contacts: highest in {max(mo, key=mo.get)} ({eurk(max(mo.values()))}), "
        f"lowest in {min(mo, key=mo.get)} ({eurk(min(mo.values()))}); sale-heavy windows {eurk(TM['discount_top_q'])} "
        f"against {eurk(TM['discount_bottom_q'])}. Schedules of 13 waves of 5%, at 10% win-back:")
    say("")
    say("| schedule | list margin a year at 10% | share of net revenue |")
    say("|---|---|---|")
    hs = TM["schedules"]["best 13 weeks, hindsight (realised value)"]
    say(f"| even every 4 weeks (mean of the four offsets) | {eurk(TM['even_margin_10'])} | "
        f"{pct2(hs['share_net_10'] * TM['even_margin_10'] / hs['margin_10'])} |")
    for nm in ("best 13 weeks, hindsight (realised value)", "best 13 weeks, by the model's predicted value"):
        q = TM["schedules"][nm]
        say(f"| {nm} | {eurk(q['margin_10'])} | {pct2(q['share_net_10'])} |")
    say("")
    ES = json.load(open(os.path.join(C, "nudge", "early_summary.json")))
    say("## 19. An early second purchase and the next year (C129, `nudge.py early`; association only)")
    say("")
    say(f"New customers still waiting at day 14: those who buy again in days 15–70 spend {eur(ES['early_value12'])} in "
        f"the following 12 months against {eur(ES['not_yet_value12_matched'])} for matched customers not back by day "
        f"70 (gap {eur(ES['gap'])}, {eur(ES['gap_min'])} – {eur(ES['gap_max'])}); {pct(ES['early_none12'])} against "
        f"{pct(ES['not_yet_none12_matched'])} buy nothing in that year. A ceiling, not a nudge effect.")
    say("")
    LT = json.load(open(os.path.join(C, "lifetime", "summary.json")))
    say("## 20. Stronger classic models in BG/NBD's slot (C130, `lifetime.py`; cadence (a) + nudge, 35% returns)")
    say("")
    say("Kept only if better than BG/NBD on every sample by more than BG/NBD's own range across the samples.")
    say("")
    say("| model × value term | PR-AUC | 5% list reach | programme margin a year at 10% | vs BG/NBD, mean (per sample) | kept |")
    say("|---|---|---|---|---|---|")
    for k, nm in (("bg", "BG/NBD × trailing spend (C127)"), ("pnbd", "Pareto/NBD × trailing spend"),
                  ("bg_tenure", "BG/NBD per tenure band"), ("bg_basket", "BG/NBD per first-basket band"),
                  ("bg_12m", "BG/NBD on the last 12 months"), ("bg_gg", "BG/NBD × Gamma-Gamma spend")):
        q = LT[k]
        vs = "" if k == "bg" else f"{eur(q['diff10'])} ({eur(q['diff10_min'])} – {eur(q['diff10_max'])})"
        say(f"| {nm} | {q['ap']:.3f} | {pct(q['reach5'])} | {eurk(q['margin_10'])} | {vs} | "
            f"{'baseline' if k == 'bg' else ('yes' if q['kept'] else 'no')} |")
    say("")
    NC = json.load(open(os.path.join(C, "nowcast", "summary.json")))
    say("## 21. The churn level for a budget (C131, `nowcast.py`; full H&M, weekly cutoffs Oct 2019 – Jul 2020)")
    say("")
    say("Mean absolute error of the active base's 56-day churn rate, in percentage points.")
    say("")
    say(f"| nowcast | every week ({NC['weeks']}) | the {NC['lastyear_weeks']} weeks with a year earlier "
        f"({NC['lastyear_span'][0]} .. {NC['lastyear_span'][1]}) | the six test dates |")
    say("|---|---|---|---|")
    say(f"| the churn model's mean prediction | | | {NC['raw_model_test']:.1f} |")
    for nm, lab in (("persistence", "last observed rate"), ("same as last year", "same weeks last year"),
                    ("market", "market signals at T (ridge)"), ("first 7 days alone", "buying in the window's first week")):
        t = NC[f"{nm}_test"]
        say(f"| {lab} | {'' if nm == 'same as last year' else format(NC[f'{nm}_weekly'], '.1f')} | "
            f"{NC[f'{nm}_lyweeks']:.1f} | {t:.1f}{' (3 dates)' if nm == 'same as last year' else ''} |")
    say("")
    SQ = json.load(open(os.path.join(C, "seqmodel", "summary.json")))
    kq = SQ["keep"]
    say("## 22. A sequence model for loyal stoppers (C132, `seqmodel.py`; full H&M, six dates)")
    say("")
    say(f"A GRU over the last 52 weeks blended in at 0.25: loyal-segment PR-AUC {kq['full|blend 0.25']['d_loyal']:+.4f}, "
        f"overall {kq['full|blend 0.25']['d_ap']:+.4f} on average (lower at 4 of 6 dates). Not kept; the euro figures "
        "above do not change.")
    say("")
    BW = json.load(open(os.path.join(C, "borrow", "summary.json")))["variants"]
    say("## 23. A model borrowed from a big retailer (C133, `borrow.py`; cadence (a) + nudge, 35% returns)")
    say("")
    say("Trained on full H&M (stores and online) at each wave date and applied as is to the replica, features from "
        "the replica's own log.")
    say("")
    say("| model | PR-AUC | 5% list reach | level error (points) | programme margin a year at 10% | vs own model, mean "
        "(per sample) |")
    say("|---|---|---|---|---|---|")
    for k, nm in (("own", "the replica's own model (C112)"), ("bg_own", "BG/NBD on the replica × spend (C127)"),
                  ("donor", "H&M-trained model, as is"), ("donor_level", "H&M-trained, level shifted"),
                  ("blend", "50/50 blend with the own model"), ("bg_donor", "BG/NBD fitted on H&M × spend")):
        q = BW[k]
        vs = "" if k == "own" else f"{eur(q['diff10'])} ({eur(q['diff10_min'])} – {eur(q['diff10_max'])})"
        say(f"| {nm} | {q['ap']:.3f} | {pct(q['reach5'])} | {100 * q['level_mae']:.1f} | {eurk(q['margin_10'])} | {vs} |")
    say("")
    say("## 24. Reproduced from a fresh copy (C134, `REPRO_CASE.md`)")
    say("")
    say("The headline numbers of sections 1, 3, 5 and 17 (and H&M's PR-AUC 0.830 and 20.9% reach) re-run from a "
        "fresh worktree with an empty cache: all 17 exact, every prediction behind them bit-identical.")
    say("")
    LM = json.load(open(os.path.join(C, "listmix", "flags.json")))
    say("## 25. Who the list contacts (C135, `listmix.py`; no money)")
    say("")
    say("Groups whose share of the value list is under half (or over twice) their share of the active base: "
        + "; ".join(f"{f['group']} ({'replica' if f['where'] == 'replica' else 'full H&M'}: {pct(f['list'])} of the "
                    f"list, {pct(f['base'])} of the base, {pct(f['lost'])} of the value at risk)" for f in LM)
        + ". None is over-contacted by more than 2×.")
    say("")
    DR = json.load(open(os.path.join(C, "direct", "summary.json")))
    say("## 26. Ranking by lost value directly (C136, `direct.py`; replica: cadence (a) + nudge, 35% returns)")
    say("")
    say("| ranking | 5% list reach, full H&M (6 dates) | 5% list reach, replica (13 wave dates) | programme margin a "
        "year at 10% | vs today, mean (per sample) |")
    say("|---|---|---|---|---|")
    for k, nm in (("product", "P(churn) × trailing spend (today)"), ("bg", "BG/NBD × trailing spend"),
                  ("tweedie_lost", "one Tweedie model on lost value"), ("tweedie_short", "one Tweedie model on shortfall"),
                  ("weighted_clf", "spend-weighted classifier × spend")):
        h, r = DR["hm"][k], DR["replica"][k]
        vs = "" if k == "product" else f"{eur(r['d_margin'])} ({eur(r['d_margin_min'])} – {eur(r['d_margin_max'])})"
        say(f"| {nm} | {pct(h['reach5'])} | {pct(r['reach5'])} | {eurk(r['margin_10'])} | {vs} |")
    say("")
    PO = json.load(open(os.path.join(C, "policy", "summary.json")))
    say("## 27. Choosing the action per customer (C137, `policy.py`; SIMULATION, C102's uplift shapes, mean 3 points)")
    say("")
    say("List only (no nudge), value net of 35% returns, email to the newsletter-flagged only, paid social €1, a €5 "
        "voucher doubling the message's effect. Margin a year:")
    say("")
    say("| policy | mid-risk | risk | sleeping dogs |")
    say("|---|---|---|---|")
    for k, nm in (("A", "email the 5% value list"), ("A+", "email every flagged customer the cap allows"),
                  ("U", "action table on the case's assumption"), ("K", "action table, uplift known")):
        say(f"| {nm} | " + " | ".join(f"{eurk(PO[f'{k}|{sh}']['margin'])} ({eurk(PO[f'{k}|{sh}']['min'])} – "
                                       f"{eurk(PO[f'{k}|{sh}']['max'])})" for sh in ("mid-risk", "risk", "sleeping dogs"))
            + " |")
    say("")
    FR = json.load(open(os.path.join(C, "fresh", "summary.json")))
    FL = json.load(open(os.path.join(C, "fresh", "level_summary.json")))
    say("## 28. Fresh dates never used in development (C139–C141, `fresh.py`)")
    say("")
    say("2019-11-22, 2020-01-17, 2020-03-13, 2020-05-08 (Fridays between the six test dates), trained only on "
        "outcomes known before each date; nothing tuned on them.")
    say("")
    hf, h6 = FR["hm"]["fresh"], FR["hm"]["six"]
    rf = lambda k: np.array([FR["replica"][s]["fresh"][k] for s in FR["replica"]])   # noqa: E731
    r6 = lambda k: np.array([FR["replica"][s]["six"][k] for s in FR["replica"]])   # noqa: E731
    lf = np.array([FR["replica"][s]["lead_fresh"] for s in FR["replica"]])
    l6 = np.array([FR["replica"][s]["lead_six"] for s in FR["replica"]])
    say("| | full H&M, fresh | full H&M, six dates | replica, fresh (5 samples) | replica, six dates |")
    say("|---|---|---|---|---|")
    say(f"| PR-AUC, model | {hf['ap_model']:.3f} | {h6['ap_model']:.3f} | {rng(rf('ap_model'), lambda v: f'{v:.3f}')} | "
        f"{rng(r6('ap_model'), lambda v: f'{v:.3f}')} |")
    say(f"| PR-AUC, RFM / BG/NBD alone | {hf['ap_rfm']:.3f} / {hf['ap_bg']:.3f} | {h6['ap_rfm']:.3f} / {h6['ap_bg']:.3f} | "
        f"{rf('ap_rfm').mean():.3f} / {rf('ap_bg').mean():.3f} | {r6('ap_rfm').mean():.3f} / {r6('ap_bg').mean():.3f} |")
    say(f"| lead over RFM | {np.mean(FR['hm']['lead_fresh']):+.3f} | {np.mean(FR['hm']['lead_six']):+.3f} | "
        f"{lf.mean():+.3f} ({lf.min():+.3f} – {lf.max():+.3f}) | {l6.mean():+.3f} ({l6.min():+.3f} – {l6.max():+.3f}) |")
    say(f"| 5% list reach | {pct(hf['reach5_model'])} | {pct(h6['reach5_model'])} | {pct(rf('reach5_model').mean())} | "
        f"{pct(r6('reach5').mean())} |")
    say(f"| churn level error, raw model (points) | {FL['raw model']['level_mae']:.1f} | 3.3 (§21) | "
        f"{100 * FL['replica_raw']['err_mean']:+.1f} on average ({100 * FL['replica_raw']['err_min']:+.1f} to "
        f"{100 * FL['replica_raw']['err_max']:+.1f}) | |")
    say("")
    st = FR["steps"]
    say("Kept steps, PR-AUC gain on the fresh dates (the final model minus the model without the step) against "
        "the gain logged when the step was merged: " + "; ".join(
            f"{v['label']} {v['fresh_hm']:+.4f} (logged {v['logged']:+.4f})" for v in st.values()) + ".")
    say("")
    SI = json.load(open(os.path.join(C, "fresh", "simplify_summary.json")))
    BS = json.load(open(os.path.join(C, "budget", "summary.json")))
    say("## 29. A pre-registered simplification, budget scenarios and the keep rule (C142–C144)")
    say("")
    say(f"- **C142** (`PREREG_C142.md`, `analysis_simplify.md`): the final model without same season, market state "
        f"and DART, on the six test dates over two seeds. It loses {SI['loss']:+.4f} PR-AUC ({SI['n_noise']}/6 dates "
        f"within 0.0005) and {100 * SI['d_reach']:+.2f} points of 5% reach. Not accepted, so the default stays. Fit "
        f"{SI['fit_simple_s']:.0f} s against {SI['fit_full_s']:.0f} s. The euro figures above do not change.")
    sc = BS["scenarios"]
    gb = lambda k, f: np.array([sc[s][k][f] for s in sc])   # noqa: E731
    say(f"- **C143** (`BUDGET_SCENARIOS.md`), churn level 10 points below / as planned / 10 points above:")
    say(f"  - value at risk per 8-week window {eurk(gb('-0.10', 'var_window').mean())} / "
        f"{eurk(gb('+0.00', 'var_window').mean())} / {eurk(gb('+0.10', 'var_window').mean())};")
    say(f"  - the 5% list's margin a year at 10% {eurk(gb('-0.10', 'list_margin_10').mean())} / "
        f"{eurk(gb('+0.00', 'list_margin_10').mean())} / {eurk(gb('+0.10', 'list_margin_10').mean())};")
    say(f"  - customers a €1 contact pays for, per wave: {gb('-0.10', 'worth_true').mean():,.0f} / "
        f"{gb('+0.00', 'worth_true').mean():,.0f} / {gb('+0.10', 'worth_true').mean():,.0f}.")
    say(f"  Re-plan at 3 points after the first week: it fires in {BS['replan']['3.0']['fires']} of {BS['weeks']} "
        f"weeks and catches {BS['replan']['3.0']['caught']} of {BS['big']} large misses.")
    say("- **C144** (`analysis_keeprule.md`, `program.md`): the early-winner loop's six-part rule, replayed on the "
        "kept steps. It would have switched off same season, DART and market state at the fresh-date check, and "
        "rejected C19b's article-level part.")
    say("")
    CV = json.load(open(os.path.join(C, "consentval", "summary.json")))
    say("## 30. What email consent is worth (C145, `consentval.py`; the C121 replay, 35% returns)")
    say("")
    say(f"Today {pct(CV['f0'])} of the base at an average wave carries the newsletter flag. New opt-ins assumed to look "
        "like today's flagged, or like today's unflagged:")
    say("")
    say("| consent share | margin a year at 10%, opt-ins like the flagged / like the unflagged | share of net revenue |")
    say("|---|---|---|")
    say(f"| {pct(CV['f0'])} (today) | €14.8k | 0.86% |")
    for c in (0.50, 0.60, 0.75):
        a = [r for r in CV["rows"] if r["share"] == c]
        say(f"| {pct(c)} | {eurk(a[0]['margin_10'])} / {eurk(a[1]['margin_10'])} | {pct2(a[0]['share_net_10'])} / "
            f"{pct2(a[1]['share_net_10'])} |")
    say("")
    say(f"Per extra consented customer, a year: €{CV['per_flagged']['5']:.2f} / €{CV['per_flagged']['10']:.2f} / "
        f"€{CV['per_flagged']['20']:.2f} at 5 / 10 / 20% win-back (opt-ins like the flagged); "
        f"€{CV['per_unflagged']['5']:.2f} / €{CV['per_unflagged']['10']:.2f} / €{CV['per_unflagged']['20']:.2f} (like the "
        "unflagged). This is the most an opt-in campaign could spend per new opt-in, per year the consent lasts.")
    say("")
    PR = json.load(open(os.path.join(C, "premium_real", "summary.json")))
    say("## 31. A realistic premium scenario (C146, `premium_real.py`; 6-month scoring, sample 0, consent, 35% returns, "
        "email €0.002, paid social €1)")
    say("")
    say("| base | everyone reachable, 5% list | consent, email only | consent + paid social €1 |")
    say("|---|---|---|---|")
    f3 = lambda v: " / ".join(pct2(x) for x in v)   # noqa: E731
    for k, nm in (("std56", "standard, five samples, 56 days"), ("villoid", "standard, 6 months"),
                  ("villoid_premium", "premium-shaped (×1.5, ×1.6), 6 months"),
                  ("villoid_premium2", "strong premium (×2, ×2.5), 6 months")):
        q = PR[k]
        say(f"| {nm} | {f3(q['reach'])} | {f3(q['email'])} | {f3(q['social'])} |")
    say("")
    say("Shares of net revenue at 5 / 10 / 20% win-back.")
    say("")
    say("## 32. Figures elsewhere that disagree")
    say("")
    say("Checked against CASE_OUTLINE.md, REPORT.md and BRIEF.md. REPORT.md and BRIEF.md agree with sections 1–2 and "
        "7 (they quote sample 0, inside the five-sample ranges). The CASE_OUTLINE.md figures below were corrected in "
        "the same change (C115); the table keeps what they said.")
    say("")
    say("| where | says | should say |")
    say("|---|---|---|")
    say(f"| CASE_OUTLINE §12, engagement | about 7,000 contacts a year; a moderate signal adds about €3.5k, a strong one "
        f"about €8k | {g('a', 'contacts_year').mean():,.0f} contacts; {eurk(eng.mean())} ({eurk(eng.min())}–"
        f"{eurk(eng.max())}) and {eurk(strong_y)} |")
    say(f"| CASE_OUTLINE §12, uplift (twice) | about 14,000 contacts a year; up to €4.6k (€4.3k–4.7k) | "
        f"{g('a10', 'contacts_year').mean():,.0f} contacts; up to {eurk(upm.mean())} ({eurk(upm.min())}–"
        f"{eurk(upm.max())}) |")
    say(f"| CASE_OUTLINE §14, nudge | about 8,500 contacts a year; €41k a year at 10% | in the C112 year after the "
        f"holdout: {kk('nudge_contacts').mean():,.0f} contacts, {eurk(kk('nudge182_margin_10').mean())} "
        f"(6-month value) or {eurk(kk('nudge56_margin_10').mean())} (56 days) |")
    say("| CASE_OUTLINE §11, \"a wave is 544 contacts\" | 544 | 544 listed, about 480 treated after the 10% holdout "
        "(not wrong, but the per-year figures need the treated count) |")
    say("")
    open(x.out, "w").write("\n".join(out) + "\n")
    json.dump({"engagement_year": eng.tolist(), "engagement_strong_year": float(strong_y),
               "uplift_mid_year": upm.tolist(), "uplift_sleeping_year": ups.tolist(), "combined": comb,
               "nudge_contacts": kk("nudge_contacts").tolist()},
              open(os.path.join(C, "annual", "case_numbers.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {x.out}")


if __name__ == "__main__":
    main()
