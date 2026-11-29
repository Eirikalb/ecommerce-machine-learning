"""C124: the dormant base, outside every figure so far (the active base = bought in the 180 days before T).

At four quarterly dates in the C112 year (2019-08-06, 2019-11-05, 2020-02-04, 2020-05-05), on each replica sample:
  dormant 6-12 months  last purchase in [T - 365, T - 180)
  dormant 1-2 years    last purchase before T - 365 (the data starts 2018-09-20, so this group is truncated and
                       empty at the first date)
Reported: counts next to the active base; the share of revenue they brought in the year before T (6-12 months)
or in the year before that (1-2 years, truncated); unprompted reactivation within 56 days and 6 months.
Who reactivates: recency, frequency, BG/NBD P(alive) (churn_train.bg_features) and a LightGBM refitted on the
dormant base only (features at the date: recency, purchase days, spend, tenure, last-year spend, mean basket, age,
the BG/NBD outputs; trained on dormant customers at 28-day cutoffs from 2019-03-26 whose 56-day outcome ended
before T). Scored by average precision and the share of reactivators in the top 10%.
Money (assumption-driven, as the nudge in C114): a win-back email to the top 10% of the dormant base by the
refitted model's P(reactivate) x the customer's usual basket; a won-back customer is worth the mean 56-day spend of
the list's unprompted reactivators; win-back = share of the would-be non-reactivators who buy because of the email;
net of an assumed 35% returns; 50% margin; email free; a 10% holdout. Per 1,000 contacts and for four quarterly
waves a year; EUR 5 voucher break-even (redeemed by the unprompted reactivators too).

usage: dormant.py run [--data villoid | villoid_s1 ..]
       dormant.py report
"""
import argparse
import json
import os
import sys

import numpy as np
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

EUR, MARGIN, RET, VOUCHER = 409.0, 0.5, 0.35, 5.0
DATES = ["2019-08-06", "2019-11-05", "2020-02-04", "2020-05-05"]
GRID = [cp.day("2019-03-26") + 28 * k for k in range(20)]
TOP = 0.10
DIR = os.path.join(HERE, ".cache", "dormant")
FEATS = ["recency", "days", "spend", "tenure", "spend365", "basket", "age", "bg_p_churn", "bg_p_alive",
         "bg_e_purch", "gg_mean", "bg_value"]


def setup(data):
    if data != "hm":
        s = data[len("villoid"):]
        cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
        cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")


def history(tx, n):
    """Per customer-day events, for features at any date."""
    key = tx.cid.astype(np.int64) * 2048 + tx.day
    o = np.argsort(key, kind="stable")
    ks = key[o]
    st = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
    ek = ks[st]
    return ek // 2048, ek % 2048, np.add.reduceat(tx.price[o].astype(np.float64), st)


def frame(ct, tx, ev, age, t, n, rng):
    """Dormant customers at t (both groups), their features and 56 / 182-day outcomes."""
    ec, ed, es = ev
    b = ed < t
    c, d, s = ec[b], ed[b], es[b]
    last = np.full(n, -1, np.int64)
    np.maximum.at(last, c, d)
    first = np.full(n, 1 << 20, np.int64)
    np.minimum.at(first, c, d)
    days = np.bincount(c, minlength=n).astype(np.float64)
    spend = np.bincount(c, weights=s, minlength=n)
    m365 = d >= t - 365
    sp365 = np.bincount(c[m365], weights=s[m365], minlength=n)
    seen = last >= 0
    grp = np.where(seen & (last >= t - 365) & (last < t - 180), 1, np.where(seen & (last < t - 365), 2, 0))
    ids = np.flatnonzero(grp > 0)
    _, B = ct.bg_features(tx.head_before(t), t, ids.astype(np.int32), rng)
    X = np.column_stack([t - last[ids], days[ids], spend[ids] * 100, t - first[ids], sp365[ids] * 100,
                         spend[ids] / np.maximum(days[ids], 1) * 100, age[ids], B]).astype(np.float32)
    a = ed >= t
    out = {}
    for h in (56, 182):
        w = a & (ed < t + h)
        cnt = np.bincount(ec[w], minlength=n)[ids]
        out[f"y{h}"] = (cnt > 0).astype(np.int8)
        out[f"v{h}"] = np.bincount(ec[w], weights=es[w], minlength=n)[ids]
    return ids, grp[ids], X, out, spend[ids] / np.maximum(days[ids], 1)


def ap(y, s):
    return cp.average_precision(y.astype(np.int8), s)


def run(data):
    setup(data)
    import churn_train as ct
    ct.TAU_W = 56 / 7.0
    tx = cp._load("full")
    cu = cp._customers("full")
    last_day = int(tx.day.max())
    n = int(max(tx.cid.max(), cu.cid.max())) + 1
    age = np.full(n, np.nan)
    age[cu.cid.values] = cu.age.values
    flag = np.zeros(n, bool)
    flag[cu.cid.values] = cu.FN.values == 1
    ev = history(tx, n)
    rng = np.random.default_rng(0)
    cache = {}

    def get(t):
        if t not in cache:
            cache[t] = frame(ct, tx, ev, age, t, n, rng)
        return cache[t]

    res = {"data": data, "waves": {}}
    pool = {k: [] for k in ("y", "model", "recency", "days", "bg")}
    for d_ in DATES:
        T = cp.day(d_)
        ids, grp, X, y, basket = get(T)
        tr = [t for t in GRID if t + 56 <= T][-4:]
        Xs, ys = [], []
        for t in tr:
            _, _, Xt, yt, _ = get(t)
            Xs.append(Xt)
            ys.append(yt["y56"])
        clf = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50,
                             feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=cp.NUM_THREADS,
                             seed=0, verbose=-1, deterministic=True, force_row_wise=True),
                        lgb.Dataset(np.vstack(Xs), np.concatenate(ys).astype(np.float32), feature_name=FEATS), 300)
        p = clf.predict(X)
        y56 = y["y56"]
        fi = FEATS.index
        scores = {"model": p, "recency": -X[:, fi("recency")], "days": X[:, fi("days")],
                  "bg": X[:, fi("bg_p_alive")]}
        a_, e_ = np.searchsorted(tx.day, [T - 365, T])
        rev_year = float(tx.price[a_:e_].astype(np.float64).sum())
        a2, e2 = np.searchsorted(tx.day, [max(0, T - 730), max(0, T - 365)])
        rev_prev = float(tx.price[a2:e2].astype(np.float64).sum())
        w = {"active": int(len(cp.population(tx.head_before(T), T)))}
        for g, lab in ((1, "6-12 months"), (2, "1-2 years")):
            m = grp == g
            w[lab] = {"n": int(m.sum()), "react56": float(y56[m].mean()) if m.any() else None,
                      "react182": float(y["y182"][m].mean()) if m.any() and T + 182 <= last_day else None,
                      "v56_reactivators_eur": float(y["v56"][m][y56[m] == 1].mean() * EUR) if (m & (y56 == 1)).any() else None}
            # revenue share: 6-12 months, their spend in the year before T; 1-2 years, in the year before that
            cid = ids[m]
            if g == 1:
                k = np.isin(tx.cid[a_:e_], cid)
                w[lab]["revenue_share"] = float(tx.price[a_:e_][k].astype(np.float64).sum() / rev_year)
            elif e2 > a2:
                k = np.isin(tx.cid[a2:e2], cid)
                w[lab]["revenue_share_prev_year"] = float(tx.price[a2:e2][k].astype(np.float64).sum() / max(rev_prev, 1e-9))
        for nm, s in scores.items():
            k = int(np.ceil(TOP * len(s)))
            top = np.argsort(-s, kind="mergesort")[:k]
            w[f"ap_{nm}"] = ap(y56, s)
            w[f"top10_capture_{nm}"] = float(y56[top].sum() / max(y56.sum(), 1))
        # money: top 10% by P(react) x usual basket
        val = p * basket
        k = int(np.ceil(TOP * len(val)))
        top = np.argsort(-val, kind="mergesort")[:k]
        r_top = y56[top]
        vbar = float(y["v56"][top][r_top == 1].mean()) if r_top.any() else 0.0
        nr = float(r_top.mean() * 1000)
        risk = (1000 - nr) * vbar * (1 - RET) * EUR
        w["flag_share_dormant"] = float(flag[ids].mean())
        w["list"] = {"size": int(k), "react56": float(r_top.mean()), "v56_eur": vbar * EUR,
                     "flag_share": float(flag[ids[top]].mean()),
                     "risk_per_1000_net_eur": risk,
                     "message_per_1000": {str(int(x * 100)): x * MARGIN * risk for x in (0.05, 0.10, 0.20)},
                     "contacts_after_holdout": int(round(k * 0.9))}
        den = (1000 - nr) * (vbar * (1 - RET) * EUR * MARGIN - VOUCHER)
        w["list"]["voucher_break_even"] = float(VOUCHER * nr / den) if den > 0 else float("inf")
        w["base_react56"] = float(y56.mean())
        w["base_size"] = int(len(ids))
        res["waves"][d_] = w
        print(f"{data} {d_}: active {w['active']:,}, dormant 6-12m {w['6-12 months']['n']:,} (react56 "
              f"{w['6-12 months']['react56']:.3f}), 1-2y {w['1-2 years']['n']:,}; AP model {w['ap_model']:.3f} "
              f"recency {w['ap_recency']:.3f} bg {w['ap_bg']:.3f} days {w['ap_days']:.3f}; list {k:,} react "
              f"{r_top.mean():.3f} V56 EUR {vbar * EUR:.0f}, per 1,000 net risk EUR {risk:,.0f}, BE "
              f"{w['list']['voucher_break_even']:.1%}", flush=True)
    yr = {}
    for x in ("5", "10", "20"):
        yr[x] = float(sum(res["waves"][d]["list"]["message_per_1000"][x] / 1000 * res["waves"][d]["list"]["contacts_after_holdout"]
                          for d in DATES))
    res["year_margin"] = yr
    res["year_contacts"] = int(sum(res["waves"][d]["list"]["contacts_after_holdout"] for d in DATES))
    a_, e_ = np.searchsorted(tx.day, [cp.day("2019-08-06"), cp.day("2019-08-06") + 364])
    res["revenue_year_eur"] = float(tx.price[a_:e_].astype(np.float64).sum() * EUR)
    os.makedirs(DIR, exist_ok=True)
    json.dump(res, open(os.path.join(DIR, f"{data}.json"), "w"), indent=1)
    print(f"{data}: year contacts {res['year_contacts']:,}, margin a year at 5/10/20% EUR "
          f"{yr['5']:,.0f} / {yr['10']:,.0f} / {yr['20']:,.0f}")


def report(out_md=os.path.join(HERE, "analysis_dormant.md")):
    R = {d: json.load(open(os.path.join(DIR, f"{d}.json"))) for d in
         ("villoid", "villoid_s1", "villoid_s2", "villoid_s3", "villoid_s4") if os.path.exists(os.path.join(DIR, f"{d}.json"))}
    ds = list(R)
    out = []
    say = out.append
    W = lambda f: [R[d]["waves"][t] for d in ds for t in DATES if f(t)]   # noqa: E731
    allw = W(lambda t: True)
    last = W(lambda t: t == DATES[-1])
    m = lambda xs: float(np.mean([x for x in xs if x is not None]))   # noqa: E731
    say("# C124: the dormant base (Villoid replica, five samples)")
    say("")
    say("Every earlier figure covers the active base (bought in the 180 days before the date). Here: customers who "
        "last bought 6-12 months before, and more than a year before (truncated: the data starts in Sep 2018, so at "
        "the four quarterly dates of the C112 year this group holds only those last seen in the data's first "
        "months). Means over five samples and four dates (2019-08-06 .. 2020-05-05).")
    say("")
    say("| | active | dormant 6-12 months | dormant 1-2 years |")
    say("|---|---|---|---|")
    say(f"| customers at the last date (2020-05-05) | {m([w['active'] for w in last]):,.0f} | "
        f"{m([w['6-12 months']['n'] for w in last]):,.0f} | {m([w['1-2 years']['n'] for w in last]):,.0f} |")
    say(f"| customers, mean of the four dates | {m([w['active'] for w in allw]):,.0f} | "
        f"{m([w['6-12 months']['n'] for w in allw]):,.0f} | {m([w['1-2 years']['n'] for w in allw if w['1-2 years']['n']]):,.0f} |")
    say(f"| share of revenue in the year before the date | | {m([w['6-12 months'].get('revenue_share') for w in allw]):.1%} | "
        f"{m([w['1-2 years'].get('revenue_share_prev_year') for w in allw if w['1-2 years']['n']]):.1%} of the year before that |")
    say(f"| buy again unprompted within 56 days | | {m([w['6-12 months']['react56'] for w in allw]):.1%} | "
        f"{m([w['1-2 years']['react56'] for w in allw if w['1-2 years']['n']]):.1%} |")
    say(f"| ... within 6 months (first three dates) | | {m([w['6-12 months']['react182'] for w in allw]):.1%} | "
        f"{m([w['1-2 years']['react182'] for w in allw if w['1-2 years']['n']]):.1%} |")
    say(f"| 56-day spend of those who come back | | €{m([w['6-12 months']['v56_reactivators_eur'] for w in allw]):.0f} | "
        f"€{m([w['1-2 years']['v56_reactivators_eur'] for w in allw if w['1-2 years']['n']]):.0f} |")
    say("")
    base = m([w["base_react56"] for w in allw])
    say(f"**Who comes back** (both groups together, base rate {base:.1%} within 56 days):")
    say("")
    say("| ranking | average precision | share of the reactivators in the top 10% |")
    say("|---|---|---|")
    for nm, lab in (("model", "LightGBM refitted on the dormant base"), ("days", "purchase days (frequency)"),
                    ("recency", "recency"), ("bg", "BG/NBD P(alive)")):
        say(f"| {lab} | {m([w[f'ap_{nm}'] for w in allw]):.3f} | {m([w[f'top10_capture_{nm}'] for w in allw]):.1%} |")
    say("")
    L = [w["list"] for w in allw]
    yr = {x: [R[d]["year_margin"][x] for d in ds] for x in ("5", "10", "20")}
    rev = m([R[d]["revenue_year_eur"] for d in ds])
    ctc = m([R[d]["year_contacts"] for d in ds])
    fl = m([x["flag_share"] for x in L])
    say("**A win-back email to the top 10% of the dormant base** (by the model's P(come back) × the customer's usual "
        "basket), net of an assumed 35% returns; win-back = share of the would-be non-returners who buy because of "
        "the email, assumed as for the active list; 10% holdout; four quarterly waves a year:")
    say("")
    say(f"- per wave {m([x['size'] for x in L]):,.0f} customers; {m([x['react56'] for x in L]):.1%} come back "
        f"anyway; a returner spends €{m([x['v56_eur'] for x in L]):.0f} in 56 days.")
    say(f"- per 1,000 contacts: net value at risk €{m([x['risk_per_1000_net_eur'] for x in L]) / 1000:,.1f}k; message "
        + " / ".join(f"€{m([x['message_per_1000'][k] for x in L]):,.0f}" for k in ("5", "10", "20"))
        + f" at 5 / 10 / 20%; €5 voucher break-even {m([x['voucher_break_even'] for x in L]):.1%}.")
    say(f"- per year: {ctc:,.0f} contacts, margin " + " / ".join(
        f"€{np.mean(yr[k]) / 1000:,.1f}k ({min(yr[k]) / 1000:,.1f}k – {max(yr[k]) / 1000:,.1f}k)" for k in ("5", "10", "20"))
        + f" at 5 / 10 / 20% = " + " / ".join(f"{np.mean(yr[k]) / (rev * (1 - RET)):.2%}" for k in ("5", "10", "20"))
        + " of net revenue.")
    say(f"- consent: {fl:.0%} of the list carries the newsletter flag (dormant base "
        f"{m([w['flag_share_dormant'] for w in allw]):.0%}); by email alone the year is about "
        f"€{np.mean(yr['10']) * fl / 1000:,.1f}k at 10%.")
    say("")
    say("- **The dormant base is big but cold.** The 6-12-month group is about 40% the size of the active base (with "
        "the truncated 1-2-year group, about two thirds), it brought about a ninth of the last year's revenue, and a "
        "tenth of it comes back within 56 days anyway. Nothing ranks it well: the refitted model, purchase frequency "
        "and recency reach an average precision about 1.5 times the base rate; BG/NBD's P(alive) falls below the "
        "base rate, worse than random, most likely because it rates long-gone frequent buyers as dead while they "
        "are the likeliest to return.")
    say("- **A voucher breaks even sooner here than on the active list** (3.9% against 9.9% net of the same returns, "
        "CASE_NUMBERS §10), because only one in six on the list would come back anyway.")
    say("- **Its money is small and rests on an untested assumption.** A quarterly email to its top 10% is worth about "
        f"€{np.mean(yr['10']) / 1000:,.1f}k a year at 10% (all reachable) and about €{np.mean(yr['10']) * fl / 1000:,.1f}k "
        "by email to the consented, if dormant customers are won back as often as active ones; they probably are not.")
    say("- **It does not change the memo's first 90 days.** Add a quarterly win-back email to the dormant top 10% as a "
        "50/50 test once the two main emails run; it costs nothing but a template, and the test shows whether the "
        "win-back holds for customers who have been gone half a year.")
    say("")
    summ = {"active": m([w["active"] for w in allw]), "dormant_6_12": m([w["6-12 months"]["n"] for w in allw]),
            "dormant_1_2_last": m([w["1-2 years"]["n"] for w in last]),
            "rev_share_6_12": m([w["6-12 months"].get("revenue_share") for w in allw]),
            "react56_6_12": m([w["6-12 months"]["react56"] for w in allw]),
            "react182_6_12": m([w["6-12 months"]["react182"] for w in allw]),
            "react56_1_2": m([w["1-2 years"]["react56"] for w in allw if w["1-2 years"]["n"]]),
            "ap_model": m([w["ap_model"] for w in allw]), "ap_days": m([w["ap_days"] for w in allw]),
            "ap_recency": m([w["ap_recency"] for w in allw]), "ap_bg": m([w["ap_bg"] for w in allw]), "base": base,
            "risk_per_1000": m([x["risk_per_1000_net_eur"] for x in L]),
            "message_per_1000": {k: m([x["message_per_1000"][k] for x in L]) for k in ("5", "10", "20")},
            "voucher_break_even": m([x["voucher_break_even"] for x in L]), "year_contacts": ctc,
            "year_margin": {k: float(np.mean(yr[k])) for k in yr}, "year_margin_min": {k: float(min(yr[k])) for k in yr},
            "year_margin_max": {k: float(max(yr[k])) for k in yr},
            "share_net": {k: float(np.mean(yr[k]) / (rev * (1 - RET))) for k in yr}, "flag_share_list": fl}
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump(summ, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    print("\n".join(out))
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
