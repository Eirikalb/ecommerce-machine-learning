"""C112: a year of retention waves on the Villoid replica, counted without double counting.

score     fit the churn model (churn_train.fit_predict, data before T only) at weekly dates T = 2019-08-06 + 7i,
          i = 0..51 (52 weeks: the last year whose 56-day outcomes are all in the data), and save each active
          customer's P(churn), trailing-180-day spend and realised 56-day outcome to .cache/annual/s<n>/<T>.npz
          (customer ids: cache only, never in git).
simulate  replay cadences on the saved scores, as retention_pipeline.py does each week: rank the active base by
          expected lost value (P(churn) x trailing spend x 56/180), suppress anyone listed in either arm within the
          cap, take the budget, split a persistent 10% hashed holdout (sha256(salt:cid)).
            a   5% every 4 weeks, 28-day cap (both arms)          a0  the same without the cap (for reference)
            b   5% every 8 weeks                                   c   1.25% every week, 28-day cap
          Per cadence and year: contacts (treated), distinct customers contacted, back-to-back relisting, and value
          at risk reached. Value at risk of a treated customer in a wave = trailing-180-day spend / 180 per day over
          the 56-day window if they bought nothing in it (economics.py's definition). Naive = the sum over waves;
          without overlap = each customer-day counted once: a later wave's window adds only days no earlier counted
          window of the same customer covered. Message margin = win-back x value at risk x 50% (messages free).

usage: annual.py score <sample 0-4> <i0> <i1>
       annual.py simulate [--samples 0 1 2 3 4]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

EUR = 409.0
MARGIN = 0.5
T0 = "2019-08-06"
NW = 52
H = 56
CADENCES = {"a": (4, 0.05, 28), "a0": (4, 0.05, 0), "b": (8, 0.05, 28), "c": (1, 0.0125, 28),
            "a10": (4, 0.10, 28)}
LABEL = {"a": "5% every 4 weeks, 28-day cap", "a0": "5% every 4 weeks, no cap (reference)",
         "b": "5% every 8 weeks", "c": "1.25% every week, 28-day cap",
         "a10": "10% every 4 weeks, 28-day cap (the uplift list)"}
NUDGE_DAY = 14
BURN = cp.day("2018-12-20")
WINBACK = (0.05, 0.10, 0.20)


def setup(sample):
    s = "" if sample == 0 else f"_s{sample}"
    cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
    cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")
    d = os.path.join(HERE, ".cache", "annual", f"s{sample}")
    os.makedirs(d, exist_ok=True)
    return d


def dates():
    t0 = cp.day(T0)
    return [t0 + 7 * i for i in range(NW)]


def score(sample, i0, i1):
    d = setup(sample)
    import churn_train as ct
    ct.DUMP_TAG = ""
    tx = cp._load("full")
    cust, art = cp._customers("full"), cp._articles()
    t_start = time.time()
    for i in range(i0, min(i1, NW)):
        T = dates()[i]
        f = os.path.join(d, f"{cp.date(T)}.npz")
        if os.path.exists(f):
            continue
        t1 = time.time()
        ctx = cp.Ctx(tx, T, "full", cust, art)
        out = ct.fit_predict(ctx)
        ids = ctx.test_ids.astype(np.int32)
        p = np.asarray(out["p_churn"], np.float32)
        trail = cp.trailing_spend(ctx.tx, T, ids).astype(np.float32)
        y, spend = cp._outcome(tx, T, ids)
        np.savez(f, ids=ids, p=p, trail=trail, y=y, spend=spend)
        print(f"  s{sample} {cp.date(T)}: {len(ids):,} active, churn {y.mean():.3f}, {time.time() - t1:.0f}s "
              f"(total {time.time() - t_start:.0f}s)", flush=True)


def holdout_arm(cids, salt="retention-v1", share=0.10):
    u = np.array([int(hashlib.sha256(f"{salt}:{int(c)}".encode()).hexdigest()[:16], 16) / 2 ** 64 for c in cids])
    return u < share


def run_cadence(W, step, budget, cap):
    """W: list of per-week dicts (T, ids, elv, y, rate). Returns the listings frame and per-wave stats."""
    rows, waves = [], []
    last_listed = {}                                        # cid -> last wave day listed (either arm)
    prev = set()
    for w in W[::step]:
        T, ids, elv = w["T"], w["ids"], w["elv"]
        elig = np.ones(len(ids), bool)
        if cap:
            ll = np.array([last_listed.get(int(c), -10 ** 6) for c in ids])
            elig &= ~((T - ll > 0) & (T - ll <= cap))
        k = int(np.ceil(budget * len(ids)))
        order = np.argsort(-np.where(elig, elv, -1.0), kind="mergesort")
        top = order[:min(k, int(elig.sum()))]
        listed = ids[top]
        hold = w["hold"][top]
        cur = set(map(int, listed))
        waves.append({"T": cp.date(T), "active": int(len(ids)), "listed": int(len(top)), "treated": int((~hold).sum()),
                      "back_to_back": len(cur & prev) / max(len(cur), 1),
                      "naive_risk": float((w["y"][top] * w["rate"][top] * H)[~hold].sum()),
                      "fresh_list_risk": float(fresh_risk(w, k))})
        for c in cur:
            last_listed[c] = T
        prev = cur
        rows.append(pd.DataFrame({"cid": listed, "T": T, "treated": ~hold, "churned": w["y"][top].astype(bool),
                                  "rate": w["rate"][top]}))
    return pd.concat(rows, ignore_index=True), waves


def fresh_risk(w, k):
    """Value at risk of an uncapped top-k list at this wave, treated only (what one isolated wave would reach)."""
    top = np.argsort(-w["elv"], kind="mergesort")[:k]
    hold = w["hold"][top]
    return (w["y"][top] * w["rate"][top] * H)[~hold].sum()


def no_overlap(L):
    """Value at risk of treated churners with each customer-day counted once (earliest covering wave's rate)."""
    x = L[L.treated & L.churned].sort_values(["cid", "T"]).copy()
    end = x["T"] + H
    prev_end = end.groupby(x["cid"]).transform(lambda s: s.shift(1).cummax()).fillna(-10 ** 6)
    new_days = (end - np.maximum(x["T"], prev_end)).clip(lower=0)
    return float((new_days * x["rate"]).sum()), float(new_days.sum()), float(len(x) * H)


def load_weeks(s):
    d = setup(s)
    files = [os.path.join(d, f"{cp.date(T)}.npz") for T in dates()]
    if not all(os.path.exists(f) for f in files):
        print(f"sample {s}: {sum(os.path.exists(f) for f in files)} of {NW} weeks scored, skipped")
        return None
    W, allc = [], set()
    for T, f in zip(dates(), files):
        z = np.load(f)
        W.append({"T": T, "ids": z["ids"].astype(np.int64), "elv": z["p"] * z["trail"] * H / cp.LOOKBACK,
                  "y": z["y"], "rate": z["trail"].astype(np.float64) / cp.LOOKBACK})
        allc |= set(map(int, z["ids"]))
    cids = np.array(sorted(allc))
    hm = dict(zip(cids, holdout_arm(cids)))
    for w in W:
        w["hold"] = np.array([hm[int(c)] for c in w["ids"]])
    return W


def combined(samples):
    """C115: the cadence (a) value list plus a day-14 second-purchase nudge for one year, customers on both counted
    once. Nudge contacts: new customers (first purchase on day f >= 2018-12-20) with no purchase in days f+1..f+14,
    nudged on f+14 within the year, minus the same 10% hashed holdout. A nudge contact is 'on both' if the same
    customer is treated in a value-list wave within 56 days of the nudge; it is then counted in the list only. The
    nudge's value at risk = 1[no purchase in the 56 days after the nudge] x V, with V the mean spend of the waiting
    customers who do buy, over the same 56 days (like the list's 56-day lost spend) or over 182 days (C114)."""
    out = {}
    for s in samples:
        W = load_weeks(s)
        if W is None:
            continue
        L, waves = run_cadence(W, 4, 0.05, 28)
        risk_list, _, _ = no_overlap(L)
        tr = L[L.treated]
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
        first = np.searchsorted(ek, ec * 2048, side="left") == np.arange(len(ek))
        i0 = np.flatnonzero(first)
        c, f = ec[i0], ed[i0]
        nx = np.minimum(i0 + 1, len(ek) - 1)
        second = np.where((i0 + 1 < len(ek)) & (ec[nx] == c), ed[nx], 1 << 20)
        dnud = f + NUDGE_DAY

        def fwd(lo, hi):
            a = np.searchsorted(ek, c * 2048 + lo, side="right")
            b = np.searchsorted(ek, c * 2048 + hi, side="right")
            return cs[b] - cs[a]

        wait = (f >= BURN) & (second > dnud)
        buy = wait & (second <= dnud + H)
        v56_all, v182_all = fwd(dnud, dnud + H), fwd(dnud, dnud + 182)
        obs = buy & (dnud + 182 <= last)
        V56, V182 = float(v56_all[buy].mean()), float(v182_all[obs].mean())
        lo, hi = cp.day(T0), cp.day(T0) + 7 * NW
        inyear = wait & (dnud >= lo) & (dnud < hi)
        hold = holdout_arm(c[inyear])
        nc, nd, nb = c[inyear][~hold], dnud[inyear][~hold], buy[inyear][~hold]
        # on both: treated on the value list within 56 days of the nudge
        lt = tr.groupby("cid")["T"].apply(np.array).to_dict()
        both = np.array([any(abs(t - d) < H for t in lt.get(int(cc), ())) for cc, d in zip(nc, nd)])
        nudge_risk56 = float(((~nb) & ~both).sum() * V56)
        nudge_risk182 = float(((~nb) & ~both).sum() * V182)
        a, b = np.searchsorted(tx.day, [lo, hi])
        revenue = float(tx.price[a:b].astype(np.float64).sum() * EUR)
        r = {"list_contacts": int(len(tr)), "list_risk_eur": risk_list * EUR, "nudge_contacts": int(len(nc)),
             "nudge_on_both": int(both.sum()), "nudge_nonbuyers": int(((~nb) & ~both).sum()),
             "V56_eur": V56 * EUR, "V182_eur": V182 * EUR, "nudge_risk56_eur": nudge_risk56 * EUR,
             "nudge_risk182_eur": nudge_risk182 * EUR, "revenue_year_eur": revenue,
             "nudge_alone_risk56_eur": float((~nb).sum() * V56 * EUR)}
        for wb in WINBACK:
            for hz in ("56", "182"):
                tot = (risk_list + (nudge_risk56 if hz == "56" else nudge_risk182)) * EUR
                r[f"combined{hz}_margin_{int(wb * 100)}"] = wb * MARGIN * tot
                r[f"combined{hz}_margin_{int(wb * 100)}_share_rev"] = wb * MARGIN * tot / revenue
            r[f"list_margin_{int(wb * 100)}"] = wb * MARGIN * risk_list * EUR
            r[f"nudge56_margin_{int(wb * 100)}"] = wb * MARGIN * nudge_risk56 * EUR
            r[f"nudge182_margin_{int(wb * 100)}"] = wb * MARGIN * nudge_risk182 * EUR
        out[str(s)] = r
        print(f"s{s}: list {r['list_contacts']:,} contacts, EUR {r['list_risk_eur']:,.0f} at risk; nudge "
              f"{r['nudge_contacts']:,} contacts ({r['nudge_on_both']} also on the list), V56 EUR {r['V56_eur']:.0f} "
              f"V182 EUR {r['V182_eur']:.0f}, at risk EUR {r['nudge_risk56_eur']:,.0f} / {r['nudge_risk182_eur']:,.0f}; "
              f"combined at 10%: EUR {r['combined56_margin_10']:,.0f} ({r['combined56_margin_10_share_rev']:.2%}) / "
              f"EUR {r['combined182_margin_10']:,.0f} ({r['combined182_margin_10_share_rev']:.2%})", flush=True)
    f = os.path.join(HERE, ".cache", "annual", "combined.json")
    json.dump(out, open(f, "w"), indent=1)


def simulate(samples):
    out = {}
    for s in samples:
        W = load_weeks(s)
        if W is None:
            continue
        tx = cp._load("full")
        lo, hi = cp.day(T0), cp.day(T0) + 7 * NW
        a, b = np.searchsorted(tx.day, [lo, hi])
        revenue = float(tx.price[a:b].astype(np.float64).sum() * EUR)
        res = {"revenue_year_eur": revenue, "active_mean": float(np.mean([len(w["ids"]) for w in W]))}
        for key, (step, budget, cap) in CADENCES.items():
            L, waves = run_cadence(W, step, budget, cap)
            per_year = 52 / (step * len(waves))                   # b: 7 waves x 8 weeks = 56 weeks
            tr = L[L.treated]
            risk_nov, days_nov, days_naive = no_overlap(L)
            naive = sum(wv["naive_risk"] for wv in waves)
            fresh = sum(wv["fresh_list_risk"] for wv in waves)
            # relisting: share of listings whose customer was listed (either arm) in an earlier wave < 56 days before
            Ls = L.sort_values(["cid", "T"])
            gap = Ls.groupby("cid")["T"].diff()
            r = {"waves": len(waves), "per_year": per_year, "contacts_year": len(tr) * per_year,
                 "distinct_contacted": int(tr.cid.nunique()), "distinct_listed": int(L.cid.nunique()),
                 "contacts_per_distinct": len(tr) / max(tr.cid.nunique(), 1),
                 "back_to_back": float(np.mean([wv["back_to_back"] for wv in waves[1:]])),
                 "relisted_within_56d": float((gap < H).mean()),
                 "risk_naive_eur_year": naive * EUR * per_year, "risk_nooverlap_eur_year": risk_nov * EUR * per_year,
                 "risk_fresh_lists_eur_year": fresh * EUR * per_year,
                 "overlap_share": 1 - risk_nov / max(naive, 1e-9),
                 "risk_per_1000_naive_eur": naive * EUR / max(len(tr), 1) * 1000,
                 "risk_per_1000_nooverlap_eur": risk_nov * EUR / max(len(tr), 1) * 1000,
                 "risk_per_1000_fresh_eur": fresh * EUR / max(len(tr), 1) * 1000}
            for wb in WINBACK:
                m = wb * MARGIN * risk_nov * EUR * per_year
                r[f"margin_{int(wb * 100)}"] = m
                r[f"margin_{int(wb * 100)}_share_rev"] = m / revenue
            res[key] = r
            print(f"s{s} {key}: {r['waves']} waves, contacts/yr {r['contacts_year']:,.0f}, distinct "
                  f"{r['distinct_contacted']:,}, back-to-back {r['back_to_back']:.1%}, relisted<56d "
                  f"{r['relisted_within_56d']:.1%}, risk/yr naive {r['risk_naive_eur_year']:,.0f} no-overlap "
                  f"{r['risk_nooverlap_eur_year']:,.0f} fresh {r['risk_fresh_lists_eur_year']:,.0f}; per 1,000 "
                  f"{r['risk_per_1000_nooverlap_eur']:,.0f} (fresh {r['risk_per_1000_fresh_eur']:,.0f}); margin 10% "
                  f"{r['margin_10']:,.0f} ({r['margin_10_share_rev']:.2%} of {revenue:,.0f})", flush=True)
        out[str(s)] = res
    f = os.path.join(HERE, ".cache", "annual", "simulate.json")
    old = json.load(open(f)) if os.path.exists(f) else {}
    old.update(out)
    json.dump(old, open(f, "w"), indent=1)
    return old


def report(out_md=os.path.join(HERE, "analysis_annual.md")):
    S = json.load(open(os.path.join(HERE, ".cache", "annual", "simulate.json")))
    samples = sorted(S, key=int)
    out = []

    def say(s=""):
        print(s, flush=True)
        out.append(s)

    def agg(key, f):
        v = [S[s][key][f] for s in samples]
        return float(np.mean(v)), float(min(v)), float(max(v))

    rev = float(np.mean([S[s]["revenue_year_eur"] for s in samples]))
    say("# C112: a year of retention waves, counted without double counting (Villoid replica)")
    say()
    say(f"52 weekly dates, {T0} .. 2020-07-28 (the last year whose 56-day outcomes are all in the data); the churn "
        "model refitted at every date on data before it (retention_pipeline.py's model). Each wave ranks the active "
        "base by expected lost value, suppresses anyone listed in either arm within the cap, takes the budget and "
        "holds out a persistent 10% (sha256 hash). Value at risk of a contacted customer = trailing-180-day spend / "
        "180 per day over the wave's 56 days, if they bought nothing in them (economics.py). **Naive** adds the waves; "
        "**without overlap** counts each customer-day once (a later wave adds only the days no earlier counted window "
        "of the same customer covered); **fresh lists** is what multiplying an isolated, uncapped wave's figure by the "
        f"number of waves gives. Samples: {', '.join(samples)} (C104 replicas); means, min - max in brackets. "
        f"Replica online revenue over the year: EUR {rev:,.0f} (mean of the samples).")
    say()
    say("| | " + " | ".join(LABEL[k] for k in CADENCES) + " |")
    say("|" + "---|" * (len(CADENCES) + 1))

    def row(name, f, fmt):
        cells = []
        for k in CADENCES:
            m, lo, hi = agg(k, f)
            cells.append(fmt(m, lo, hi))
        say(f"| {name} | " + " | ".join(cells) + " |")

    n0 = lambda m, lo, hi: f"{m:,.0f} ({lo:,.0f} - {hi:,.0f})"          # noqa: E731
    pc = lambda m, lo, hi: f"{m:.1%} ({lo:.1%} - {hi:.1%})"            # noqa: E731
    eu = lambda m, lo, hi: f"EUR {m:,.0f} ({lo:,.0f} - {hi:,.0f})"     # noqa: E731
    row("waves in the year", "waves", lambda m, lo, hi: f"{m:.0f}")
    row("contacts a year (treated)", "contacts_year", n0)
    row("distinct customers contacted", "distinct_contacted", n0)
    row("contacts per distinct customer", "contacts_per_distinct", lambda m, lo, hi: f"{m:.2f}")
    row("listed in the previous wave too", "back_to_back", pc)
    row("listings within 56 days of the same customer's previous one", "relisted_within_56d", pc)
    row("value at risk a year, naive", "risk_naive_eur_year", eu)
    row("value at risk a year, without overlap", "risk_nooverlap_eur_year", eu)
    row("overlap removed", "overlap_share", pc)
    row("value at risk a year, fresh lists x waves", "risk_fresh_lists_eur_year", eu)
    row("value at risk per 1,000 contacts, without overlap", "risk_per_1000_nooverlap_eur", eu)
    row("... an isolated, uncapped wave", "risk_per_1000_fresh_eur", eu)
    for wb in WINBACK:
        row(f"message margin a year at {wb:.0%} win-back", f"margin_{int(wb * 100)}", eu)
        row("... share of annual online revenue", f"margin_{int(wb * 100)}_share_rev",
            lambda m, lo, hi: f"{m:.2%} ({lo:.2%} - {hi:.2%})")
    say()
    a = {f: agg("a", f)[0] for f in ("contacts_year", "margin_10", "risk_per_1000_nooverlap_eur",
                                     "risk_per_1000_fresh_eur", "margin_10_share_rev")}
    a0 = {f: agg("a0", f)[0] for f in ("overlap_share", "risk_nooverlap_eur_year", "risk_naive_eur_year")}
    claim = a["contacts_year"] / 1000 * 3738
    say(f"**The \"~7,000 contacts a year x EUR 3.7k per 1,000\" figure** gives EUR {7 * 3738:,.0f}. It counts the "
        f"10% holdout as contacts (about 540 listed per wave, {a['contacts_year'] / 13:.0f} treated) and assumes every "
        f"wave is as rich as an isolated "
        f"one. Cadence (a) sends {a['contacts_year']:,.0f} contacts a year; at EUR 3.7k per 1,000 that would be EUR "
        f"{claim:,.0f}. Counted without overlap, the year "
        f"brings EUR {a['margin_10']:,.0f} at a 10% win-back ({a['margin_10_share_rev']:.2%} of online revenue): "
        f"EUR {a['risk_per_1000_nooverlap_eur'] * 0.10 * MARGIN:,.0f} per 1,000 contacts, against EUR "
        f"{a['risk_per_1000_fresh_eur'] * 0.10 * MARGIN:,.0f} for an isolated wave. The 28-day cap already removes "
        "the double counting (a customer can come back only after 8 weeks, when the previous window has ended); what "
        "it costs is depth: every other wave has to go further down the ranking. Without the cap (a0), "
        f"{a0['overlap_share']:.0%} of the naive sum is the same customer-days counted twice, and the year reaches "
        f"less (EUR {a0['risk_nooverlap_eur_year']:,.0f} against EUR {agg('a', 'risk_nooverlap_eur_year')[0]:,.0f}): "
        "the cap is worth keeping.")
    say()
    say(f"- **Every 8 weeks (b)** keeps each wave at full richness (EUR {agg('b', 'risk_per_1000_nooverlap_eur')[0]:,.0f}"
        f" per 1,000) but sends half the contacts: EUR {agg('b', 'margin_10')[0]:,.0f} a year at 10%.")
    say(f"- **Weekly 1.25% (c)** reaches as much as (a) (EUR {agg('c', 'margin_10')[0]:,.0f} at 10%) with the same "
        f"volume, but {agg('c', 'overlap_share')[0]:.0%} of its naive sum overlaps: the cap is 4 weeks and the window "
        f"8. Multiplying an isolated weekly list by 52 would overstate the year {agg('c', 'risk_fresh_lists_eur_year')[0] / agg('c', 'risk_nooverlap_eur_year')[0]:.1f}-fold.")
    say("- **Use per year:** a 5% list every 4 weeks with a 28-day cap brings 0.37% / 0.74% / 1.48% of online revenue "
        "in message margin at 5 / 10 / 20% win-back. Quote that, not waves x the isolated per-1,000 figure.")
    say()
    open(out_md, "w").write("\n".join(out) + "\n")
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["score", "simulate", "report", "combined"])
    a.add_argument("rest", nargs="*", type=int)
    a.add_argument("--samples", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "score":
        score(*x.rest)
    elif x.cmd == "simulate":
        simulate(x.samples)
    elif x.cmd == "combined":
        combined(x.samples)
    else:
        report()


if __name__ == "__main__":
    main()
