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
CADENCES = {"a": (4, 0.05, 28), "a0": (4, 0.05, 0), "b": (8, 0.05, 28), "c": (1, 0.0125, 28)}
LABEL = {"a": "5% every 4 weeks, 28-day cap", "a0": "5% every 4 weeks, no cap (reference)",
         "b": "5% every 8 weeks", "c": "1.25% every week, 28-day cap"}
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


def simulate(samples):
    out = {}
    for s in samples:
        d = setup(s)
        files = [os.path.join(d, f"{cp.date(T)}.npz") for T in dates()]
        if not all(os.path.exists(f) for f in files):
            print(f"sample {s}: {sum(os.path.exists(f) for f in files)} of {NW} weeks scored, skipped")
            continue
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


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["score", "simulate"])
    a.add_argument("rest", nargs="*", type=int)
    a.add_argument("--samples", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "score":
        score(*x.rest)
    else:
        simulate(x.samples)


if __name__ == "__main__":
    main()
