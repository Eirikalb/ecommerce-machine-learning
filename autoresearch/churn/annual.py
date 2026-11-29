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


def run_cadence(W, step, budget, cap, thr=None):
    """W: list of per-week dicts (T, ids, elv, y, rate). Returns the listings frame and per-wave stats. With thr
    (data units of expected lost value), each wave lists every eligible customer at or above it instead of a budget."""
    rows, waves = [], []
    last_listed = {}                                        # cid -> last wave day listed (either arm)
    prev = set()
    for w in W[::step]:
        T, ids, elv = w["T"], w["ids"], w["elv"]
        elig = np.ones(len(ids), bool)
        if cap:
            ll = np.array([last_listed.get(int(c), -10 ** 6) for c in ids])
            elig &= ~((T - ll > 0) & (T - ll <= cap))
        if isinstance(thr, str):                             # per-customer cut-off in w["thr"] (C121)
            top = np.flatnonzero(elig & (elv >= w["thr"]))
            k = len(top)
        else:
            k = int(np.ceil(budget * len(ids))) if thr is None else int((elig & (elv >= thr)).sum())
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


def no_overlap(L, weight=None):
    """Value at risk of treated churners with each customer-day counted once (earliest covering wave's rate);
    weight: an optional column of L multiplying each listing's new days (C122: still reachable)."""
    x = L[L.treated & L.churned].sort_values(["cid", "T"]).copy()
    end = x["T"] + H
    prev_end = end.groupby(x["cid"]).transform(lambda s: s.shift(1).cummax()).fillna(-10 ** 6)
    new_days = (end - np.maximum(x["T"], prev_end)).clip(lower=0)
    wv = x[weight] if weight else 1.0
    return float((new_days * x["rate"] * wv).sum()), float(new_days.sum()), float(len(x) * H)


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


CHANNELS = [("app push", 0.0), ("email", 0.002), ("SMS, low", 0.05), ("SMS, high", 0.10),
            ("paid social, low", 0.50), ("paid social, mid", 1.00), ("paid social, high", 2.00)]


def nudge_base(s):
    """Day-14 nudge contacts of the C112 year (after the 10% holdout), whether each buys in 56 days, V56 / V182."""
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
    c, f = ec[i0], ed[i0]
    nx = np.minimum(i0 + 1, len(ek) - 1)
    second = np.where((i0 + 1 < len(ek)) & (ec[nx] == c), ed[nx], 1 << 20)
    dn = f + NUDGE_DAY
    wait = (f >= BURN) & (second > dn)
    buy = wait & (second <= dn + H)
    a = np.searchsorted(ek, c * 2048 + dn, side="right")
    v56 = cs[np.searchsorted(ek, c * 2048 + dn + H, side="right")] - cs[a]
    v182 = cs[np.searchsorted(ek, c * 2048 + dn + 182, side="right")] - cs[a]
    lo, hi = cp.day(T0), cp.day(T0) + 7 * NW
    iy = wait & (dn >= lo) & (dn < hi)
    hold = holdout_arm(c[iy])
    a2, b2 = np.searchsorted(tx.day, [lo, hi])
    return {"c": c[iy][~hold], "d": dn[iy][~hold], "buy": buy[iy][~hold], "V56": float(v56[buy].mean()),
            "V182": float(v182[buy & (dn + 182 <= last)].mean()),
            "revenue": float(tx.price[a2:b2].astype(np.float64).sum() * EUR)}


def on_list(nb, L):
    lt = L[L.treated].groupby("cid")["T"].apply(np.array).to_dict()
    return np.array([any(abs(t - d) < H for t in lt.get(int(cc), ())) for cc, d in zip(nb["c"], nb["d"])])


def channels(samples):
    """C118: per channel cost, how deep the 4-weekly list should go (every eligible customer whose expected lost value
    x win-back x 50% exceeds the cost), and the year's margin net of contact costs, list + day-14 nudge."""
    out = {}
    for s in samples:
        W = load_weeks(s)
        if W is None:
            continue
        nb = nudge_base(s)
        res = {"revenue_year_eur": nb["revenue"], "V56_eur": nb["V56"] * EUR, "nudge_contacts": int(len(nb["c"])),
               "nudge_buy": float(nb["buy"].mean())}
        active = float(np.mean([len(w["ids"]) for w in W[::4]]))
        for name, cost in CHANNELS:
            for wb in WINBACK:
                thr = cost / (wb * MARGIN) / EUR                  # data units of expected lost value
                L, waves = run_cadence(W, 4, None, 28, thr=thr)
                risk, _, _ = no_overlap(L)
                tr = int(L.treated.sum())
                ml = wb * MARGIN * risk * EUR - cost * tr
                both = on_list(nb, L)
                keep = ~both
                per_contact = wb * MARGIN * (1 - nb["buy"][keep].mean()) * nb["V56"] * EUR
                send = per_contact > cost
                n_n = int(keep.sum()) if send else 0
                mn = (wb * MARGIN * float((~nb["buy"][keep]).sum()) * nb["V56"] * EUR - cost * n_n) if send else 0.0
                r = {"cost": cost, "threshold_elv_eur": cost / (wb * MARGIN),
                     "list_per_wave": tr / len(waves), "list_share_active": tr / len(waves) / 0.9 / active,
                     "list_contacts": tr, "list_margin": ml, "list_cost": cost * tr,
                     "nudge_sent": bool(send), "nudge_contacts": n_n, "nudge_margin": mn,
                     "nudge_value_per_contact": per_contact, "total": ml + mn,
                     "share_rev": (ml + mn) / nb["revenue"]}
                res[f"{name}|{int(wb * 100)}"] = r
            print(f"s{s} {name:<18} cost {cost:.3f}: " + "; ".join(
                f"{int(wb * 100)}%: list {res[f'{name}|{int(wb * 100)}']['list_per_wave']:,.0f}/wave "
                f"({res[f'{name}|{int(wb * 100)}']['list_share_active']:.0%}), total EUR "
                f"{res[f'{name}|{int(wb * 100)}']['total']:,.0f} ({res[f'{name}|{int(wb * 100)}']['share_rev']:.2%})"
                for wb in WINBACK), flush=True)
        out[str(s)] = res
    json.dump(out, open(os.path.join(HERE, ".cache", "annual", "channels.json"), "w"), indent=1)


RET_FLAT = (0.25, 0.35, 0.50)


def basket_return_rates(tx, mean=0.35):
    """Per customer-day basket: an assumed return rate that rises with the number of items and with the share of items
    whose product type appears twice or more in the basket (a stand-in for buying several sizes: sizes are not in the
    data), scaled to a spend-weighted mean of `mean`: s = 1 + 0.10 (items - 1) + 1.0 x that share, r = mean x s /
    E_spend[s], capped at 0.9."""
    art = cp._articles().sort_values("article_id")
    aid = art.article_id.values.astype(np.int64)
    pt = art.product_type_no.astype("category").cat.codes.values.astype(np.int64)[np.searchsorted(aid, tx.art)]
    key = tx.cid.astype(np.int64) * 2048 + tx.day
    o = np.argsort(key, kind="stable")
    ks = key[o]
    st = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
    nb = len(st)
    items = np.diff(np.append(st, len(ks))).astype(np.float64)
    spend = np.add.reduceat(tx.price[o].astype(np.float64), st)
    bidx = np.repeat(np.arange(nb), items.astype(np.int64))
    kk = bidx * 4096 + pt[o]
    _, inv, cnt = np.unique(kk, return_inverse=True, return_counts=True)
    dup = np.bincount(bidx, weights=(cnt[inv] >= 2).astype(np.float64), minlength=nb) / items
    s = 1 + 0.10 * (items - 1) + 1.0 * dup
    r = np.minimum(mean * s / ((spend * s).sum() / spend.sum()), 0.9)
    ek = ks[st]
    return {"cid": ek // 2048, "day": ek % 2048, "spend": spend, "r": r, "items": items, "dup": dup}


def returns(samples):
    """C119: the value list, the voucher break-even and the combined programme with value net of assumed returns."""
    out = {}
    for s in samples:
        W = load_weeks(s)
        if W is None:
            continue
        tx = cp._load("full")
        Bk = basket_return_rates(tx)
        nb = nudge_base(s)
        n = int(max(Bk["cid"].max(), max(int(w["ids"].max()) for w in W))) + 1
        scen = {"none": np.zeros(len(Bk["r"]))}
        for r in RET_FLAT:
            scen[f"flat {int(r * 100)}%"] = np.full(len(Bk["r"]), r)
        scen["variable, mean 35%"] = Bk["r"]
        res = {"variable_rate_spend_weighted": float((Bk["spend"] * Bk["r"]).sum() / Bk["spend"].sum()),
               "variable_rate_p10_p90": [float(np.quantile(Bk["r"], 0.1)), float(np.quantile(Bk["r"], 0.9))],
               "dup_share_baskets": float((Bk["dup"] > 0).mean())}
        for name, rr in scen.items():
            net = Bk["spend"] * (1 - rr)
            Wn, reach_g, reach_n, risk1000, nc1000 = [], [], [], [], []
            for w in W:
                T, ids = w["T"], w["ids"]
                m = (Bk["day"] >= T - cp.LOOKBACK) & (Bk["day"] < T)
                nt = np.bincount(Bk["cid"][m], weights=net[m], minlength=n)[ids]
                p = np.where(w["rate"] > 0, w["elv"] / np.maximum(w["rate"] * H, 1e-12), 0.0)
                lost = w["y"] * nt * H / cp.LOOKBACK
                k = int(np.ceil(0.05 * len(ids)))
                tg = np.argsort(-w["elv"], kind="mergesort")[:k]
                tn = np.argsort(-(p * nt), kind="mergesort")[:k]
                reach_g.append(lost[tg].sum() / lost.sum())
                reach_n.append(lost[tn].sum() / lost.sum())
                risk1000.append(lost[tn].sum() / k * 1000 * EUR)
                nc1000.append(w["y"][tn].mean() * 1000)
                Wn.append({**w, "elv": p * nt * H / cp.LOOKBACK, "rate": nt / cp.LOOKBACK})
            L, _ = run_cadence(Wn, 4, 0.05, 28)
            risk, _, _ = no_overlap(L)
            both = on_list(nb, L)
            rbar = float((Bk["spend"] * rr).sum() / Bk["spend"].sum())
            nudge = float((~nb["buy"][~both]).sum() * nb["V56"] * (1 - rbar))
            rk, nk = float(np.mean(risk1000)), float(np.mean(nc1000))
            r_ = {"reach5_gross_ranking": float(np.mean(reach_g)), "reach5_net_ranking": float(np.mean(reach_n)),
                  "risk_per_1000_eur": rk, "churners_per_1000": nk,
                  "break_even_eur5": float(5 * (1000 - nk) / (rk * MARGIN - 5 * nk)) if rk * MARGIN > 5 * nk else float("inf"),
                  "mean_return_rate": rbar, "list_risk_eur": risk * EUR, "nudge_risk_eur": nudge * EUR}
            for wb in WINBACK:
                mg = wb * MARGIN * (risk + nudge) * EUR
                r_[f"combined_{int(wb * 100)}"] = mg
                r_[f"combined_{int(wb * 100)}_share_gross"] = mg / nb["revenue"]
                r_[f"combined_{int(wb * 100)}_share_net"] = mg / (nb["revenue"] * (1 - rbar))
            res[name] = r_
            print(f"s{s} {name:<20} reach5 gross-ranked {r_['reach5_gross_ranking']:.3f} net-ranked "
                  f"{r_['reach5_net_ranking']:.3f}; per 1,000 EUR {rk:,.0f}, BE EUR 5 {r_['break_even_eur5']:.1%}; "
                  f"combined 10% EUR {r_['combined_10']:,.0f} ({r_['combined_10_share_gross']:.2%} of gross, "
                  f"{r_['combined_10_share_net']:.2%} of net)", flush=True)
        out[str(s)] = res
    json.dump(out, open(os.path.join(HERE, ".cache", "annual", "returns.json"), "w"), indent=1)


def returns_report(out_md=os.path.join(HERE, "analysis_returns.md")):
    Rj = json.load(open(os.path.join(HERE, ".cache", "annual", "returns.json")))
    ss = sorted(Rj, key=int)
    out = []
    say = out.append
    names = ["none", "flat 25%", "flat 35%", "flat 50%", "variable, mean 35%"]
    g = lambda k, f: np.array([Rj[s][k][f] for s in ss])   # noqa: E731
    say("# C119: how much the money depends on returns (assumption-driven)")
    say("")
    say("**Everything here is an assumption.** The data has no returns. Value is taken net of a return rate: a flat "
        "25%, 35% or 50% of spend, or a variable rate per basket that rises with the number of items and with the "
        "share of items whose product type appears twice or more in the same basket (a stand-in for buying several "
        "sizes, which the data does not record), scaled to the same 35% spend-weighted mean as the flat case. The "
        "churn model, its rankings and the outcomes are unchanged; only the euro value of each basket is cut. "
        "Margin 50% of net value; no handling cost per return.")
    v0 = Rj[ss[0]]
    say("")
    say(f"Variable rates: 10th–90th percentile of baskets {v0['variable_rate_p10_p90'][0]:.0%}–"
        f"{v0['variable_rate_p10_p90'][1]:.0%}; {np.mean([Rj[s]['dup_share_baskets'] for s in ss]):.0%} of baskets "
        "hold two or more items of one product type. Year as in C112/C115 (weekly-refitted model, five samples); the "
        "programme is the 4-weekly 5% value list plus the day-14 nudge, customers on both counted once.")
    say("")
    say("| returns | 5% list reach of net value at risk: ranked on gross / net value | net value at risk per 1,000 | €5 "
        "voucher break-even | programme margin a year at 10% | share of gross revenue at 5 / 10 / 20% | share of net "
        "revenue at 10% |")
    say("|---|---|---|---|---|---|---|")
    summ = {}
    for nm in names:
        rg, rn = g(nm, "reach5_gross_ranking"), g(nm, "reach5_net_ranking")
        be = g(nm, "break_even_eur5")
        say(f"| {nm} | {rg.mean():.1%} / {rn.mean():.1%} | €{g(nm, 'risk_per_1000_eur').mean() / 1000:,.1f}k | "
            f"{be.mean():.1%} ({be.min():.1%} – {be.max():.1%}) | €{g(nm, 'combined_10').mean() / 1000:,.1f}k "
            f"(€{g(nm, 'combined_10').min() / 1000:,.1f}k – {g(nm, 'combined_10').max() / 1000:,.1f}k) | "
            + " / ".join(f"{g(nm, f'combined_{w}_share_gross').mean():.2%}" for w in (5, 10, 20))
            + f" | {g(nm, 'combined_10_share_net').mean():.2%} |")
        summ[nm] = {"reach5_gross": float(rg.mean()), "reach5_net": float(rn.mean()),
                    "risk_per_1000": float(g(nm, "risk_per_1000_eur").mean()), "break_even_eur5": float(be.mean()),
                    "combined_10": float(g(nm, "combined_10").mean()),
                    **{f"share_gross_{w}": float(g(nm, f"combined_{w}_share_gross").mean()) for w in (5, 10, 20)},
                    "share_net_10": float(g(nm, "combined_10_share_net").mean())}
    say("")
    a, f35, v35 = summ["none"], summ["flat 35%"], summ["variable, mean 35%"]
    say(f"- **A flat return rate scales every euro down and moves nothing else.** The list reaches the same "
        f"{a['reach5_gross']:.1%}, and the programme's share of *net* revenue stays at {a['share_net_10']:.2%}. It cuts "
        f"the money in proportion (35% returns: €{f35['combined_10'] / 1000:,.1f}k a year at 10% instead of "
        f"€{a['combined_10'] / 1000:,.1f}k) and makes vouchers dearer: the €5 break-even rises from "
        f"{a['break_even_eur5']:.1%} to {summ['flat 25%']['break_even_eur5']:.1%} / {f35['break_even_eur5']:.1%} / "
        f"{summ['flat 50%']['break_even_eur5']:.1%}.")
    say(f"- **Returns that rise with basket size hurt more, at the same 35% average.** The value list's best customers "
        f"buy big baskets, so their net value shrinks most: the list reaches {v35['reach5_gross']:.1%} of the net "
        f"value at risk instead of {a['reach5_gross']:.1%}, the €5 break-even is {v35['break_even_eur5']:.1%} "
        f"(flat 35%: {f35['break_even_eur5']:.1%}), and the programme brings {v35['share_net_10']:.2%} of net revenue "
        f"({v35['share_gross_10']:.2%} of gross). Ranking on net value recovers only "
        f"{(v35['reach5_net'] - v35['reach5_gross']) * 100:.1f} points of reach: the value is simply less concentrated.")
    say("- **What to do:** log returns per order line from day one (CASE_OUTLINE §10). Until then, quote money net of "
        "an assumed 35%, and expect vouchers to need a win-back of about 10–13%, not 6%.")
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump(summ, open(os.path.join(HERE, ".cache", "annual", "returns_summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


RET = 0.35          # C121-C122: value net of an assumed 35% returns
EMAIL = 0.002


def consent_flag():
    cu = cp._customers("full")
    f = np.zeros(int(cu.cid.max()) + 1, bool)
    f[cu.cid.values] = cu.FN.values == 1
    return f


def net_weeks(W):
    return [{**w, "elv": w["elv"] * (1 - RET), "rate": w["rate"] * (1 - RET)} for w in W]


def consent(samples):
    """C121: email / push only to customers with the newsletter flag (a proxy for email consent), everyone else
    only through paid social at EUR 1 or EUR 2 per reached customer; value net of 35% returns."""
    out = {}
    for s in samples:
        W = load_weeks(s)
        if W is None:
            continue
        flag = consent_flag()
        Wn = net_weeks(W)
        nb = nudge_base(s)
        nb_flag = flag[np.minimum(nb["c"], len(flag) - 1)]
        tot_lost = sum(float((w["y"] * w["rate"] * H).sum()) for w in Wn)
        un_lost = sum(float((w["y"] * w["rate"] * H)[~flag[w["ids"]]].sum()) for w in Wn)
        res = {"flag_share_active": float(np.mean([flag[w["ids"]].mean() for w in W])),
               "unflagged_share_value_at_risk": un_lost / tot_lost, "revenue_year_eur": nb["revenue"]}
        L5, _ = run_cadence(Wn, 4, 0.05, 28)
        t5 = L5[L5.treated & L5.churned]
        res["unflagged_share_list5_value_at_risk"] = float(
            (t5.rate[~flag[t5.cid.values]]).sum() / max(t5.rate.sum(), 1e-12))
        for social in (None, 1.0, 2.0):
            for wb in WINBACK:
                tf = EMAIL / (wb * MARGIN) / EUR
                tu = (social / (wb * MARGIN) / EUR) if social else np.inf
                for w in Wn:
                    w["thr"] = np.where(flag[w["ids"]], tf, tu)
                L, waves = run_cadence(Wn, 4, None, 28, thr="per")
                risk, _, _ = no_overlap(L)
                tr = L[L.treated]
                fl = flag[tr.cid.values]
                cost = EMAIL * fl.sum() + (social or 0) * (~fl).sum()
                ml = wb * MARGIN * risk * EUR - cost
                both = on_list(nb, L)
                pc = wb * MARGIN * (1 - nb["buy"].mean()) * nb["V56"] * (1 - RET) * EUR
                mn = 0.0
                for grp, c_ in ((nb_flag, EMAIL), (~nb_flag, social)):
                    if c_ is None or pc <= c_:
                        continue
                    k = grp & ~both
                    mn += wb * MARGIN * float((~nb["buy"][k]).sum()) * nb["V56"] * (1 - RET) * EUR - c_ * int(k.sum())
                tag = f"social {social:.0f}" if social else "flagged only"
                res[f"{tag}|{int(wb * 100)}"] = {
                    "list_contacts_flagged": int(fl.sum()), "list_contacts_unflagged": int((~fl).sum()),
                    "list_margin": ml, "nudge_margin": mn, "total": ml + mn,
                    "share_gross": (ml + mn) / nb["revenue"], "share_net": (ml + mn) / (nb["revenue"] * (1 - RET))}
                r = res[f"{tag}|{int(wb * 100)}"]
                print(f"s{s} {tag:<13} {int(wb * 100)}%: contacts flagged {r['list_contacts_flagged']:,} unflagged "
                      f"{r['list_contacts_unflagged']:,}; list EUR {ml:,.0f} nudge EUR {mn:,.0f}; total "
                      f"{r['share_gross']:.2%} of gross / {r['share_net']:.2%} of net", flush=True)
        print(f"s{s}: flagged {res['flag_share_active']:.1%} of the active; unflagged hold "
              f"{res['unflagged_share_value_at_risk']:.1%} of the value at risk, "
              f"{res['unflagged_share_list5_value_at_risk']:.1%} of the 5% list's", flush=True)
        out[str(s)] = res
    json.dump(out, open(os.path.join(HERE, ".cache", "annual", "consent.json"), "w"), indent=1)


UNSUB = (0.0, 0.001, 0.003, 0.005)
FAT_CAD = {"weekly, 28-day cap": (1, 28), "every 4 weeks, 28-day cap": (4, 28), "every 8 weeks": (8, 0)}
FAT_DEPTH = (0.05, 0.10, 0.25, 0.50, 1.00)


def run_fatigue(Wn, flag, step, cap, depth, u, n):
    """Email to flagged customers only: each wave the top `depth` share of the flagged active base by net expected
    lost value (eligible after the cap), 10% holdout. Each email leaves the customer subscribed with probability
    1 - u; value and cost of later emails are weighted by that probability (expected-value treatment)."""
    reach = np.ones(n)
    last = np.full(n, -10 ** 6)
    rows, sent = [], 0.0
    for w in Wn[::step]:
        T, ids, elv = w["T"], w["ids"], w["elv"]
        fl = flag[ids]
        elig = fl.copy()
        if cap:
            elig &= ~((T - last[ids] > 0) & (T - last[ids] <= cap))
        k = int(np.ceil(depth * fl.sum()))
        order = np.argsort(-np.where(elig, elv, -1.0), kind="mergesort")
        top = order[:min(k, int(elig.sum()))]
        c = ids[top]
        hold = w["hold"][top]
        wt = reach[c]
        rows.append(pd.DataFrame({"cid": c, "T": T, "treated": ~hold, "churned": w["y"][top].astype(bool),
                                  "rate": w["rate"][top], "wt": wt}))
        sent += float(wt[~hold].sum())
        last[c] = T
        reach[c[~hold]] *= (1 - u)
    L = pd.concat(rows, ignore_index=True)
    return L, sent, float((1 - reach[np.unique(L.cid[L.treated])]).mean())


def fatigue(samples):
    """C122: the email depth and cadence that maximise the year's margin under assumed unsubscribe rates."""
    out = {}
    for s in samples:
        W = load_weeks(s)
        if W is None:
            continue
        flag = consent_flag()
        Wn = net_weeks(W)
        n = int(max(len(flag), max(int(w["ids"].max()) for w in Wn) + 1))
        flag = np.pad(flag, (0, n - len(flag)))
        rev = nudge_base(s)["revenue"]
        res = {"revenue_year_eur": rev}
        for u in UNSUB:
            for cad, (step, cap) in FAT_CAD.items():
                for dp in FAT_DEPTH:
                    L, sent, lost_sub = run_fatigue(Wn, flag, step, cap, dp, u, n)
                    risk, _, _ = no_overlap(L, weight="wt")
                    r = {"emails": sent, "unsubscribed_share": lost_sub}
                    for wb in WINBACK:
                        r[f"margin_{int(wb * 100)}"] = wb * MARGIN * risk * EUR - EMAIL * sent
                    r["share_net_10"] = r["margin_10"] / (rev * (1 - RET))
                    res[f"{u}|{cad}|{dp}"] = r
            best = max((k for k in res if k.startswith(f"{u}|")), key=lambda k: res[k]["margin_10"])
            print(f"s{s} unsub {u:.1%}: best at 10% = {best.split('|')[1]}, depth {best.split('|')[2]}: EUR "
                  f"{res[best]['margin_10']:,.0f} ({res[best]['share_net_10']:.2%} of net revenue), unsubscribed "
                  f"{res[best]['unsubscribed_share']:.1%}; the cap-limited 4-weekly list EUR "
                  f"{res[f'{u}|every 4 weeks, 28-day cap|1.0']['margin_10']:,.0f}", flush=True)
        out[str(s)] = res
        f = os.path.join(HERE, ".cache", "annual", f"fatigue_s{s}.json")
        json.dump(res, open(f, "w"), indent=1)


def consent_report(out_md=os.path.join(HERE, "analysis_consent.md")):
    Cj = json.load(open(os.path.join(HERE, ".cache", "annual", "consent.json")))
    ss = sorted(Cj, key=int)
    F = {s: json.load(open(os.path.join(HERE, ".cache", "annual", f"fatigue_s{s}.json"))) for s in ss
         if os.path.exists(os.path.join(HERE, ".cache", "annual", f"fatigue_s{s}.json"))}
    CH = json.load(open(os.path.join(HERE, ".cache", "annual", "channels_summary.json")))
    out = []
    say = out.append
    g = lambda k, f: np.array([Cj[s][k][f] for s in ss])   # noqa: E731
    say("# C121–C122: consent and unsubscribes (Villoid replica, assumption-driven)")
    say("")
    say("## C121: only consented customers by email")
    say("")
    fs = np.mean([Cj[s]["flag_share_active"] for s in ss])
    un = np.array([Cj[s]["unflagged_share_value_at_risk"] for s in ss])
    un5 = np.array([Cj[s]["unflagged_share_list5_value_at_risk"] for s in ss])
    say(f"**Assumptions.** The newsletter flag in the customer file stands in for email consent: it is a proxy, a "
        f"Sep 2020 snapshot, not a consent record. {fs:.0%} of the active base carries it. Flagged customers get email "
        "(€0.002) and push; everyone else only paid social at €1 or €2 per reached customer, or nothing. Value net of "
        "an assumed 35% returns; win-back assumed the same at every depth; the C112 year, five samples.")
    say("")
    say(f"**Where the value sits.** Unflagged customers hold {un.mean():.0%} ({un.min():.0%}–{un.max():.0%}) of the "
        f"year's value at risk and {un5.mean():.0%} of the 5% value list's: most of the money is with customers email "
        "cannot reach.")
    say("")
    say("| unflagged customers reached by | win-back | contacts a year: email / paid social | margin a year, list + "
        "nudge | share of gross / net revenue (min – max of net) |")
    say("|---|---|---|---|---|")
    summ = {"flag_share": float(fs), "unflagged_value_share": float(un.mean()), "unflagged_list5_share": float(un5.mean())}
    for tag, lab in (("flagged only", "nobody (email only)"), ("social 1", "paid social at €1"),
                     ("social 2", "paid social at €2")):
        for wb in WINBACK:
            k = f"{tag}|{int(wb * 100)}"
            sg, sn = g(k, "share_gross"), g(k, "share_net")
            say(f"| {lab} | {wb:.0%} | {g(k, 'list_contacts_flagged').mean():,.0f} / "
                f"{g(k, 'list_contacts_unflagged').mean():,.0f} | €{g(k, 'total').mean() / 1000:,.1f}k | "
                f"{sg.mean():.2%} / {sn.mean():.2%} ({sn.min():.2%} – {sn.max():.2%}) |")
            summ[k] = {"total": float(g(k, "total").mean()), "share_gross": float(sg.mean()),
                       "share_net": float(sn.mean()), "share_net_min": float(sn.min()), "share_net_max": float(sn.max())}
    say("")
    allmail = CH["email|10"]["total"] * (1 - RET)
    say(f"- **Consent cuts the cheap channels to a third.** Email only to the flagged brings "
        f"€{summ['flagged only|10']['total'] / 1000:,.1f}k a year at a 10% win-back, against about "
        f"€{allmail / 1000:,.0f}k if everyone could be emailed (C118 net of the same 35% returns).")
    say(f"- **Paid social for the rest pays only at the stronger win-backs:** at €1 it adds "
        f"€{(summ['social 1|10']['total'] - summ['flagged only|10']['total']) / 1000:,.1f}k at 10% and "
        f"€{(summ['social 1|20']['total'] - summ['flagged only|20']['total']) / 1000:,.1f}k at 20%; at €2, "
        f"€{(summ['social 2|10']['total'] - summ['flagged only|10']['total']) / 1000:,.1f}k at 10%. At 5% it adds "
        "almost nothing.")
    say("- **Growing consent is worth more than any model gain here:** each flagged customer moved from paid-social-"
        "only to email makes their whole value reachable at a cost of cents.")
    say("")
    if F:
        say("## C122: unsubscribes (assumed rates)")
        say("")
        say("**Assumptions.** Each email unsubscribes the customer with probability 0.1%, 0.3% or 0.5%; an "
            "unsubscribed customer gets no more email that year (treated in expectation). Email to consented "
            "(flagged) customers only, €0.002 each, net of 35% returns, the same win-back at every depth. Searched: "
            "cadence (weekly with the 28-day cap, every 4 weeks with the cap, every 8 weeks) × depth (5%, 10%, 25%, "
            "50%, 100% of the flagged active base per wave).")
        say("")
        say("| unsubscribe per email | best cadence and depth at 10% | margin a year at 10% | unsubscribed by year end "
            "| the 4-weekly list as deep as the cap allows (C118) | the 4-weekly 5% list |")
        say("|---|---|---|---|---|---|")
        fs_ = list(F)
        for u in UNSUB:
            keys = [k for k in F[fs_[0]] if k.startswith(f"{u}|")]
            mean = {k: float(np.mean([F[s][k]["margin_10"] for s in fs_])) for k in keys}
            best = max(mean, key=mean.get)
            uns = float(np.mean([F[s][best]["unsubscribed_share"] for s in fs_]))
            capk, k5 = f"{u}|every 4 weeks, 28-day cap|1.0", f"{u}|every 4 weeks, 28-day cap|0.05"
            say(f"| {u:.1%} | {best.split('|')[1]}, {float(best.split('|')[2]):.0%} | €{mean[best] / 1000:,.1f}k | "
                f"{uns:.1%} | €{mean[capk] / 1000:,.1f}k | €{mean[k5] / 1000:,.1f}k |")
            summ[f"unsub {u}"] = {"best": best, "margin_10": mean[best], "unsubscribed": uns,
                                  "cap_limited_4weekly": mean[capk], "list5_4weekly": mean[k5]}
        say("")
        b0, b5 = summ["unsub 0.0"], summ["unsub 0.005"]
        say(f"- **At these rates unsubscribes do not limit depth within a year.** The best plan is the same at every "
            f"rate (everyone the cap allows, every week), and 0.5% per email costs "
            f"{1 - b5['margin_10'] / b0['margin_10']:.1%} of the year's email margin while {b5['unsubscribed']:.1%} of "
            "the contacted unsubscribe.")
        say(f"- **The weekly cadence beats the 4-weekly one** (€{b0['margin_10'] / 1000:,.1f}k vs "
            f"€{b0['cap_limited_4weekly'] / 1000:,.1f}k), because with a 28-day cap a customer is reached about every "
            "5 weeks instead of every 8. Both assume a customer responds as well to the tenth email of the year as "
            "to the first.")
        say("- **What this leaves out:** response that falls with frequency, the unsubscribed customer's value in "
            "later years, and complaints. Those, not the unsubscribe rate, decide the real depth; a 50/50 test of "
            "weekly against 4-weekly on the consented base measures them.")
        say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump(summ, open(os.path.join(HERE, ".cache", "annual", "consent_summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


def bgonly(samples):
    """C127: the programme with BG/NBD x trailing spend alone (refitted at each 4-weekly wave = monthly), against the
    full model's weekly scores, both under cadence (a), the day-14 nudge and 35% returns."""
    import churn_train as ct
    out = {}
    for s in samples:
        W = load_weeks(s)
        if W is None:
            continue
        ct.TAU_W = H / 7.0
        tx = cp._load("full")
        rng = np.random.default_rng(0)
        Wbg, fit_s = [], []
        for w in W[::4]:
            t1 = time.time()
            names, B = ct.bg_features(tx, w["T"], w["ids"].astype(np.int32), rng)
            fit_s.append(time.time() - t1)
            p = B[:, names.index("bg_p_churn")].astype(np.float64)
            Wbg.append({**w, "elv": p * w["rate"] * H})
        nb = nudge_base(s)
        res = {"bg_fit_seconds": float(np.mean(fit_s)), "revenue_year_eur": nb["revenue"]}
        for nm, L in (("full model", run_cadence(net_weeks(W), 4, 0.05, 28)[0]),
                      ("BG/NBD x spend", run_cadence(net_weeks(Wbg), 1, 0.05, 28)[0])):
            risk, _, _ = no_overlap(L)
            both = on_list(nb, L)
            nudge = float((~nb["buy"][~both]).sum() * nb["V56"] * (1 - RET))
            r = {"list_risk_eur": risk * EUR, "nudge_risk_eur": nudge * EUR, "contacts": int(L.treated.sum())}
            for wb in WINBACK:
                m = wb * MARGIN * (risk + nudge) * EUR
                r[f"margin_{int(wb * 100)}"] = m
                r[f"share_net_{int(wb * 100)}"] = m / (nb["revenue"] * (1 - RET))
            res[nm] = r
        # single-wave reach of the 5% list at the 13 wave dates
        reach = {"full model": [], "BG/NBD x spend": []}
        for wf, wg in zip(W[::4], Wbg):
            lost = wf["y"] * wf["rate"]
            k = int(np.ceil(0.05 * len(lost)))
            for nm, e in (("full model", wf["elv"]), ("BG/NBD x spend", wg["elv"])):
                top = np.argsort(-e, kind="mergesort")[:k]
                reach[nm].append(float(lost[top].sum() / lost.sum()))
        for nm in reach:
            res[nm]["reach5"] = float(np.mean(reach[nm]))
        out[str(s)] = res
        print(f"s{s}: BG fit {res['bg_fit_seconds']:.2f}s; reach5 full {res['full model']['reach5']:.3f} BG "
              f"{res['BG/NBD x spend']['reach5']:.3f}; at 10%: full EUR {res['full model']['margin_10']:,.0f} "
              f"({res['full model']['share_net_10']:.2%}) BG EUR {res['BG/NBD x spend']['margin_10']:,.0f} "
              f"({res['BG/NBD x spend']['share_net_10']:.2%})", flush=True)
    json.dump(out, open(os.path.join(HERE, ".cache", "annual", "bgonly.json"), "w"), indent=1)


def fullcost():
    """C127: one full-model fit on replica sample 0 at 2020-02-04: wall time and the number of features."""
    setup(0)
    import churn_train as ct
    ct.DUMP_TAG = ""
    tx = cp._load("full")
    cu, ar = cp._customers("full"), cp._articles()
    T = cp.day("2020-02-04")
    t1 = time.time()
    ct.fit_predict(cp.Ctx(tx, T, "full", cu, ar))
    r = {"fit_seconds": time.time() - t1, "features": len(ct.LAST["names"]),
         "inputs": "purchases (date, customer, article, price, channel), article attributes, customer age and "
                   "postal code, CLIP-free; product and postal statistics, BG/NBD outputs, market and season features"}
    json.dump(r, open(os.path.join(HERE, ".cache", "annual", "fullcost.json"), "w"), indent=1)
    print(r)


def pick_weeks(score, n=13, gap=3):
    """Greedy: the n weeks with the highest score, at least `gap` weeks apart."""
    chosen = []
    for i in np.argsort(-np.asarray(score), kind="mergesort"):
        if all(abs(i - j) >= gap for j in chosen):
            chosen.append(int(i))
        if len(chosen) == n:
            break
    return sorted(chosen)


def timing(samples):
    """C128: a wave's value by calendar month and by the sale exposure of its 56-day window; schedules at the same
    budget (13 waves of a 5% list), value net of 35% returns, cap 28 days on both arms."""
    cd = json.load(open(os.path.join(HERE, "case_data.json")))
    pw = {w["week_start"]: w["discount_share"] for w in cd["c94"]["promotion_weeks"]["weeks"]}
    out = {}
    for s in samples:
        W = load_weeks(s)
        if W is None:
            continue
        Wn = net_weeks(W)
        rev = nudge_base(s)["revenue"]
        rows = []
        for i, w in enumerate(Wn):
            k = int(np.ceil(0.05 * len(w["ids"])))
            top = np.argsort(-w["elv"], kind="mergesort")[:k]
            tr = top[~w["hold"][top]]
            lost = w["y"] * w["rate"] * H
            disc = [pw.get(cp.date(w["T"] + 7 * j)) for j in range(8)]
            disc = [d for d in disc if d is not None]
            rows.append({"i": i, "T": cp.date(w["T"]), "month": cp.date(w["T"])[:7],
                         "risk_per_1000": float(lost[tr].sum() / max(len(tr), 1) * 1000 * EUR),
                         "churners_per_1000": float(w["y"][tr].mean() * 1000),
                         "reach": float(lost[top].sum() / lost.sum()),
                         "pred_per_1000": float(w["elv"][tr].sum() / max(len(tr), 1) * 1000 * EUR),
                         "fresh_eur": float(lost[tr].sum() * EUR),
                         "discount_window": float(np.mean(disc)) if disc else None})
        sched = {f"even, offset {o}": list(range(o, NW, 4)) for o in range(4)}
        sched["best 13 weeks, hindsight (realised value)"] = pick_weeks([r["fresh_eur"] for r in rows])
        sched["best 13 weeks, by the model's predicted value"] = pick_weeks([r["pred_per_1000"] for r in rows])
        res = {"weeks": rows, "revenue_year_eur": rev, "schedules": {}}
        for nm, wk in sched.items():
            L, _ = run_cadence([Wn[i] for i in wk], 1, 0.05, 28)
            risk, _, _ = no_overlap(L)
            r = {"weeks": [rows[i]["T"] for i in wk], "contacts": int(L.treated.sum())}
            for wb in WINBACK:
                m = wb * MARGIN * risk * EUR
                r[f"margin_{int(wb * 100)}"] = m
                r[f"share_net_{int(wb * 100)}"] = m / (rev * (1 - RET))
            res["schedules"][nm] = r
            print(f"s{s} {nm:<46} contacts {r['contacts']:,} list margin at 10% EUR {r['margin_10']:,.0f} "
                  f"({r['share_net_10']:.2%} of net revenue)", flush=True)
        out[str(s)] = res
    json.dump(out, open(os.path.join(HERE, ".cache", "annual", "timing.json"), "w"), indent=1)


def timing_report(out_md=os.path.join(HERE, "analysis_timing_year.md")):
    Tj = json.load(open(os.path.join(HERE, ".cache", "annual", "timing.json")))
    ss = sorted(Tj, key=int)
    out = []
    say = out.append
    import pandas as _pd
    R = _pd.DataFrame([dict(r, s=s) for s in ss for r in Tj[s]["weeks"]])
    say("# C128: when in the year to send (Villoid replica, five samples)")
    say("")
    say("Each week of the C112 year (2019-08-06 .. 2020-07-28): what a single 5% value-list wave sent that week would "
        "reach, net of an assumed 35% returns (treated customers, 10% holdout). Sale exposure = the mean discount "
        "share of the 8 weeks after the wave (C94's weekly index, full H&M). **Season and promotion cannot be "
        "separated:** the big sales are the season ends (January, June–July), and 2020 adds the lockdowns.")
    say("")
    say("| month of the wave | value at risk per 1,000 contacts | churners per 1,000 | share of the base's value at risk "
        "reached |")
    say("|---|---|---|---|")
    mm = R.groupby("month").agg(risk=("risk_per_1000", "mean"), ch=("churners_per_1000", "mean"), reach=("reach", "mean"))
    for mo, x in mm.iterrows():
        say(f"| {mo} | €{x.risk / 1000:,.1f}k | {x.ch:,.0f} | {x.reach:.1%} |")
    say("")
    Rd = R.dropna(subset=["discount_window"])
    q = Rd.discount_window.quantile([0.25, 0.75]).values
    hi, lo = Rd[Rd.discount_window >= q[1]], Rd[Rd.discount_window <= q[0]]
    say(f"**Around sales:** waves whose 8 weeks hold the most discounting (top quarter, discount share ≥ "
        f"{q[1]:.0%}) reach €{hi.risk_per_1000.mean() / 1000:,.1f}k per 1,000 with {hi.churners_per_1000.mean():,.0f} "
        f"churners; the least discounted quarter (≤ {q[0]:.0%}) €{lo.risk_per_1000.mean() / 1000:,.1f}k with "
        f"{lo.churners_per_1000.mean():,.0f}. Correlation of a wave's value at risk with its sale exposure: "
        f"{Rd.discount_window.corr(Rd.risk_per_1000):+.2f}.")
    say("")
    say("**Schedules at the same budget** (13 waves of a 5% list, 28-day cap, at least 3 weeks apart for the picked "
        "ones), list only (the nudge does not depend on the calendar):")
    say("")
    say("| schedule | list margin a year at 5 / 10 / 20% | share of net revenue at 10% (min – max) |")
    say("|---|---|---|")
    names = list(Tj[ss[0]]["schedules"])
    summ = {}
    even = [np.mean([Tj[s]["schedules"][f"even, offset {o}"]["margin_10"] for o in range(4)]) for s in ss]
    for nm in names:
        g = lambda f: np.array([Tj[s]["schedules"][nm][f] for s in ss])   # noqa: E731
        sh = g("share_net_10")
        say(f"| {nm} | " + " / ".join(f"€{g(f'margin_{w}').mean() / 1000:,.1f}k" for w in (5, 10, 20))
            + f" | {sh.mean():.2%} ({sh.min():.2%} – {sh.max():.2%}) |")
        summ[nm] = {"margin_10": float(g("margin_10").mean()), "share_net_10": float(sh.mean()),
                    "weeks": Tj[ss[0]]["schedules"][nm]["weeks"]}
    say("")
    bh = summ["best 13 weeks, hindsight (realised value)"]
    bp = summ["best 13 weeks, by the model's predicted value"]
    e = float(np.mean(even))
    say(f"- **A wave is worth more in some months, but not much more:** December is the richest "
        f"(€{mm.risk.max() / 1000:,.1f}k per 1,000), May the poorest (€{mm.risk.min() / 1000:,.1f}k), about ±12% "
        "around the year's mean; sale-heavy windows are about 6% richer.")
    say(f"- **The even schedule is close to the best one.** Picking the 13 richest weeks with hindsight adds "
        f"{bh['margin_10'] / e - 1:+.1%} at 10%; picking them by the model's predicted value, which is known at the "
        f"time, {bp['margin_10'] / e - 1:+.1%}. The offset of an even schedule moves the year by "
        f"{(max(summ[f'even, offset {o}']['margin_10'] for o in range(4)) / min(summ[f'even, offset {o}']['margin_10'] for o in range(4)) - 1):.1%}. "
        "Bunching waves into the rich weeks costs more than it gains: the 28-day cap keeps the last wave's customers "
        "off the next one, so close waves go deeper into the ranking.")
    say(f"- **The hindsight schedule's weeks (sample 0):** {', '.join(bh['weeks'])}.")
    say("- **Reading it:** one year cannot separate season from sale or from the 2020 lockdown, and the picked "
        "calendar is chosen on the year it is scored on. Keep the even 4-weekly rhythm, which is simple to run and "
        "measure, and revisit the calendar after a full year of Villoid's own waves.")
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump({"by_month": mm.reset_index().to_dict("records"), "discount_top_q": float(hi.risk_per_1000.mean()),
               "discount_bottom_q": float(lo.risk_per_1000.mean()),
               "corr": float(Rd.discount_window.corr(Rd.risk_per_1000)), "schedules": summ, "even_margin_10": e},
              open(os.path.join(HERE, ".cache", "annual", "timing_summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


def bgonly_report(out_md=os.path.join(HERE, "analysis_bgonly.md")):
    B = json.load(open(os.path.join(HERE, ".cache", "annual", "bgonly.json")))
    FC = json.load(open(os.path.join(HERE, ".cache", "annual", "fullcost.json")))
    ss = sorted(B, key=int)
    out = []
    say = out.append
    g = lambda nm, f: np.array([B[s][nm][f] for s in ss])   # noqa: E731
    say("# C127: start with the simple model? BG/NBD × trailing spend against the full model")
    say("")
    say("The C112 year on five samples, cadence (a) (5% every 4 weeks, 28-day cap on both arms, 10% holdout), the "
        "day-14 nudge, value net of an assumed 35% returns. The full model is the weekly-refitted gradient-boosted "
        "churn model; the simple one ranks by BG/NBD P(no purchase in 56 days) × trailing-180-day spend, refitted at "
        "every wave (monthly). Means of five samples, min – max.")
    say("")
    say("| | full model | BG/NBD × spend |")
    say("|---|---|---|")
    for lab, f, fmt in (("5% list reach of the value at risk (one wave)", "reach5", lambda v: f"{v:.1%}"),
                        ("contacts a year", "contacts", lambda v: f"{v:,.0f}")):
        say(f"| {lab} | {fmt(g('full model', f).mean())} | {fmt(g('BG/NBD x spend', f).mean())} |")
    for w in (5, 10, 20):
        a, b = g("full model", f"margin_{w}"), g("BG/NBD x spend", f"margin_{w}")
        sa, sb = g("full model", f"share_net_{w}"), g("BG/NBD x spend", f"share_net_{w}")
        say(f"| programme margin a year at {w}% (share of net revenue) | €{a.mean() / 1000:,.1f}k ({sa.mean():.2%}) | "
            f"€{b.mean() / 1000:,.1f}k ({sb.mean():.2%}) |")
    d = g("BG/NBD x spend", "margin_10") / g("full model", "margin_10") - 1
    say(f"| difference at 10%, per sample | | {d.mean():+.1%} ({d.min():+.1%} – {d.max():+.1%}) |")
    say(f"| fit time per refit, replica | {FC['fit_seconds']:.0f} s | "
        f"{np.mean([B[s]['bg_fit_seconds'] for s in ss]):.2f} s |")
    say(f"| inputs per customer | {FC['features']} features | 4 numbers: purchase days, first and last purchase day, "
        "spend |")
    say("| data needed | purchases with article and channel, the article file, customer age and postal code, "
        "product and postal statistics, market and season series | the purchase log alone (customer, day, amount) |")
    say("")
    say(f"- **The simple model does the job.** Over a year it reaches the same share of the value at risk and brings "
        f"the same money ({d.mean():+.1%} at 10%, inside ±1% on every sample), at a fraction of a second per refit "
        "and with nothing but the purchase log.")
    say("- **Why the full model's edge disappears:** its PR-AUC lead (0.851 against RFM's 0.813, CASE_NUMBERS §1) "
        "is about *who* lapses; the money is about *whose* lapse costs, and that is mostly trailing spend, which both "
        "use. C60 found the same on one wave (BG/NBD 20.5% / 33.1% vs model 20.5% / 33.0%).")
    say("- **For Villoid: start with BG/NBD × spend** as a small nightly script on the order table (the `lifetimes` "
        "package or 40 lines of SciPy). Keep the full model "
        "for what it adds elsewhere: reasons for the CRM text, segment rules, and new data (engagement, returns) when "
        "it arrives.")
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump({"full": {k: float(g("full model", k).mean()) for k in ("reach5", "margin_5", "margin_10", "margin_20",
                                                                       "share_net_5", "share_net_10", "share_net_20")},
               "bg": {k: float(g("BG/NBD x spend", k).mean()) for k in ("reach5", "margin_5", "margin_10", "margin_20",
                                                                         "share_net_5", "share_net_10", "share_net_20")},
               "diff10": float(d.mean()), "diff10_min": float(d.min()), "diff10_max": float(d.max()),
               "fit_full_s": FC["fit_seconds"], "fit_bg_s": float(np.mean([B[s]["bg_fit_seconds"] for s in ss])),
               "features_full": FC["features"]},
              open(os.path.join(HERE, ".cache", "annual", "bgonly_summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


def channels_report(out_md=os.path.join(HERE, "analysis_channels.md")):
    Cj = json.load(open(os.path.join(HERE, ".cache", "annual", "channels.json")))
    ss = sorted(Cj, key=int)
    out = []
    say = out.append
    g = lambda k, f: np.array([Cj[s][k][f] for s in ss])   # noqa: E731
    rev = np.mean([Cj[s]["revenue_year_eur"] for s in ss])
    v56 = np.mean([Cj[s]["V56_eur"] for s in ss])
    say("# C118: what a contact costs, and how deep the list should go (Villoid replica)")
    say("")
    say("**Assumptions, stated plainly.** Cost per contact: app push €0 (and every customer assumed to have the app), "
        "email €0.002, SMS €0.05 / €0.10, paid-social retargeting €0.50 / €1.00 / €2.00 per customer reached. Every "
        "customer is assumed reachable on every channel (no consent or reach data). The win-back rate is assumed the "
        "same at every depth of the list, which flatters deep lists. Only the contact is costed: no voucher, no "
        "creative or set-up cost.")
    say("")
    say("**Set-up.** The year of C112 (weekly-refitted model, 2019-08-06 .. 2020-07-28, five samples), a list every 4 "
        "weeks with the 28-day cap on both arms and the 10% holdout. Each wave lists every eligible customer whose "
        "expected lost value × win-back × 50% margin exceeds the cost. The day-14 nudge is sent when its value per "
        f"contact (win-back × 50% × the share who would not buy × €{v56:.0f}, the 56-day spend of a returner) "
        "exceeds the cost; customers on both are counted on the list. Margin a year = recovered margin − contact "
        f"costs, as a share of the replica's €{rev / 1e6:.2f}M online revenue. Means of five samples.")
    say("")
    say("| channel, cost per contact | win-back | list cut-off: expected lost value | list per wave (share of the "
        "active) | list margin a year | nudge | margin a year, list + nudge | share of revenue (min – max) |")
    say("|---|---|---|---|---|---|---|---|")
    summ = {}
    for name, cost in CHANNELS:
        for wb in WINBACK:
            k = f"{name}|{int(wb * 100)}"
            sh = g(k, "share_rev")
            nud = g(k, "nudge_margin").mean()
            sent = all(Cj[s][k]["nudge_sent"] for s in ss)
            say(f"| {name}, €{cost:.3f} | {wb:.0%} | €{cost / (wb * MARGIN):,.2f} | {g(k, 'list_per_wave').mean():,.0f} "
                f"({g(k, 'list_share_active').mean():.0%}) | €{g(k, 'list_margin').mean():,.0f} | "
                f"{'€' + format(nud, ',.0f') if sent else 'not sent'} | €{g(k, 'total').mean():,.0f} | "
                f"{sh.mean():.2%} ({sh.min():.2%} – {sh.max():.2%}) |")
            summ[k] = {"cost": cost, "winback": wb, "list_per_wave": float(g(k, "list_per_wave").mean()),
                       "list_share_active": float(g(k, "list_share_active").mean()),
                       "list_margin": float(g(k, "list_margin").mean()), "nudge_margin": float(nud),
                       "nudge_sent": sent, "total": float(g(k, "total").mean()), "share_rev": float(sh.mean()),
                       "share_rev_min": float(sh.min()), "share_rev_max": float(sh.max())}
    say("")
    e10, s10 = summ["email|10"], summ["SMS, high|10"]
    p5, p10, p20 = summ["paid social, mid|5"], summ["paid social, mid|10"], summ["paid social, mid|20"]
    say(f"- **Email and app push pay at any depth:** the cut-off is a few cents of expected lost value, so each wave "
        f"takes everyone the cap allows ({e10['list_share_active']:.0%} of the active base, about "
        f"{e10['list_per_wave']:,.0f} customers) and the year brings €{e10['total']:,.0f} at a 10% win-back "
        f"({e10['share_rev']:.2%} of revenue), against €19.5k for the 5% list. That assumes a customer far down the "
        "list is won back as often as one at the top; it is the ceiling, and the real limits on these channels are "
        "consent, fatigue and unsubscribes, not cost.")
    say(f"- **SMS pays almost as widely:** at €0.10 and 10% the list still covers {s10['list_share_active']:.0%} of "
        f"the active base, €{s10['total']:,.0f} a year.")
    say(f"- **Paid social pays only on a short list:** at €1 per reached customer the list is "
        f"{p5['list_share_active']:.0%} / {p10['list_share_active']:.0%} / {p20['list_share_active']:.0%} of the active "
        f"base at 5 / 10 / 20% win-back, worth €{p5['total']:,.0f} / €{p10['total']:,.0f} / €{p20['total']:,.0f} a year. "
        "At €2 and 5% it is barely worth running. Use it for the top of the value list, where the expected lost "
        "value per customer is highest, and only once the holdout has measured a win-back.")
    nv = {w: float(g(f"email|{w}", "nudge_value_per_contact").mean()) for w in (5, 10, 20)}
    say(f"- **The day-14 nudge** is worth €{nv[5]:.2f} / €{nv[10]:.2f} / €{nv[20]:.2f} per contact at 5 / 10 / 20% "
        "win-back: email, push and SMS always pay, paid social at €0.50–1.00 already at 5%, at €2 from 10%. On the "
        "cheap channels it adds almost nothing on top of the list: a waiting new customer is active and above a "
        "cut-off of a few cents, so the deep list already holds nearly every nudge contact (counted once, on the "
        "list). The nudge matters where the list is short, on paid social, or as its own message with its own "
        "content (C116).")
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump(summ, open(os.path.join(HERE, ".cache", "annual", "channels_summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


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
    a.add_argument("cmd", choices=["score", "simulate", "report", "combined", "channels", "channels_report",
                                   "returns", "returns_report", "consent", "fatigue", "consent_report", "bgonly",
                                   "timing", "timing_report", "fullcost", "bgonly_report"])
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
    elif x.cmd == "channels":
        channels(x.samples)
    elif x.cmd == "channels_report":
        channels_report()
    elif x.cmd == "returns":
        returns(x.samples)
    elif x.cmd == "returns_report":
        returns_report()
    elif x.cmd == "consent":
        consent(x.samples)
    elif x.cmd == "fatigue":
        fatigue(x.samples)
    elif x.cmd == "consent_report":
        consent_report()
    elif x.cmd == "bgonly":
        bgonly(x.samples)
    elif x.cmd == "fullcost":
        fullcost()
    elif x.cmd == "bgonly_report":
        bgonly_report()
    elif x.cmd == "timing":
        timing(x.samples)
    elif x.cmd == "timing_report":
        timing_report()
    else:
        report()


if __name__ == "__main__":
    main()
