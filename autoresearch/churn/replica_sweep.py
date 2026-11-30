"""C105: how much the Villoid money figures depend on which 2% of customers the replica holds.

Five disjoint 2% online samples (make_replicas.py): salt 0 = ~/.cache/hm_villoid (the replica used so far), salts
1-4 = ~/.cache/hm_villoid_s1 .. _s4. For each sample, the headline retention numbers on the six test dates, with
the churn model refitted on that sample (churn_train.py, C35):
  model and RFM PR-AUC; the share of the value at risk reached by 5% and 10% lists ranked by expected lost value;
  per 1,000 contacts of the 5% list, a message's contribution at a 10% win-back and the EUR 5 voucher break-even
  win-back (C72); per segment (C76 / C78), a message's contribution at 10% per 1,000 customers and the voucher
  break-even
and the other replica money figures: 12-month spend per online customer (C92), the 2019 Q1 / Q3 cohorts' 12-month
margin and payback month at a 400 NOK CAC (C70), the calibrated day-0 / day-7 bidding lift (C98). The cross-sell
slot (C85) runs separately: crosssell.py --data villoid --sample <n>. Money at EUR 409 / NOK 4,700 per data unit,
50% margin.

usage: replica_sweep.py run <salt>      (results in .cache/replica_sweep/s<salt>.json)
       replica_sweep.py report [--out analysis_replica_sweep.md]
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

DIR = os.path.join(HERE, ".cache", "replica_sweep")
EUR, NOK, MARGIN, VOUCHER, CAC = 409.0, 4700.0, 0.5, 5.0, 400.0
MONTH = 365.25 / 12
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def econ(y, trail_eur, sel):
    lost = y[sel] * trail_eur[sel] * cp.HORIZON / cp.LOOKBACK
    risk = lost.sum() / len(sel) * 1000
    nc = y[sel].mean() * 1000
    return 0.10 * risk * MARGIN, VOUCHER * (1000 - nc) / (risk * MARGIN - VOUCHER * nc), risk, nc


def run(salt):
    s = "" if salt == 0 else f"_s{salt}"
    cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
    cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")
    os.makedirs(DIR, exist_ok=True)
    import churn_train as ct
    import promo
    from retention_pipeline import segments, SEGS
    from bidding import run as bidrun
    ct.DUMP_TAG = "" if salt == 0 else f"villoid_s{salt}"      # sample 0's dumps exist (replica.py run best)
    t0 = time.time()
    tx = cp._load("full")
    cu, ar = cp._customers("full"), cp._articles()
    aid = ar.sort_values("article_id").article_id.values.astype(np.int64)
    flag = promo.discount_flags(tx, aid)
    nc_all = int(tx.cid.max()) + 1
    first = np.full(nc_all, 1 << 20, np.int64)
    np.minimum.at(first, tx.cid, tx.day.astype(np.int64))
    res = {"salt": salt, "transactions": int(len(tx)), "customers": int(len(np.unique(tx.cid))), "dates": {}}
    seg_acc = {g: {"n": 0, "churners": 0, "lost": 0.0} for g in SEGS}
    for d in cp.TEST_DATES:
        T = cp.day(d)
        ctx = cp.Ctx(tx, T, "full", cu, ar)
        out = ct.fit_predict(ctx)
        ids = ctx.test_ids
        p = np.asarray(out["p_churn"], np.float64)
        y, _ = cp._outcome(tx, T, ids)
        y = y.astype(np.float64)
        trail = cp.trailing_spend(ctx.tx, T, ids).astype(np.float64) * EUR
        rfm = cp.rfm_baseline(ctx)["p_churn"]
        lost = y * trail
        order = np.argsort(-(p * trail), kind="mergesort")
        r = {"n": int(len(ids)), "churn": float(y.mean()), "ap": cp.average_precision(y, p),
             "ap_rfm": cp.average_precision(y, rfm)}
        for share in (0.05, 0.10):
            sel = order[:int(np.ceil(share * len(ids)))]
            r[f"reach{int(share * 100)}"] = float(lost[sel].sum() / lost.sum())
        r["message10_per_1000"], r["voucher_break_even"], r["risk_per_1000"], r["churners_per_1000"] = econ(
            y, trail, order[:int(np.ceil(0.05 * len(ids)))])
        seg, _ = segments(ctx.tx, T, ids, first, flag)
        for g in SEGS:
            m = seg == g
            seg_acc[g]["n"] += int(m.sum())
            seg_acc[g]["churners"] += float(y[m].sum())
            seg_acc[g]["lost"] += float((y[m] * trail[m]).sum() * cp.HORIZON / cp.LOOKBACK)
        res["dates"][d] = r
        print(f"  salt {salt} {d}: ap {r['ap']:.4f} rfm {r['ap_rfm']:.4f} reach5 {r['reach5']:.3f} "
              f"{time.time() - t0:.0f}s", flush=True)
    res["segments"] = {}
    for g, a in seg_acc.items():
        risk = a["lost"] / a["n"] * 1000
        ncp = a["churners"] / a["n"] * 1000
        res["segments"][g] = {"share": a["n"] / sum(v["n"] for v in seg_acc.values()), "churn": ncp / 1000,
                              "message10_per_1000": 0.10 * risk * MARGIN,
                              "voucher_break_even": VOUCHER * (1000 - ncp) / (risk * MARGIN - VOUCHER * ncp)}
    # 12-month spend per online customer (C92)
    st = np.nonzero(np.r_[True, (np.diff(tx.day) != 0) | (np.diff(tx.cid) != 0)])[0]
    bday, bcid = tx.day[st].astype(np.int64), tx.cid[st].astype(np.int64)
    bsp = np.add.reduceat(tx.price.astype(np.float64), st)
    END = int(tx.day.max()) + 1
    m = bday >= END - 365
    sp = np.bincount(bcid[m], weights=bsp[m])
    sp = np.sort(sp[sp > 0] * EUR)[::-1]
    res["spend12"] = {"mean": float(sp.mean()), "median": float(np.median(sp)),
                      "top10_mean": float(sp[:int(np.ceil(0.1 * len(sp)))].mean()),
                      "top10_share": float(sp[:int(np.ceil(0.1 * len(sp)))].sum() / sp.sum())}
    # payback (C70): new customers (first purchase after the 2018-12-20 burn-in) acquired in 2019 Q1 / Q3
    res["payback"] = {}
    for q, lo, hi in (("2019 Q1", "2019-01-01", "2019-04-01"), ("2019 Q3", "2019-07-01", "2019-09-22")):
        ids = np.nonzero((first >= cp.day(lo)) & (first < cp.day(hi)))[0]
        pos = np.full(nc_all, -1, np.int64)
        pos[ids] = np.arange(len(ids))
        k = pos[tx.cid] >= 0
        mo = ((tx.day[k].astype(np.int64) - first[tx.cid[k]]) // MONTH).astype(np.int64)
        ok = mo < 12
        C = np.bincount(pos[tx.cid[k]][ok] * 12 + mo[ok], weights=tx.price[k][ok].astype(np.float64),
                        minlength=len(ids) * 12).reshape(len(ids), 12)
        cur = np.cumsum(C, axis=1).mean(0) * NOK * MARGIN
        hit = np.nonzero(cur >= CAC)[0]
        res["payback"][q] = {"customers": int(len(ids)), "month1": float(cur[0]), "month12": float(cur[11]),
                             "payback_400": int(hit[0] + 1) if len(hit) else None}
    b = bidrun(f"sample {salt}", tx, True)
    res["bidding"] = {"day0": b["bids"]["day 0 (first order), no cap"]["lift_constant_cpa"],
                      "day7": b["bids"]["day 7 (first week), no cap"]["lift_constant_cpa"],
                      "day0_dim": b["bids"]["day 0 (first order), no cap"]["lift_diminishing"],
                      "day7_dim": b["bids"]["day 7 (first week), no cap"]["lift_diminishing"]}
    json.dump(res, open(os.path.join(DIR, f"s{salt}.json"), "w"), indent=1)
    print(f"done salt {salt} in {time.time() - t0:.0f}s", flush=True)


JSON_CASE = os.path.join(HERE, "case_data.json")


def c93_money(salt):
    """The C93 groups' mean 12-month spend (EUR) at T = 2019-09-24 on one sample (as case_data.py c93)."""
    s = "" if salt == 0 else f"_s{salt}"
    cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
    cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")
    vt = cp._load("full")
    T = cp.day("2019-09-24")
    st = np.nonzero(np.r_[True, (np.diff(vt.day) != 0) | (np.diff(vt.cid) != 0)])[0]
    vd, vc = vt.day[st].astype(np.int64), vt.cid[st].astype(np.int64)
    vs = np.add.reduceat(vt.price.astype(np.float64), st)
    vn = int(vt.cid.max()) + 1
    va = np.bincount(vc[(vd >= T - 180) & (vd < T)], minlength=vn) > 0
    m = (vd >= T - 365) & (vd < T)
    vsp = np.bincount(vc[m], weights=vs[m], minlength=vn) * EUR
    vf = np.bincount(vc[(vd >= T) & (vd < T + 182)], minlength=vn) > 0
    vi = np.nonzero(va)[0]
    q40, q60, q90 = np.quantile(vsp[vi], [0.4, 0.6, 0.9])
    return {"top 10%": float(vsp[vi][vsp[vi] >= q90].mean()),
            "middle": float(vsp[vi][(vsp[vi] >= q40) & (vsp[vi] < q60)].mean()),
            "lapsed": float(vsp[vi][~vf[vi]].mean())}


def report(out):
    from case_data import save
    R = [json.load(open(os.path.join(DIR, f"s{s}.json"))) for s in range(5) if os.path.exists(os.path.join(DIR, f"s{s}.json"))]
    cs = {}
    for s in range(5):
        f = os.path.join(HERE, ".cache", f"cs_villoid{'' if s == 0 else f'_s{s}'}_summary.json")
        if os.path.exists(f):
            cs[s] = json.load(open(f))
    rows = []

    def mean_dates(r, k):
        return float(np.mean([v[k] for v in r["dates"].values()]))
    rows.append(("transactions", [r["transactions"] for r in R], "{:,.0f}"))
    rows.append(("customers", [r["customers"] for r in R], "{:,.0f}"))
    rows.append(("churn PR-AUC, model", [mean_dates(r, "ap") for r in R], "{:.3f}"))
    rows.append(("churn PR-AUC, RFM", [mean_dates(r, "ap_rfm") for r in R], "{:.3f}"))
    rows.append(("model minus RFM", [mean_dates(r, "ap") - mean_dates(r, "ap_rfm") for r in R], "{:+.3f}"))
    rows.append(("5% list reaches (value at risk)", [mean_dates(r, "reach5") for r in R], "{:.1%}"))
    rows.append(("10% list reaches", [mean_dates(r, "reach10") for r in R], "{:.1%}"))
    rows.append(("message at 10% win-back, per 1,000 contacts (EUR)", [mean_dates(r, "message10_per_1000") for r in R], "€{:,.0f}"))
    # break-even from the dates' mean value at risk and churners, as economics.py
    be = lambda r: VOUCHER * (1000 - mean_dates(r, "churners_per_1000")) / (                      # noqa: E731
        mean_dates(r, "risk_per_1000") * MARGIN - VOUCHER * mean_dates(r, "churners_per_1000"))
    rows.append(("EUR 5 voucher break-even win-back", [be(r) for r in R], "{:.1%}"))
    for g in R[0]["segments"]:
        rows.append((f"segment {g}: message at 10%, per 1,000 (EUR)", [r["segments"][g]["message10_per_1000"] for r in R], "€{:,.0f}"))
        rows.append((f"segment {g}: voucher break-even", [r["segments"][g]["voucher_break_even"] for r in R], "{:.0%}"))
    rows.append(("12-month spend per online customer, mean (EUR)", [r["spend12"]["mean"] for r in R], "€{:,.0f}"))
    rows.append(("12-month spend, median (EUR)", [r["spend12"]["median"] for r in R], "€{:,.0f}"))
    rows.append(("12-month spend, top 10% mean (EUR)", [r["spend12"]["top10_mean"] for r in R], "€{:,.0f}"))
    rows.append(("top 10% share of revenue", [r["spend12"]["top10_share"] for r in R], "{:.1%}"))
    for q in ("2019 Q1", "2019 Q3"):
        rows.append((f"{q} cohort: 12-month margin per new customer (NOK)", [r["payback"][q]["month12"] for r in R], "{:,.0f}"))
        rows.append((f"{q} cohort: payback month at 400 NOK", [r["payback"][q]["payback_400"] for r in R], "{:.0f}"))
    rows.append(("bidding lift, day 0 (constant CPA)", [r["bidding"]["day0"] for r in R], "{:.2f}×"))
    rows.append(("bidding lift, day 7 (constant CPA)", [r["bidding"]["day7"] for r in R], "{:.2f}×"))
    rows.append(("bidding lift, day 7 (diminishing returns)", [r["bidding"]["day7_dim"] for r in R], "{:.2f}×"))
    # C93 money: 12-month spend of the top 10% / middle / lapsed at T = 2019-09-24
    g93 = [c93_money(r["salt"]) for r in R]
    for k in ("top 10%", "middle", "lapsed"):
        rows.append((f"C93 12-month spend at 2019-09-24, {k} (EUR)", [g[k] for g in g93], "€{:,.0f}"))
    # C101 engagement (simulation), r = 0.4 against the same sample without it
    eng = []
    for r in R:
        d = os.path.join(HERE, ".cache", "engage" if r["salt"] == 0 else f"engage_s{r['salt']}")
        L = [json.load(open(os.path.join(d, f"r40_{dt}.json"))) for dt in cp.TEST_DATES
             if os.path.exists(os.path.join(d, f"r40_{dt}.json"))]
        eng.append(L if len(L) == len(cp.TEST_DATES) else None)
    if all(e is not None for e in eng):
        rows.append(("simulated engagement r = 0.4: PR-AUC gain", [float(np.mean([x["ap"] for x in e])) - mean_dates(r, "ap")
                                                                 for e, r in zip(eng, R)], "{:+.3f}"))
        rows.append(("simulated engagement r = 0.4: message at 10%, gain per 1,000 (EUR)",
                     [0.1 * MARGIN * float(np.mean([x["risk_per_1000"] for x in e])) - mean_dates(r, "message10_per_1000")
                      for e, r in zip(eng, R)], "€{:+,.0f}"))
        rows.append(("simulated engagement r = 0.4: voucher break-even",
                     [VOUCHER * (1000 - np.mean([x["churners_per_1000"] for x in e])) /
                      (np.mean([x["risk_per_1000"] for x in e]) * MARGIN - VOUCHER * np.mean([x["churners_per_1000"] for x in e]))
                      for e in eng], "{:.1%}"))
    # C102 uplift (simulation): per shape, today's list and the gap to the best model on risk and value
    ups = []
    for r in R:
        f = os.path.join(HERE, ".cache", f"uplift_s{r['salt']}.json")
        if r["salt"] == 0 and os.path.exists(JSON_CASE):
            ups.append(json.load(open(JSON_CASE)).get("c102"))
        else:
            ups.append(json.load(open(f)) if os.path.exists(f) else None)
    if all(u is not None for u in ups):
        for shape in ("mid-risk", "sleeping dogs"):
            rows.append((f"simulated uplift ({shape}): today's list per 1,000 (EUR)",
                         [u[shape]["expected lost value"] for u in ups], "€{:,.0f}"))
            rows.append((f"simulated uplift ({shape}): best model on risk and value minus today's list (EUR)",
                         [u[shape]["best model on risk and value"] - u[shape]["expected lost value"] for u in ups], "€{:,.0f}"))
    if len(cs) == len(R):
        rows.append(("cross-sell: second item in top 5, blend", [cs[s]["hit5_second_blend"] for s in range(len(R))], "{:.1%}"))
        rows.append(("cross-sell: second item in top 5, department best sellers", [cs[s]["hit5_second_dept"] for s in range(len(R))], "{:.1%}"))
        rows.append(("cross-sell slot, margin a year at 2% / EUR", [cs[s]["margin_per_year_2pct"] for s in range(len(R))], "€{:,.0f}"))
        rows.append(("cross-sell slot, margin a year at 5% / EUR", [cs[s]["margin_per_year_5pct"] for s in range(len(R))], "€{:,.0f}"))
    say("# C105: how much the Villoid figures depend on the 2% sample\n")
    say(f"{len(R)} disjoint 2% online samples of H&M's customers (salt 0 = the replica used so far). Each figure "
        "recomputed on each sample, the churn model refitted per sample; means over the six test dates.\n")
    say("| figure | " + " | ".join(f"sample {r['salt']}" for r in R) + " | mean | min – max | range / mean |")
    say("|---|" + "---|" * (len(R) + 3))
    out_rows = {}
    for nm, v, f in rows:
        vals = [x for x in v if x is not None]
        mu, lo, hi = float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))
        rel = (hi - lo) / abs(mu) if mu else float("nan")
        out_rows[nm] = {"values": v, "mean": mu, "min": lo, "max": hi}
        say(f"| {nm} | " + " | ".join("–" if x is None else f.format(x) for x in v) + f" | {f.format(mu)} | "
            f"{f.format(lo)} – {f.format(hi)} | {rel:.0%} |")
    save("c105", out_rows)
    if out:
        open(out, "w").write("\n".join(OUT) + "\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "report"])
    a.add_argument("salt", nargs="?", type=int, default=0)
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "run":
        run(x.salt)
    else:
        report(x.out)


if __name__ == "__main__":
    main()
