"""C113: a premium-shaped customer base. Villoid is a premium multi-brand e-tailer, so its customers likely buy less
often and in larger baskets than H&M's online customers.

build     a premium replica built like the Villoid replica (H&M online purchases only, 22,252 customers, articles
          and customers copied), but the customers are drawn with weights instead of a hash:
            w = (basket / median basket)^beta x (gap / median gap)^alpha      for repeat customers
            w = c x (basket / median basket)^beta                             for one-purchase-day customers
          basket = online spend per purchase day, gap = median days between purchase days. alpha and beta are set
          so that the drawn base has --basket times the mean basket and --gap times the repeat customers' median gap
          of H&M's online base; c keeps the share of one-purchase-day customers unchanged (frequency is cut by longer
          gaps, not by selecting people who stop). Drawn without replacement (Efraimidis-Spirakis keys, fixed seed).
          The traits use the whole two years: this chooses a population, it is not a model feature.
eval      on a replica, at the six test dates (churn model refitted on that replica): the 5% / 10% value lists'
          reach, BG/NBD x spend lists against the model, per 1,000 contacts of the 5% list the message at 10% and
          the voucher break-even for EUR 5 and for a voucher of 10% of the replica's mean basket, and the segment
          break-evens (C76 rules) for both vouchers.

usage: premium.py build <name> [--basket 1.5] [--gap 1.6] [--seed 0]     -> ~/.cache/hm_villoid_<name>
       premium.py eval <name | base>                                       -> .cache/premium/<name>.json
       premium.py report                                                   -> analysis_premium.md
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

EUR, MARGIN = 409.0, 0.5
N_CUST = 22252
SRC = os.path.expanduser("~/.cache/hm")
DIR = os.path.join(HERE, ".cache", "premium")
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def traits(tx):
    """Per customer, online purchases only: purchase days, mean basket (spend per purchase day), median gap."""
    on = tx.ch == 2
    cid, day, pr = tx.cid[on].astype(np.int64), tx.day[on].astype(np.int64), tx.price[on].astype(np.float64)
    key = cid * 2048 + day
    o = np.argsort(key, kind="stable")
    ks = key[o]
    st = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
    ec, ed = ks[st] // 2048, ks[st] % 2048
    es = np.add.reduceat(pr[o], st)
    D = pd.DataFrame({"cid": ec, "day": ed, "spend": es})
    g = D.groupby("cid")
    C = pd.DataFrame({"days": g.size(), "spend": g.spend.sum()})
    C["basket"] = C.spend / C.days
    D["gap"] = D.groupby("cid").day.diff()
    C["gap"] = D.dropna().groupby("cid").gap.median()
    return C


def calibrate(C, tb, tg):
    lb = np.log(C.basket.values / np.median(C.basket.values))
    rep = C.days.values >= 2
    lg = np.zeros(len(C))
    lg[rep] = np.log(C.gap.values[rep] / np.median(C.gap.values[rep]))
    s0 = 1 - rep.mean()
    b0, g0 = C.basket.mean(), C.gap[rep].mean()
    best = None
    for beta in np.arange(0, 3.01, 0.1):
        wb = np.exp(beta * lb)
        for alpha in np.arange(0, 3.01, 0.1):
            w = wb * np.exp(alpha * lg)
            c = s0 / (1 - s0) * w[rep].sum() / wb[~rep].sum()
            w = np.where(rep, w, c * wb)
            rb = (w * C.basket.values).sum() / w.sum() / b0
            rg = (w[rep] * C.gap.values[rep]).sum() / w[rep].sum() / g0
            err = (np.log(rb / tb)) ** 2 + (np.log(rg / tg)) ** 2
            if best is None or err < best[0]:
                best = (err, alpha, beta, c, rb, rg)
    return best


def build(name, tb, tg, seed):
    t0 = time.time()
    tx = cp._load("full")
    C = traits(tx)
    del tx
    err, alpha, beta, c, rb, rg = calibrate(C, tb, tg)
    rep = C.days.values >= 2
    lb = np.log(C.basket.values / np.median(C.basket.values))
    lg = np.zeros(len(C))
    lg[rep] = np.log(C.gap.values[rep] / np.median(C.gap.values[rep]))
    w = np.where(rep, np.exp(beta * lb + alpha * lg), c * np.exp(beta * lb))
    rng = np.random.default_rng(seed)
    key = np.log(rng.random(len(C))) / w
    pick = C.index.values[np.argsort(-key)[:N_CUST]]
    P = C.loc[pick]
    info = {"name": name, "target_basket": tb, "target_gap": tg, "alpha": float(alpha), "beta": float(beta),
            "c": float(c), "calibrated_basket_ratio": float(rb), "calibrated_gap_ratio": float(rg),
            "online_customers": int(len(C)),
            "base": {"basket_eur": float(C.basket.mean() * EUR), "days": float(C.days.mean()),
                     "gap_median_repeat": float(C.gap[rep].median()), "one_day_share": float(1 - rep.mean())},
            "drawn": {"basket_eur": float(P.basket.mean() * EUR), "days": float(P.days.mean()),
                      "gap_median_repeat": float(P.gap[P.days >= 2].median()),
                      "one_day_share": float((P.days < 2).mean()), "spend_eur": float(P.spend.mean() * EUR)}}
    out = os.path.expanduser(f"~/.cache/hm_villoid_{name}")
    os.makedirs(out, exist_ok=True)
    for f in ("articles.parquet", "customers.parquet"):
        if not os.path.exists(os.path.join(out, f)):
            shutil.copy(os.path.join(SRC, f), os.path.join(out, f))
    keep = np.zeros(int(C.index.max()) + 1, bool)
    keep[pick] = True
    pf = pq.ParquetFile(os.path.join(SRC, "transactions.parquet"))
    wr = pq.ParquetWriter(os.path.join(out, "transactions.parquet"), pf.schema_arrow)
    kept = 0
    for i in range(pf.num_row_groups):
        rg_ = pf.read_row_group(i)
        cid = rg_["cid"].to_numpy().astype(np.int64)
        m = (rg_["sales_channel_id"].to_numpy() == 2) & keep[np.minimum(cid, len(keep) - 1)] & (cid < len(keep))
        wr.write_table(rg_.filter(pa.array(m)))
        kept += int(m.sum())
    wr.close()
    info["transactions"] = kept
    os.makedirs(DIR, exist_ok=True)
    json.dump(info, open(os.path.join(DIR, f"build_{name}.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
    print(f"built {out}: {kept:,} transactions, {len(pick):,} customers, {time.time() - t0:.0f}s")


def econ(y, trail_eur, sel, voucher):
    lost = y[sel] * trail_eur[sel] * cp.HORIZON / cp.LOOKBACK
    risk = lost.sum() / len(sel) * 1000
    nc = y[sel].mean() * 1000
    den = risk * MARGIN - voucher * nc
    return {"risk_per_1000": float(risk), "churners_per_1000": float(nc), "message10": float(0.10 * risk * MARGIN),
            "break_even": float(voucher * (1000 - nc) / den) if den > 0 else float("inf")}


def evaluate(name):
    s = "" if name == "base" else f"_{name}"
    cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
    cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")
    import churn_train as ct
    import promo
    from retention_pipeline import segments, SEGS
    ct.DUMP_TAG = ""
    t0 = time.time()
    tx = cp._load("full")
    cu, ar = cp._customers("full"), cp._articles()
    aid = ar.sort_values("article_id").article_id.values.astype(np.int64)
    flag = promo.discount_flags(tx, aid)
    first = np.full(int(tx.cid.max()) + 1, 1 << 20, np.int64)
    np.minimum.at(first, tx.cid, tx.day.astype(np.int64))
    st = np.nonzero(np.r_[True, (np.diff(tx.day) != 0) | (np.diff(tx.cid) != 0)])[0]
    # mean basket = spend per customer-day (rows are sorted by day; customer-days need the (cid, day) key)
    key = tx.cid.astype(np.int64) * 2048 + tx.day
    ub = np.unique(key)
    basket = float(tx.price.astype(np.float64).sum() / len(ub) * EUR)
    v10 = 0.10 * basket
    res = {"name": name, "transactions": int(len(tx)), "customers": int(len(np.unique(tx.cid))),
           "purchase_days": int(len(ub)), "basket_eur": basket, "voucher10_eur": v10,
           "days_per_customer": float(len(ub) / len(np.unique(tx.cid))), "dates": {}}
    seg_acc = {g: {"n": 0, "churners": 0.0, "lost": 0.0} for g in SEGS}
    for d in cp.TEST_DATES:
        T = cp.day(d)
        ctx = cp.Ctx(tx, T, "full", cu, ar)
        out = ct.fit_predict(ctx)
        ids = ctx.test_ids
        p = np.asarray(out["p_churn"], np.float64)
        y = cp._outcome(tx, T, ids)[0].astype(np.float64)
        trail = cp.trailing_spend(ctx.tx, T, ids).astype(np.float64) * EUR
        bg = ct.LAST["Xt"][:, ct.LAST["names"].index("bg_p_churn")].astype(np.float64)
        lost = y * trail
        r = {"n": int(len(ids)), "churn": float(y.mean()), "ap": cp.average_precision(y, p),
             "ap_bg": cp.average_precision(y, bg)}
        for nm, s_ in (("model", p * trail), ("bg", bg * trail)):
            order = np.argsort(-s_, kind="mergesort")
            for share in (0.05, 0.10):
                sel = order[:int(np.ceil(share * len(ids)))]
                r[f"reach{int(share * 100)}_{nm}"] = float(lost[sel].sum() / lost.sum())
            if nm == "model":
                sel = order[:int(np.ceil(0.05 * len(ids)))]
                r["eur5"] = econ(y, trail, sel, 5.0)
                r["v10"] = econ(y, trail, sel, v10)
        seg, _ = segments(ctx.tx, T, ids, first, flag)
        for g in SEGS:
            m = seg == g
            seg_acc[g]["n"] += int(m.sum())
            seg_acc[g]["churners"] += float(y[m].sum())
            seg_acc[g]["lost"] += float((y[m] * trail[m]).sum() * cp.HORIZON / cp.LOOKBACK)
        res["dates"][d] = r
        print(f"  {name} {d}: n {r['n']:,} churn {r['churn']:.3f} ap {r['ap']:.4f} bg {r['ap_bg']:.4f} reach5 "
              f"{r['reach5_model']:.3f} / bg {r['reach5_bg']:.3f} | {time.time() - t0:.0f}s", flush=True)
    res["segments"] = {}
    tot = sum(v["n"] for v in seg_acc.values())
    for g, a in seg_acc.items():
        if a["n"] == 0:
            continue
        risk = a["lost"] / a["n"] * 1000
        ncp = a["churners"] / a["n"] * 1000
        res["segments"][g] = {"share": a["n"] / tot, "churn": ncp / 1000, "message10_per_1000": 0.10 * risk * MARGIN}
        for vn, v in (("eur5", 5.0), ("v10", v10)):
            den = risk * MARGIN - v * ncp
            res["segments"][g][f"break_even_{vn}"] = v * (1000 - ncp) / den if den > 0 else float("inf")
    os.makedirs(DIR, exist_ok=True)
    json.dump(res, open(os.path.join(DIR, f"{name}.json"), "w"), indent=1)
    print(f"done {name} in {time.time() - t0:.0f}s")


def evaluate6(name):
    """The same checks on a 6-month horizon (horizon6m.py's task: churn = no purchase in 182 days, value at risk =
    trailing-180-day spend x 182/180, training cutoffs every 28 days from 2019-03-26, BG/NBD over 26 weeks)."""
    s = "" if name == "base" else f"_{name}"
    cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{s}")
    cp.CACHE = os.path.join(HERE, ".cache", f"villoid{s}")
    import churn_train as ct
    import horizon6m as h6
    ct.TAU_W, ct.PROD_H, ct.DUMP_TAG = h6.H6 / 7.0, h6.H6, ""
    t0 = time.time()
    tx = cp._load("full")
    cu, ar = cp._customers("full"), cp._articles()
    key = tx.cid.astype(np.int64) * 2048 + tx.day
    basket = float(tx.price.astype(np.float64).sum() / len(np.unique(key)) * EUR)
    v10 = 0.10 * basket
    res = {"name": name, "horizon": h6.H6, "basket_eur": basket, "voucher10_eur": v10, "dates": {}}
    for d in h6.TEST6:
        T = cp.day(d)
        ctx = h6.Ctx6(tx, T, "full", cu, ar)
        out = ct.fit_predict(ctx)
        ids = ctx.test_ids
        p = np.asarray(out["p_churn"], np.float64)
        y = h6.outcome(tx, T, ids)[0].astype(np.float64)
        trail = cp.trailing_spend(ctx.tx, T, ids).astype(np.float64) * EUR
        bg = ct.LAST["Xt"][:, ct.LAST["names"].index("bg_p_churn")].astype(np.float64)
        lost = y * trail * h6.H6 / cp.LOOKBACK
        r = {"n": int(len(ids)), "churn": float(y.mean()), "ap": cp.average_precision(y, p),
             "ap_bg": cp.average_precision(y, bg)}
        for nm, s_ in (("model", p * trail), ("bg", bg * trail)):
            order = np.argsort(-s_, kind="mergesort")
            for share in (0.05, 0.10):
                sel = order[:int(np.ceil(share * len(ids)))]
                r[f"reach{int(share * 100)}_{nm}"] = float(lost[sel].sum() / lost.sum())
            if nm == "model":
                sel = order[:int(np.ceil(0.05 * len(ids)))]
                r["risk_per_1000"] = float(lost[sel].sum() / len(sel) * 1000)
                r["churners_per_1000"] = float(y[sel].mean() * 1000)
        res["dates"][d] = r
        print(f"  {name} 6m {d}: n {r['n']:,} churn {r['churn']:.3f} ap {r['ap']:.4f} bg {r['ap_bg']:.4f} reach5 "
              f"{r['reach5_model']:.3f} / bg {r['reach5_bg']:.3f} | {time.time() - t0:.0f}s", flush=True)
    m = lambda k: float(np.mean([x[k] for x in res["dates"].values()]))   # noqa: E731
    res["mean"] = {k: m(k) for k in ("n", "churn", "ap", "ap_bg", "reach5_model", "reach5_bg", "reach10_model",
                                     "reach10_bg", "risk_per_1000", "churners_per_1000")}
    res["mean"]["message10"] = 0.10 * res["mean"]["risk_per_1000"] * MARGIN
    res["mean"]["break_even_eur5"] = _be(res["mean"]["risk_per_1000"], res["mean"]["churners_per_1000"], 5.0)
    res["mean"]["break_even_v10"] = _be(res["mean"]["risk_per_1000"], res["mean"]["churners_per_1000"], v10)
    os.makedirs(DIR, exist_ok=True)
    json.dump(res, open(os.path.join(DIR, f"{name}_6m.json"), "w"), indent=1)
    print(json.dumps(res["mean"], indent=1))
    print(f"done {name} 6m in {time.time() - t0:.0f}s")


def _be(risk, nc, v):
    den = risk * MARGIN - v * nc
    return v * (1000 - nc) / den if den > 0 else float("inf")


def report(out_md=os.path.join(HERE, "analysis_premium.md")):
    names = [n for n in ("base", "premium", "premium2") if os.path.exists(os.path.join(DIR, f"{n}.json"))]
    R = {n: json.load(open(os.path.join(DIR, f"{n}.json"))) for n in names}
    B = {n: json.load(open(os.path.join(DIR, f"build_{n}.json"))) for n in names if n != "base"}
    lab = {"base": "Villoid replica", "premium": "premium (basket x1.5, gap x1.6)",
           "premium2": "strong premium (basket x2, gap x2.5)"}

    def m(n, k, sub=None):
        v = [d[k] if sub is None else d[sub][k] for d in R[n]["dates"].values()]
        return float(np.mean(v))

    say("# C113: a premium-shaped customer base")
    say()
    say("Villoid is a premium multi-brand e-tailer: its customers likely buy less often and in larger baskets than "
        "H&M's online customers. Two premium replicas are drawn from H&M's 1.1M online customers like the replica "
        "(online purchases only, 22,252 customers), but with weights on the customer's basket (online spend per "
        "purchase day) and on the median gap between purchase days. The share of one-purchase-day customers is held "
        "at the base's 37.6%, so frequency falls through longer gaps, not through picking people who stop. Six test "
        "dates, the churn model refitted on each replica; means over the dates.")
    say()
    say("| | " + " | ".join(lab[n] for n in names) + " |")
    say("|" + "---|" * (len(names) + 1))
    rows = [("mean basket (spend per purchase day)", lambda n: f"EUR {R[n]['basket_eur']:.0f}"),
            ("purchase days per customer, 2 years", lambda n: f"{R[n]['days_per_customer']:.2f}"),
            ("median gap between purchase days (repeat customers)",
             lambda n: f"{B[n]['drawn']['gap_median_repeat']:.0f} days" if n in B else "56 days"),
            ("transactions", lambda n: f"{R[n]['transactions']:,}"),
            ("active customers at a date", lambda n: f"{m(n, 'n'):,.0f}"),
            ("56-day churn rate of the active", lambda n: f"{m(n, 'churn'):.1%}"),
            ("PR-AUC: model / BG/NBD", lambda n: f"{m(n, 'ap'):.3f} / {m(n, 'ap_bg'):.3f}"),
            ("5% list reach: model / BG/NBD x spend",
             lambda n: f"{m(n, 'reach5_model'):.1%} / {m(n, 'reach5_bg'):.1%}"),
            ("10% list reach: model / BG/NBD x spend",
             lambda n: f"{m(n, 'reach10_model'):.1%} / {m(n, 'reach10_bg'):.1%}"),
            ("5% list per 1,000 contacts: value at risk", lambda n: f"EUR {m(n, 'risk_per_1000', 'eur5'):,.0f}"),
            ("... churners", lambda n: f"{m(n, 'churners_per_1000', 'eur5'):.0f}"),
            ("... message at 10% win-back", lambda n: f"EUR {m(n, 'message10', 'eur5'):,.0f}"),
            ("... EUR 5 voucher break-even", lambda n: f"{_be(m(n, 'risk_per_1000', 'eur5'), m(n, 'churners_per_1000', 'eur5'), 5.0):.1%}"),
            ("... voucher of 10% of the mean basket: value / break-even",
             lambda n: f"EUR {R[n]['voucher10_eur']:.2f} / "
                       f"{_be(m(n, 'risk_per_1000', 'v10'), m(n, 'churners_per_1000', 'v10'), R[n]['voucher10_eur']):.1%}")]
    summ = {}
    for nm, f in rows:
        say(f"| {nm} | " + " | ".join(f(n) for n in names) + " |")
    say()
    for n in names:
        summ[n] = {"basket_eur": R[n]["basket_eur"], "days_per_customer": R[n]["days_per_customer"],
                   "active": m(n, "n"), "churn": m(n, "churn"), "ap": m(n, "ap"), "ap_bg": m(n, "ap_bg"),
                   "reach5_model": m(n, "reach5_model"), "reach5_bg": m(n, "reach5_bg"),
                   "reach10_model": m(n, "reach10_model"), "reach10_bg": m(n, "reach10_bg"),
                   "risk_per_1000": m(n, "risk_per_1000", "eur5"), "churners_per_1000": m(n, "churners_per_1000", "eur5"),
                   "message10": m(n, "message10", "eur5"),
                   "break_even_eur5": _be(m(n, "risk_per_1000", "eur5"), m(n, "churners_per_1000", "eur5"), 5.0),
                   "voucher10_eur": R[n]["voucher10_eur"],
                   "break_even_v10": _be(m(n, "risk_per_1000", "v10"), m(n, "churners_per_1000", "v10"),
                                         R[n]["voucher10_eur"]),
                   "segments": R[n]["segments"]}
    segs = list(R["base"]["segments"])
    say("Segments (C76 rules): share of the active base, 56-day churn, voucher break-even for EUR 5 / 10% of the "
        "mean basket:")
    say()
    say("| segment | " + " | ".join(lab[n] for n in names) + " |")
    say("|" + "---|" * (len(names) + 1))
    for g in segs:
        cells = []
        for n in names:
            s = R[n]["segments"].get(g)
            cells.append("-" if s is None else f"{s['share']:.0%}, churn {s['churn']:.0%}, "
                                               f"{s['break_even_eur5']:.0%} / {s['break_even_v10']:.0%}")
        say(f"| {g} | " + " | ".join(cells) + " |")
    say()
    six = {n: json.load(open(os.path.join(DIR, f"{n}_6m.json")))["mean"] for n in names
           if os.path.exists(os.path.join(DIR, f"{n}_6m.json"))}
    if len(six) == len(names):
        say("**On a 6-month horizon** (horizon6m.py's task: no purchase in 182 days; value at risk = trailing spend x "
            "182/180; four test dates 2019-10-22 .. 2020-03-24):")
        say()
        say("| | " + " | ".join(lab[n] for n in names) + " |")
        say("|" + "---|" * (len(names) + 1))
        rows6 = [("6-month churn rate of the active", lambda q: f"{q['churn']:.1%}"),
                 ("PR-AUC: model / BG/NBD", lambda q: f"{q['ap']:.3f} / {q['ap_bg']:.3f}"),
                 ("5% list reach: model / BG/NBD x spend", lambda q: f"{q['reach5_model']:.1%} / {q['reach5_bg']:.1%}"),
                 ("10% list reach: model / BG/NBD x spend",
                  lambda q: f"{q['reach10_model']:.1%} / {q['reach10_bg']:.1%}"),
                 ("5% list per 1,000: 6-month value at risk / message at 10%",
                  lambda q: f"EUR {q['risk_per_1000']:,.0f} / EUR {q['message10']:,.0f}"),
                 ("voucher break-even: EUR 5 / 10% of basket",
                  lambda q: f"{q['break_even_eur5']:.1%} / {q['break_even_v10']:.1%}")]
        for nm, f in rows6:
            say(f"| {nm} | " + " | ".join(f(six[n]) for n in names) + " |")
        say()
        for n in names:
            summ[n]["six_month"] = six[n]
        say("- With 104-194-day gaps, 56 days mostly measures the normal gap (74-82% \"churn\"). Over 6 months the "
            "churn rate is 45-53%, the lists reach slightly more of the value at risk, and BG/NBD x spend matches or "
            "beats the model: for a premium base, score on 6 months, and the simple model is enough.")
        say()
    open(out_md, "w").write("\n".join(OUT) + "\n")
    json.dump(summ, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["build", "eval", "eval6", "report"])
    a.add_argument("name", nargs="?", default="premium")
    a.add_argument("--basket", type=float, default=1.5)
    a.add_argument("--gap", type=float, default=1.6)
    a.add_argument("--seed", type=int, default=0)
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "build":
        build(x.name, x.basket, x.gap, x.seed)
    elif x.cmd == "eval":
        evaluate(x.name)
    elif x.cmd == "eval6":
        evaluate6(x.name)
    else:
        report()


if __name__ == "__main__":
    main()
