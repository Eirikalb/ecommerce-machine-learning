"""C92-C94: evidence for the retention case page. Aggregates only (no customer ids) into case_data.json.

Full H&M for everything descriptive; the Villoid replica only for money (EUR 409 per data price unit, the payback
scale). A purchase day = one customer's basket on one day.

  c92  value concentration (Lorenz of 12-month spend), purchase days per customer, gaps between purchase days,
       56-day churn by tenure and by frequency (six test dates), the return curve P(next purchase by day X) after a
       purchase for one-time / occasional / loyal customers
  c93  profiles at T = 2019-09-24 (pre-COVID; 182 days of follow-up): the top 10% by 12-month spend, the middle
       (40th-60th percentile), customers who lapsed (no purchase in the 182 days after T) and all active customers;
       the weekly spend curve over the 52 weeks before T for lapsers against retained customers (bought within 56
       days) matched on 12-month spend decile x purchase-day band
  c94  56-day return rates by club / newsletter status (raw and within frequency bands), whether the gap grows
       toward the Sep-2020 snapshot of those flags, weekly return rate against the week's discount share, and the
       churn model's gain by feature group (the drift study's saved models)

usage: case_data.py c92|c93|c94 [--out analysis_case_c9x.md]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

JSON = os.path.join(HERE, "case_data.json")
EUR = 409.0
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def save(key, obj):
    d = json.load(open(JSON)) if os.path.exists(JSON) else {}
    d[key] = obj
    json.dump(d, open(JSON, "w"), indent=1)


def baskets(tx):
    new = np.r_[True, (np.diff(tx.day) != 0) | (np.diff(tx.cid) != 0)]
    st = np.nonzero(new)[0]
    return (st, tx.day[st].astype(np.int64), tx.cid[st].astype(np.int64),
            np.add.reduceat(tx.price.astype(np.float64), st), np.diff(np.r_[st, len(tx)]))


def band(x, edges, labels):
    return np.array(labels, dtype=object)[np.digitize(x, edges)]


def lorenz(spend):
    s = np.sort(spend)
    asc = np.cumsum(s) / s.sum()
    n = len(s)
    desc = np.cumsum(s[::-1]) / s.sum()
    top = {f"{p}%": float(desc[int(np.ceil(p / 100 * n)) - 1]) for p in (1, 5, 10, 20, 50)}
    pts = [[q / 100, 0.0 if q == 0 else float(asc[int(q / 100 * n) - 1])] for q in range(0, 101)]
    gini = float(1 - 2 * (asc.sum() - asc[-1] / 2) / n)
    return top, pts, gini


def c92():
    tx = cp._load("full")
    st, bday, bcid, bspend, bitems = baskets(tx)
    END = int(tx.day.max()) + 1
    nc = int(tx.cid.max()) + 1
    res = {}
    m = bday >= END - 365
    spend = np.bincount(bcid[m], weights=bspend[m], minlength=nc)
    days = np.bincount(bcid[m], minlength=nc)
    act = days > 0
    top, pts, gini = lorenz(spend[act])
    res["concentration"] = {"window": f"{cp.date(END - 365)} .. {cp.date(END - 1)}", "customers": int(act.sum()),
                            "top_share": top, "gini": gini, "lorenz": pts}
    say("# C92: what the data says about customers (H&M, all channels)\n")
    say(f"## Value concentration, 12-month spend ({res['concentration']['window']}, {act.sum():,} customers)\n")
    say("| top customers | share of revenue |\n|---|---|")
    for k, v in top.items():
        say(f"| {k} | {v:.1%} |")
    say(f"\nGini {gini:.2f}.\n")
    # purchase days per customer and year
    d = days[act]
    labels = ["1", "2", "3", "4–5", "6–11", "12–23", "24+"]
    b = band(d, [2, 3, 4, 6, 12, 24], labels)
    rows = []
    say("## Purchase days per customer in the year\n")
    say("| purchase days | share of customers | share of revenue |\n|---|---|---|")
    for lab in labels:
        k = b == lab
        rows.append({"days": lab, "customers": float(k.mean()), "revenue": float(spend[act][k].sum() / spend[act].sum())})
        say(f"| {lab} | {k.mean():.1%} | {rows[-1]['revenue']:.1%} |")
    q = np.quantile(d, [0.1, 0.25, 0.5, 0.75, 0.9])
    res["purchase_days"] = {"bands": rows, "mean": float(d.mean()), "quantiles": dict(zip(["p10", "p25", "p50", "p75", "p90"],
                                                                                          map(float, q)))}
    say(f"\nMean {d.mean():.1f}, median {q[2]:.0f}, 90th percentile {q[4]:.0f}.\n")
    # gaps between purchase days
    o = np.lexsort((bday, bcid))
    c, dd = bcid[o], bday[o]
    same = c[1:] == c[:-1]
    g = (dd[1:] - dd[:-1])[same]
    gend = dd[1:][same]
    gcust = c[1:][same]
    w = gend >= END - 365
    g, gc = g[w], days[gcust[w]]
    gq = np.quantile(g, [0.1, 0.25, 0.5, 0.75, 0.9])
    shares = {f"<= {x} days": float((g <= x).mean()) for x in (7, 14, 30, 60, 90, 180)}
    byband = {}
    for lab, lo, hi in (("2–3", 2, 3), ("4–5", 4, 5), ("6–11", 6, 11), ("12+", 12, 10 ** 6)):
        k = (gc >= lo) & (gc <= hi)
        byband[lab] = dict(zip(["p25", "p50", "p75"], map(float, np.quantile(g[k], [0.25, 0.5, 0.75]))))
    res["gaps"] = {"n": int(len(g)), "quantiles": dict(zip(["p10", "p25", "p50", "p75", "p90"], map(float, gq))),
                   "shares": shares, "by_purchase_days": byband}
    say(f"## Days between purchase days ({len(g):,} gaps ending in the year)\n")
    say(f"Median {gq[2]:.0f} days (10th–90th percentile {gq[0]:.0f}–{gq[4]:.0f}); " +
        ", ".join(f"{k} {v:.0%}" for k, v in shares.items()) + ".\n")
    say("| purchase days in the year | 25th / median / 75th percentile gap |\n|---|---|")
    for k, v in byband.items():
        say(f"| {k} | {v['p25']:.0f} / {v['p50']:.0f} / {v['p75']:.0f} days |")
    # churn by tenure and frequency
    first = np.full(nc, 1 << 30, np.int64)
    np.minimum.at(first, bcid, bday)
    acc = {"tenure": {}, "frequency": {}}
    per_date = {"tenure": {}, "frequency": {}}
    for D in cp.TEST_DATES:
        T = cp.day(D)
        a = np.bincount(bcid[(bday >= T - 180) & (bday < T)], minlength=nc) > 0
        f365 = np.bincount(bcid[(bday >= T - 365) & (bday < T)], minlength=nc)
        out = np.bincount(bcid[(bday >= T) & (bday < T + 56)], minlength=nc) > 0
        ids = np.nonzero(a)[0]
        ch = ~out[ids]
        ten = T - first[ids]
        tb = band(ten, [30, 90, 180, 365], ["< 30 days", "30–90", "90–180", "180–365", "365+ (incl. before the data)"])
        fb = band(f365[ids], [2, 4, 6, 12, 24], ["1", "2–3", "4–5", "6–11", "12–23", "24+"])
        for kind, bb in (("tenure", tb), ("frequency", fb)):
            for lab in np.unique(bb):
                k = bb == lab
                s = acc[kind].setdefault(lab, [0, 0])
                s[0] += int(k.sum())
                s[1] += int(ch[k].sum())
                per_date[kind].setdefault(lab, []).append(float(ch[k].mean()))
    res["churn"] = {}
    for kind, order in (("tenure", ["< 30 days", "30–90", "90–180", "180–365", "365+ (incl. before the data)"]),
                        ("frequency", ["1", "2–3", "4–5", "6–11", "12–23", "24+"])):
        tot = sum(v[0] for v in acc[kind].values())
        rows = [{"band": lab, "share_of_base": acc[kind][lab][0] / tot, "churn": acc[kind][lab][1] / acc[kind][lab][0],
                 "churn_min": min(per_date[kind][lab]), "churn_max": max(per_date[kind][lab])} for lab in order]
        res["churn"][kind] = rows
        say(f"\n## 56-day churn by {'tenure (days since the first purchase in the data)' if kind == 'tenure' else 'purchase days in the 365 days before'} (six dates pooled)\n")
        say("| band | share of the base | churn | range over the dates |\n|---|---|---|---|")
        for r in rows:
            say(f"| {r['band']} | {r['share_of_base']:.1%} | {r['churn']:.1%} | {r['churn_min']:.0%}–{r['churn_max']:.0%} |")
    # return curves
    pos = np.arange(len(dd))
    key = c * (1 << 20) + dd
    nxt = np.where(np.r_[same, False], np.r_[dd[1:], 0] - dd, 10 ** 6)
    res["return_curve"] = {}
    for win, (lo, hi, look, edges, labels) in {
            "main": (cp.day("2019-09-20"), cp.day("2020-03-24"), 364, [2, 6], ["one-time (first in a year)", "occasional (2–5 a year)", "loyal (6+ a year)"]),
            "pre-covid check": (cp.day("2019-03-19"), cp.day("2019-06-24"), 179, [2, 4], ["first in 180 days", "2–3 in 180 days", "4+ in 180 days"])}.items():
        e = (dd >= lo) & (dd <= hi)
        cnt = pos - np.searchsorted(key, key - look) + 1
        seg = band(cnt[e], edges, labels)
        gap = nxt[e]
        curves = {}
        say(f"\n## Return curve, {win}: P(next purchase within X days) after a purchase day in {cp.date(lo)} .. "
            f"{cp.date(hi)}\n")
        say("| segment | events | 7 d | 14 d | 28 d | 56 d | 91 d | 182 d | median days (returners) |\n"
            "|---|---|---|---|---|---|---|---|---|")
        for lab in labels:
            k = seg == lab
            gg = gap[k]
            cur = [float((gg <= x).mean()) for x in range(1, 183)]
            ret = gg[gg <= 182]
            curves[lab] = {"events": int(k.sum()), "p_by_day": cur, "median_days_returners": float(np.median(ret))}
            say(f"| {lab} | {k.sum():,} | " + " | ".join(f"{cur[x - 1]:.0%}" for x in (7, 14, 28, 56, 91, 182)) +
                f" | {np.median(ret):.0f} |")
        res["return_curve"][win] = curves
    say("\nMain window: the follow-up of purchases from Jan 2020 runs into the spring 2020 lockdown; the check uses a "
        "pre-COVID window with a 180-day look-back.\n")
    # money: the replica
    cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
    cp.CACHE = os.path.join(HERE, ".cache", "villoid")
    vt = cp._load("full")
    _, vd, vc, vs, _ = baskets(vt)
    vEND = int(vt.day.max()) + 1
    vm = vd >= vEND - 365
    vsp = np.bincount(vc[vm], weights=vs[vm])
    vsp = vsp[vsp > 0] * EUR
    vtop, _, vgini = lorenz(vsp)
    srt = np.sort(vsp)[::-1]
    res["money_replica"] = {"customers": int(len(vsp)), "mean_12m_eur": float(vsp.mean()),
                            "median_12m_eur": float(np.median(vsp)),
                            "top10_mean_eur": float(srt[:int(np.ceil(0.1 * len(srt)))].mean()),
                            "top_share": vtop, "gini": vgini}
    say(f"## Money (Villoid replica, EUR 409 per price unit)\n")
    say(f"{len(vsp):,} customers bought online in the last 12 months: mean €{vsp.mean():.0f}, median "
        f"€{np.median(vsp):.0f}; the top 10% average €{res['money_replica']['top10_mean_eur']:.0f}. Top 10% share of "
        f"revenue {vtop['10%']:.0%} (H&M all channels {top['10%']:.0%}), Gini {vgini:.2f}.\n")
    save("c92", res)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["c92", "c93", "c94"])
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    {"c92": c92, "c93": c93, "c94": c94}[x.cmd]()
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


IG = ["Ladieswear", "Divided", "Menswear", "Baby/Children", "Sport"]


def discount_flags(tx, ai):
    """Per line: price below 90% of the article's highest price so far (a markdown)."""
    o = np.lexsort((tx.day, ai))
    rm = pd.Series(tx.price[o]).groupby(ai[o]).cummax().values
    disc = np.empty(len(tx), bool)
    disc[o] = tx.price[o] < 0.9 * rm
    return disc


def c93():
    tx = cp._load("full")
    art = cp._articles().sort_values("article_id").reset_index(drop=True)
    aid = art.article_id.values.astype(np.int64)
    ai = np.searchsorted(aid, tx.art)
    T = cp.day("2019-09-24")
    nc = int(tx.cid.max()) + 1
    st, bday, bcid, bspend, bitems = baskets(tx)
    disc = discount_flags(tx, ai)
    s0, sT = np.searchsorted(tx.day, [T - 365, T])
    lc = tx.cid[s0:sT].astype(np.int64)
    la = ai[s0:sT]
    items = np.bincount(lc, minlength=nc).astype(np.float64)
    on_i = np.bincount(lc, weights=(tx.ch[s0:sT] == 2).astype(np.float64), minlength=nc)
    dc_i = np.bincount(lc, weights=disc[s0:sT].astype(np.float64), minlength=nc)
    igc = art.index_group_name.map({n: i for i, n in enumerate(IG)}).fillna(0).astype(int).values
    ig_i = np.stack([np.bincount(lc, weights=(igc[la] == g).astype(np.float64), minlength=nc) for g in range(5)], 1)
    dep = art.department_no.astype("category").cat.codes.values.astype(np.int64)
    ndep = np.bincount(np.unique(lc * 400 + dep[la]) // 400, minlength=nc)
    del lc, la

    def per_cust(lo, hi, w=None):
        m = (bday >= lo) & (bday < hi)
        return np.bincount(bcid[m], weights=None if w is None else w[m], minlength=nc).astype(np.float64)
    days365, spend365 = per_cust(T - 365, T), per_cust(T - 365, T, bspend)
    days90, spend90 = per_cust(T - 90, T), per_cust(T - 90, T, bspend)
    active = per_cust(T - 180, T) > 0
    fut182, fut56 = per_cust(T, T + 182) > 0, per_cust(T, T + 56) > 0
    last = np.full(nc, -1, np.int64)
    m = bday < T
    np.maximum.at(last, bcid[m], bday[m])
    first = np.full(nc, 1 << 30, np.int64)
    np.minimum.at(first, bcid, bday)
    # first basket traits (customers acquired after the burn-in)
    fb = np.full(nc, -1, np.int64)
    o = np.lexsort((bday, bcid))
    newc = np.r_[True, bcid[o][1:] != bcid[o][:-1]]
    fb[bcid[o][newc]] = o[newc]
    b_on = np.add.reduceat((tx.ch == 2).astype(np.float64), st) / bitems
    b_dc = np.add.reduceat(disc.astype(np.float64), st) / bitems
    # median gap between purchase days in the year
    c_, d_ = bcid[o], bday[o]
    same = (c_[1:] == c_[:-1]) & (d_[1:] >= T - 365) & (d_[1:] < T)
    gaps = pd.Series((d_[1:] - d_[:-1])[same]).groupby(c_[1:][same]).median()
    mgap = np.full(nc, np.nan)
    mgap[gaps.index.values] = gaps.values
    cu = pd.read_parquet(os.path.join(cp.DATA, "customers.parquet"),
                         columns=["cid", "age", "club_member_status", "fashion_news_frequency"]).set_index("cid")
    cu = cu.reindex(np.arange(nc))
    age = cu.age.values.astype(np.float64)
    club = (cu.club_member_status.astype(str).values == "ACTIVE")
    news = (cu.fashion_news_frequency.astype(str).values == "Regularly")
    ids = np.nonzero(active)[0]
    sp = spend365[ids]
    p40, p60, p90 = np.quantile(sp, [0.4, 0.6, 0.9])
    groups = {"top 10% by 12-month spend": ids[sp >= p90], "middle (40th–60th percentile)": ids[(sp >= p40) & (sp < p60)],
              "lapsed (no purchase in the next 182 days)": ids[~fut182[ids]], "all active customers": ids}
    mean_sp = sp.mean()
    acq = cp.day("2018-12-20")
    prof = {}
    for nm, g in groups.items():
        f = g[(first[g] >= acq) & (fb[g] >= 0)]
        fbk = fb[f]
        multi = days365[g] >= 2
        r = {"customers": int(len(g)), "share_of_active": len(g) / len(ids),
             "share_of_revenue": float(spend365[g].sum() / spend365[ids].sum()),
             "spend_index": float(spend365[g].mean() / mean_sp),
             "purchase_days_median": float(np.median(days365[g])), "purchase_days_mean": float(days365[g].mean()),
             "items_per_day": float((items[g] / np.maximum(days365[g], 1)).mean()),
             "spend_per_day_index": float((spend365[g] / np.maximum(days365[g], 1)).mean() /
                                          (spend365[ids] / np.maximum(days365[ids], 1)).mean()),
             "discount_share": float(dc_i[g].sum() / items[g].sum()), "online_share": float(on_i[g].sum() / items[g].sum()),
             "index_groups": {IG[k]: float(ig_i[g, k].sum() / items[g].sum()) for k in range(5)},
             "departments_median": float(np.median(ndep[g])),
             "age_median": float(np.nanmedian(age[g])), "age_under_25": float(np.nanmean(age[g] < 25)),
             "club_active": float(club[g].mean()), "newsletter_regularly": float(news[g].mean()),
             "tenure_median_days": float(np.median(T - first[g])),
             "acquired_in_data": float(len(f) / len(g)),
             "first_order_items": float(bitems[fbk].mean()) if len(f) else None,
             "first_order_spend_index": float(bspend[fbk].mean() / bspend[fb[ids[(first[ids] >= acq) & (fb[ids] >= 0)]]].mean()) if len(f) else None,
             "first_order_online": float((b_on[fbk] > 0.5).mean()) if len(f) else None,
             "first_order_all_markdown": float((b_dc[fbk] >= 0.999).mean()) if len(f) else None,
             "median_gap_days": float(np.nanmedian(mgap[g][multi])) if multi.any() else None,
             "days_since_last_median": float(np.median(T - last[g])),
             "last90_vs_before_days": float((days90[g].sum() / 90) / ((days365[g] - days90[g]).sum() / 275)),
             "last90_vs_before_spend": float((spend90[g].sum() / 90) / ((spend365[g] - spend90[g]).sum() / 275)),
             # established: already buying in the burn-in months (first purchase in the data before 2018-12-20)
             "established_share": float((first[g] < acq).mean()),
             "last90_vs_before_days_established": float(
                 (days90[g][first[g] < acq].sum() / 90) / ((days365[g] - days90[g])[first[g] < acq].sum() / 275)),
             "last90_vs_before_spend_established": float(
                 (spend90[g][first[g] < acq].sum() / 90) / ((spend365[g] - spend90[g])[first[g] < acq].sum() / 275)),
             "churn_56": float(1 - fut56[g].mean()), "lapse_182": float(1 - fut182[g].mean())}
        prof[nm] = r
    say("# C93: a valuable customer against a lapsing one (H&M, T = 2019-09-24, active = bought in the 180 days before)\n")
    cols = list(groups)
    say("| | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    fmt = [("customers", "{:,}"), ("share_of_active", "{:.0%}"), ("share_of_revenue", "{:.0%}"),
           ("spend_index", "{:.2f}×"), ("purchase_days_median", "{:.0f}"), ("purchase_days_mean", "{:.1f}"),
           ("items_per_day", "{:.2f}"), ("spend_per_day_index", "{:.2f}×"), ("discount_share", "{:.0%}"),
           ("online_share", "{:.0%}"), ("departments_median", "{:.0f}"), ("age_median", "{:.0f}"),
           ("age_under_25", "{:.0%}"), ("club_active", "{:.0%}"), ("newsletter_regularly", "{:.0%}"),
           ("tenure_median_days", "{:.0f}"), ("acquired_in_data", "{:.0%}"), ("first_order_items", "{:.2f}"),
           ("first_order_spend_index", "{:.2f}×"), ("first_order_online", "{:.0%}"),
           ("first_order_all_markdown", "{:.0%}"), ("median_gap_days", "{:.0f}"), ("days_since_last_median", "{:.0f}"),
           ("last90_vs_before_days", "{:.2f}×"), ("last90_vs_before_spend", "{:.2f}×"),
           ("established_share", "{:.0%}"), ("last90_vs_before_days_established", "{:.2f}×"),
           ("last90_vs_before_spend_established", "{:.2f}×"), ("churn_56", "{:.0%}"),
           ("lapse_182", "{:.0%}")]
    for k, f_ in fmt:
        say(f"| {k} | " + " | ".join("" if prof[c][k] is None else f_.format(prof[c][k]) for c in cols) + " |")
    for k in range(5):
        say(f"| items: {IG[k]} | " + " | ".join(f"{prof[c]['index_groups'][IG[k]]:.0%}" for c in cols) + " |")
    # weekly spend curve before T: lapsed vs retained (bought within 56 days), matched on spend decile x days band
    dec = np.digitize(spend365, np.quantile(sp, np.linspace(0.1, 0.9, 9)))
    dband = np.digitize(days365, [2, 4, 6, 12])
    cell = dec * 10 + dband
    curves = {}
    for nm, pool in (("all active", ids), ("top 20% by 12-month spend", ids[sp >= np.quantile(sp, 0.8)])):
        lap = pool[~fut182[pool]]
        ret = pool[fut56[pool]]
        nl = np.bincount(cell[lap], minlength=100).astype(np.float64)
        nr = np.bincount(cell[ret], minlength=100).astype(np.float64)
        wr = np.where(nr[cell[ret]] > 0, nl[cell[ret]] / np.maximum(nr[cell[ret]], 1), 0)
        sel = np.r_[lap, ret]
        w = np.r_[np.ones(len(lap)), wr]
        grp = np.r_[np.zeros(len(lap), int), np.ones(len(ret), int)]
        pos = np.full(nc, -1, np.int64)
        pos[sel] = np.arange(len(sel))
        m = (bday >= T - 364) & (bday < T) & (pos[bcid] >= 0)
        k = (bday[m] - (T - 364)) // 7
        W = np.bincount(pos[bcid[m]] * 52 + k, weights=bspend[m], minlength=len(sel) * 52).reshape(len(sel), 52)
        P = np.bincount(pos[bcid[m]] * 52 + k, minlength=len(sel) * 52).reshape(len(sel), 52) > 0
        out = {}
        for gi, gname in ((0, "lapsed"), (1, "retained (matched)")):
            gm = grp == gi
            ww = w[gm]
            sw = (W[gm] * ww[:, None]).sum(0) / ww.sum()
            pw = (P[gm] * ww[:, None]).sum(0) / ww.sum()
            out[gname] = {"spend_per_week": sw, "buy_share_per_week": pw}
        base = out["lapsed"]["spend_per_week"].mean()
        res = {}
        for gname, v in out.items():
            idx = v["spend_per_week"] / base
            res[gname] = {"spend_index_by_week": [float(x) for x in idx],
                          "buy_share_by_week": [float(x) for x in v["buy_share_per_week"]],
                          "last8_vs_weeks_26_9": float(idx[-8:].mean() / idx[-26:-8].mean()),
                          "no_purchase_last8": None}
        res["lapsed"]["no_purchase_last8"] = float((P[grp == 0][:, -8:].sum(1) == 0).mean())
        res["retained (matched)"]["no_purchase_last8"] = float(
            ((P[grp == 1][:, -8:].sum(1) == 0) * w[grp == 1]).sum() / w[grp == 1].sum())
        res["n_lapsed"], res["n_retained"] = int(len(lap)), int(len(ret))
        curves[nm] = res
        say(f"\n## Weekly spend before T, {nm}: {len(lap):,} lapsed vs {len(ret):,} retained, reweighted to the "
            "lapsed customers' 12-month spend decile x purchase-day band\n")
        say("Spend index (1 = the lapsed group's average week over the year):\n")
        say("| weeks before T | " + " | ".join(str(52 - j) for j in range(26, 52, 2)) + " |\n|---|" + "---|" * 13)
        for gname in ("lapsed", "retained (matched)"):
            v = res[gname]["spend_index_by_week"]
            say(f"| {gname} | " + " | ".join(f"{v[j]:.2f}" for j in range(26, 52, 2)) + " |")
        for gname in ("lapsed", "retained (matched)"):
            r_ = res[gname]
            say(f"- {gname}: last 8 weeks vs weeks 26–9 before T {r_['last8_vs_weeks_26_9']:.2f}×; no purchase in the "
                f"last 8 weeks {r_['no_purchase_last8']:.0%}; first half of the year (weeks 52–27) index "
                f"{np.mean(r_['spend_index_by_week'][:26]):.2f}")
    # money: the replica's 12-month spend of the same groups
    cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
    cp.CACHE = os.path.join(HERE, ".cache", "villoid")
    vt = cp._load("full")
    _, vd, vc, vs, _ = baskets(vt)
    vn = int(vt.cid.max()) + 1
    va = np.bincount(vc[(vd >= T - 180) & (vd < T)], minlength=vn) > 0
    vsp = np.bincount(vc[(vd >= T - 365) & (vd < T)], weights=vs[(vd >= T - 365) & (vd < T)], minlength=vn) * EUR
    vf = np.bincount(vc[(vd >= T) & (vd < T + 182)], minlength=vn) > 0
    vi = np.nonzero(va)[0]
    q40, q60, q90 = np.quantile(vsp[vi], [0.4, 0.6, 0.9])
    money = {"top 10%": float(vsp[vi][vsp[vi] >= q90].mean()), "middle": float(vsp[vi][(vsp[vi] >= q40) & (vsp[vi] < q60)].mean()),
             "lapsed": float(vsp[vi][~vf[vi]].mean()), "all active": float(vsp[vi].mean()), "active customers": int(len(vi))}
    say(f"\nMoney (Villoid replica, online only, same T): 12-month spend, top 10% €{money['top 10%']:.0f}, middle "
        f"€{money['middle']:.0f}, lapsed €{money['lapsed']:.0f}, all active €{money['all active']:.0f} "
        f"({len(vi):,} active).\n")
    save("c93", {"T": "2019-09-24", "profiles": prof, "weekly_curves": curves, "money_replica_12m_eur": money})


def fgroup(n):
    if n.startswith(("bg_", "gg_")):
        return "lifetime model (BG/NBD)"
    if n in ("FN", "Active", "club_member_status", "fashion_news_frequency"):
        return "H&M's club and newsletter flags"
    if n == "age":
        return "age"
    if n in ("disc_share_180", "price_rel_180"):
        return "discount share and price level"
    if n in ("online_share", "online_share_90", "online_shift"):
        return "channel"
    if n in ("n_depts", "n_pgroups", "n_igroups", "fav_dept_trend", "fav_dept_share", "mix_trend"):
        return "assortment mix (incl. favourite department fading)"
    if n.startswith("ly_"):
        return "same season last year"
    if n.startswith(("prod_te", "art_te")):
        return "products' past buyers"
    if n.startswith("mkt_"):
        return "market state"
    if n.startswith("pc_"):
        return "postal code"
    return "recency, frequency, spend"


def c94():
    tx = cp._load("full")
    st, bday, bcid, bspend, bitems = baskets(tx)
    nc = int(tx.cid.max()) + 1
    cu = pd.read_parquet(os.path.join(cp.DATA, "customers.parquet"),
                         columns=["cid", "FN", "Active", "club_member_status", "fashion_news_frequency"]).set_index("cid")
    cu = cu.reindex(np.arange(nc))
    def lab(s):
        s = s.astype(object)
        return np.where(s.isna().values, "missing", s.fillna("").astype(str).values).astype(str)
    flags = {"club status": lab(cu.club_member_status), "fashion news": lab(cu.fashion_news_frequency),
             "FN (newsletter flag)": np.where(cu.FN.values == 1, "1", "missing"),
             "Active flag": np.where(cu.Active.values == 1, "1", "missing")}
    bands = ["1", "2–3", "4–5", "6–11", "12+"]
    rows = {k: {} for k in flags}
    per_date = {k: {} for k in flags}
    band_tot = np.zeros(5)
    cell = {k: {} for k in flags}
    for D in cp.TEST_DATES:
        T = cp.day(D)
        a = np.bincount(bcid[(bday >= T - 180) & (bday < T)], minlength=nc) > 0
        f365 = np.bincount(bcid[(bday >= T - 365) & (bday < T)], minlength=nc)
        ret = np.bincount(bcid[(bday >= T) & (bday < T + 56)], minlength=nc) > 0
        ids = np.nonzero(a)[0]
        b = np.digitize(f365[ids], [2, 4, 6, 12])
        band_tot += np.bincount(b, minlength=5)
        r = ret[ids]
        for k, v in flags.items():
            vv = v[ids]
            for s in np.unique(vv):
                m = vv == s
                c = cell[k].setdefault(s, np.zeros((5, 2)))
                c[:, 0] += np.bincount(b[m], minlength=5)
                c[:, 1] += np.bincount(b[m], weights=r[m].astype(np.float64), minlength=5)
                per_date[k].setdefault(s, []).append(float(r[m].mean()))
    wb = band_tot / band_tot.sum()
    res = {"frequency_band_mix": dict(zip(bands, map(float, wb))), "by_flag": {}}
    say("# C94: whose signal is it? H&M's own actions in the retention data\n")
    say("56-day return rate (bought again within 56 days) of the active base, six dates pooled. Standardised = the "
        "rate if the group had the base's mix of purchase-day bands (1 / 2–3 / 4–5 / 6–11 / 12+ in the year), i.e. "
        "net of how often its members buy anyway.\n")
    total = band_tot.sum()
    for k in flags:
        say(f"## {k}\n")
        say("| status | share of the base | return rate | standardised | range over the dates | return rate by band 1 / 2–3 / 4–5 / 6–11 / 12+ |\n"
            "|---|---|---|---|---|---|")
        out = {}
        for s, c in sorted(cell[k].items(), key=lambda kv: -kv[1][:, 0].sum()):
            n = c[:, 0].sum()
            raw = c[:, 1].sum() / n
            rb = np.where(c[:, 0] > 0, c[:, 1] / np.maximum(c[:, 0], 1), np.nan)
            std = float(np.nansum(wb * rb) / wb[~np.isnan(rb)].sum())
            out[s] = {"share_of_base": float(n / total), "return_rate": float(raw), "standardised": std,
                      "by_band": [None if np.isnan(x) else float(x) for x in rb],
                      "per_date": per_date[k][s]}
            say(f"| {s} | {n / total:.1%} | {raw:.1%} | {std:.1%} | {min(per_date[k][s]):.0%}–{max(per_date[k][s]):.0%} | "
                + " / ".join("–" if np.isnan(x) else f"{x:.0%}" for x in rb) + " |")
        res["by_flag"][k] = out
        say("")
    # does the gap grow toward the snapshot (Sep 2020)?
    say("## Does the gap grow toward the snapshot date (customers.parquet is from Sep 2020)?\n")
    say("| date | club ACTIVE minus the rest (return rate) | fashion news Regularly minus NONE |\n|---|---|---|")
    gaps = []
    for i, D in enumerate(cp.TEST_DATES):
        cl = res["by_flag"]["club status"]
        fnw = res["by_flag"]["fashion news"]
        others = [s for s in cl if s != "ACTIVE"]
        # weighted mean of the non-ACTIVE statuses at this date
        w = np.array([cl[s]["share_of_base"] for s in others])
        rest = float(np.sum([cl[s]["per_date"][i] for s in others] * w) / w.sum())
        g1 = cl["ACTIVE"]["per_date"][i] - rest
        g2 = fnw["Regularly"]["per_date"][i] - fnw["NONE"]["per_date"][i] if "NONE" in fnw else float("nan")
        gaps.append({"date": D, "club_gap": g1, "news_gap": g2})
        say(f"| {D} | {100 * g1:+.1f} points | {100 * g2:+.1f} points |")
    res["gap_by_date"] = gaps
    # LEFT CLUB: when did they last buy?
    lastb = np.full(nc, -1, np.int64)
    np.maximum.at(lastb, bcid, bday)
    cs = flags["club status"]
    left = np.nonzero((cs == "LEFT CLUB") & (lastb >= 0))[0]
    other = np.nonzero((cs == "ACTIVE") & (lastb >= 0))[0]
    end = int(tx.day.max())
    lq = {nm: {"customers": int(len(g)), "median_days_since_last_purchase_at_end": float(np.median(end - lastb[g])),
               "share_last_purchase_before_2020_03": float((lastb[g] < cp.day("2020-03-01")).mean())}
          for nm, g in (("LEFT CLUB", left), ("ACTIVE", other))}
    res["left_club"] = lq
    say(f"\nLEFT CLUB customers who bought in the data: {len(left):,}; their median last purchase is "
        f"{lq['LEFT CLUB']['median_days_since_last_purchase_at_end']:.0f} days before the end of the data (ACTIVE "
        f"{lq['ACTIVE']['median_days_since_last_purchase_at_end']:.0f}); "
        f"{lq['LEFT CLUB']['share_last_purchase_before_2020_03']:.0%} bought last before March 2020 (ACTIVE "
        f"{lq['ACTIVE']['share_last_purchase_before_2020_03']:.0%}).\n")
    # promotion weeks
    art = cp._articles().sort_values("article_id").reset_index(drop=True)
    aid = art.article_id.values.astype(np.int64)
    disc = discount_flags(tx, np.searchsorted(aid, tx.art))
    w0 = cp.day("2019-01-01")
    weeks = []
    for k in range((cp.day("2020-09-15") - w0) // 7):
        lo = w0 + 7 * k
        s0, s1 = np.searchsorted(tx.day, [lo, lo + 7])
        base = np.bincount(bcid[(bday >= lo - 180) & (bday < lo)], minlength=nc) > 0
        buy = np.bincount(bcid[(bday >= lo) & (bday < lo + 7)], minlength=nc) > 0
        weeks.append({"week_start": cp.date(lo), "discount_share": float(disc[s0:s1].mean()),
                      "return_rate": float((buy & base).sum() / base.sum())})
    W = pd.DataFrame(weeks)
    pre = W[W.week_start < "2020-03-01"]
    q = pre.discount_share.quantile([0.25, 0.75]).values
    hi = pre[pre.discount_share >= q[1]].return_rate.mean()
    lo_ = pre[pre.discount_share <= q[0]].return_rate.mean()
    corr = float(pre.discount_share.corr(pre.return_rate))
    res["promotion_weeks"] = {"weeks": weeks, "pre_covid_corr": corr, "top_quarter_vs_bottom_quarter": float(hi / lo_),
                              "return_rate_top_quarter": float(hi), "return_rate_bottom_quarter": float(lo_)}
    say("## Promotion weeks (pre-COVID weeks, Jan 2019 – Feb 2020)\n")
    say(f"Weekly return rate = share of the customers active in the 180 days before who buy that week. Correlation with "
        f"the week's share of items sold below 90% of their highest price: {corr:+.2f}. Weeks in the top quarter by "
        f"discount share: {hi:.2%} of the base buys, bottom quarter {lo_:.2%} ({hi / lo_:.2f}×). Discount weeks are "
        "also the season-end sales (January, June–July), so season and promotion cannot be told apart here. C71: on "
        "the value-ranked list the weekly return rate is 1.15–1.19× higher in discount-heavy weeks for every tercile "
        "of promotion responsiveness.\n")
    # the churn model's gain by feature group (the drift study's saved classifiers)
    import lightgbm as lgb
    shares = {}
    files = sorted(glob.glob(os.path.join(HERE, ".cache", "drift", "*_m0.txt")))
    for f in files:
        b = lgb.Booster(model_file=f)
        g = b.feature_importance("gain")
        tot = g.sum()
        for n, v in zip(b.feature_name(), g):
            shares.setdefault(fgroup(n), []).append(0.0)
            shares[fgroup(n)][-1] += v / tot
    # each list holds one entry per (feature, file); sum per file instead
    per = {}
    for f in files:
        b = lgb.Booster(model_file=f)
        g = b.feature_importance("gain")
        tot = g.sum()
        acc = {}
        for n, v in zip(b.feature_name(), g):
            acc[fgroup(n)] = acc.get(fgroup(n), 0.0) + v / tot
        for k, v in acc.items():
            per.setdefault(k, []).append(v)
    imp = {k: float(np.mean(v)) for k, v in per.items()}
    res["model_gain_by_group"] = {"models": len(files), "share": imp}
    say(f"## What the churn model leans on (share of split gain, mean of {len(files)} fitted models)\n")
    say("| feature group | share of gain | shaped by H&M's own actions? |\n|---|---|---|")
    hm = {"H&M's club and newsletter flags": "yes: who was enrolled and mailed",
          "discount share and price level": "partly: H&M sets the prices and the sales calendar",
          "assortment mix (incl. favourite department fading)": "partly: H&M decides what stays in the range",
          "market state": "partly: campaigns, sales and store closures",
          "products' past buyers": "partly: product quality and range",
          "same season last year": "partly: last year's campaigns"}
    for k, v in sorted(imp.items(), key=lambda kv: -kv[1]):
        say(f"| {k} | {v:.1%} | {hm.get(k, 'mostly the customer')} |")
    save("c94", res)


if __name__ == "__main__":
    main()
