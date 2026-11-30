"""Offline analysis of dumped predictions (churn_train.py DUMP_TAG -> .cache/dumps). Post-hoc evaluation only:
nothing here feeds a model. It reads the test outcome through churn_prepare, like the harness does.

usage: analyze.py <what> <tag> [mode] [--seed S] [--out file.md]
  what: blend | calib | segments | target | errors | all
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def load(tag, mode, seed):
    tx = cp._load(mode)
    cust = cp._customers(mode)
    dates = cp.SCREEN_DATES if mode == "screen" else cp.TEST_DATES
    res = []
    for d in dates:
        f = os.path.join(HERE, ".cache", "dumps", f"{tag}_{mode}_{d}_s{seed}.npz")
        if not os.path.exists(f):
            say(f"missing {f}")
            continue
        z = dict(np.load(f))
        T = cp.day(d)
        ids = z["ids"]
        y, spend = cp._outcome(tx, T, ids)
        trail = cp.trailing_spend(tx, T, ids)
        # segment descriptors, all from data before T
        w = tx.between(0, T)
        n = int(max(ids.max(), w.cid.max())) + 1
        first = np.full(n, 10_000, np.int32)
        np.minimum.at(first, w.cid, w.day.astype(np.int32))
        last = np.full(n, -1, np.int32)
        np.maximum.at(last, w.cid, w.day.astype(np.int32))
        key = np.unique(w.cid[w.day >= T - 365].astype(np.int64) * 1024 + w.day[w.day >= T - 365].astype(np.int64))
        nd365 = np.bincount((key // 1024).astype(np.int64), minlength=n)
        age = np.full(int(cust.cid.max()) + 2, np.nan)
        age[cust.cid.values] = cust.age.values
        z.update(window=d, y=y.astype(np.float64), spend=spend.astype(np.float64) * 100,
                 trail=trail.astype(np.float64) * 100, tenure=(T - first[ids]).astype(np.float64),
                 recency=(T - last[ids]).astype(np.float64), nd365=nd365[ids].astype(np.float64),
                 age=age[np.minimum(ids, len(age) - 1)])
        res.append(z)
    return res


def ap(y, s):
    return cp.average_precision(y.astype(np.int8), np.asarray(s, np.float64))


def blend(res):
    say("## Blend of classifier and hazard (AP per window)")
    ws = [0.0, 0.25, 0.5, 0.75, 1.0]
    say("| window | " + " | ".join(f"w_clf={w}" for w in ws) + " | rank-avg |")
    say("|---" * (len(ws) + 2) + "|")
    tot = np.zeros(len(ws) + 1)
    for r in res:
        a_, b_ = ("p_global", "p_seg") if "p_seg" in r else ("p_clf", "p_haz")
        if b_ not in r:
            continue
        row = [ap(r["y"], w * r[a_] + (1 - w) * r[b_]) for w in ws]
        rk = (np.argsort(np.argsort(r[a_])) + np.argsort(np.argsort(r[b_]))).astype(np.float64)
        row.append(ap(r["y"], rk))
        tot += row
        say(f"| {r['window']} | " + " | ".join(f"{v:.5f}" for v in row) + " |")
    say("| mean | " + " | ".join(f"{v / len(res):.5f}" for v in tot) + " |")


def stack(res):
    """C17: the stack (p_final) against its parts and fixed blends."""
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))     # noqa: E731
    cols = {"gbdt": lambda r: r["p_clf"], "hazard": lambda r: r["p_haz"], "bgnbd": lambda r: r["p_bg"],
            "0.5 gbdt+hazard": lambda r: 0.5 * (r["p_clf"] + r["p_haz"]),
            "logit .8 gbdt+.2 bg": lambda r: 0.8 * lg(r["p_clf"]) + 0.2 * lg(r["p_bg"]),
            "logit .45/.35/.2": lambda r: 0.45 * lg(r["p_clf"]) + 0.35 * lg(r["p_haz"]) + 0.2 * lg(r["p_bg"]),
            "stack": lambda r: r["p_final"]}
    say("## C17 stack vs parts (AP per window)\n")
    say("| window | " + " | ".join(cols) + " |")
    say("|---" * (len(cols) + 1) + "|")
    tot = np.zeros(len(cols))
    for r in res:
        row = np.array([ap(r["y"], f(r)) for f in cols.values()])
        tot += row
        say(f"| {r['window']} | " + " | ".join(f"{v:.5f}" for v in row) + " |")
    say("| mean | " + " | ".join(f"{v / len(res):.5f}" for v in tot) + " |")


def mlp(res):
    """C41: AP of the logit blend of the trees and the MLP by MLP weight."""
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))     # noqa: E731
    ws = [0.0, 0.1, 0.25, 0.4, 0.5, 0.75, 1.0]
    say("## Trees + MLP logit blend (AP by MLP weight)\n")
    say("| window | " + " | ".join(f"w={w}" for w in ws) + " | corr(logits) |")
    say("|---" * (len(ws) + 2) + "|")
    tot = np.zeros(len(ws))
    for r in res:
        a, b = lg(r["p_gbdt"]), lg(r["p_mlp"])
        row = np.array([ap(r["y"], (1 - w) * a + w * b) for w in ws])
        tot += row
        say(f"| {r['window']} | " + " | ".join(f"{v:.5f}" for v in row) + f" | {np.corrcoef(a, b)[0, 1]:.3f} |")
    say("| mean | " + " | ".join(f"{v / len(res):.5f}" for v in tot) + " | |")


def calib(res):
    say("## Calibration (10 bins of predicted P(churn))")
    for r in res:
        p = final_p(r)
        y = r["y"]
        bins = np.clip((p * 10).astype(int), 0, 9)
        ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10)
                  if (bins == b).any())
        say(f"- {r['window']}: mean pred {p.mean():.3f} vs actual {y.mean():.3f}; ECE {ece:.4f}; "
            f"Brier {np.mean((p - y) ** 2):.4f}")
    r = res[-1]
    p = final_p(r)
    say(f"\nReliability table, {r['window']}:\n\n| bin | n | mean pred | actual |\n|---|---|---|---|")
    bins = np.clip((p * 10).astype(int), 0, 9)
    for b in range(10):
        m = bins == b
        if m.any():
            say(f"| {b / 10:.1f}-{(b + 1) / 10:.1f} | {m.sum()} | {p[m].mean():.3f} | {r['y'][m].mean():.3f} |")


def final_p(r):
    return r.get("p_final", r["p_clf"] if "p_haz" not in r else 0.5 * (r["p_clf"] + r["p_haz"]))


def segments(res):
    say("## Segments (AP, base rate, share of customers), pooled over windows")
    segs = {
        "new (tenure < 180d)": lambda r: r["tenure"] < 180,
        "established (tenure >= 180d)": lambda r: r["tenure"] >= 180,
        "one purchase day in 365d": lambda r: r["nd365"] <= 1,
        "2-4 purchase days": lambda r: (r["nd365"] >= 2) & (r["nd365"] <= 4),
        "5-11 purchase days": lambda r: (r["nd365"] >= 5) & (r["nd365"] <= 11),
        "loyal (12+ purchase days)": lambda r: r["nd365"] >= 12,
        "top 20% trailing spend": lambda r: r["trail"] >= np.quantile(r["trail"], 0.8),
        "age < 30": lambda r: r["age"] < 30,
        "age 30-49": lambda r: (r["age"] >= 30) & (r["age"] < 50),
        "age 50+": lambda r: r["age"] >= 50,
    }
    say("| segment | share | churn rate | AP model | AP BG/NBD | ROC-AUC model | mean pred |")
    say("|---|---|---|---|---|---|---|")
    for name, f in segs.items():
        sh, cr, a, ab, au, mp = [], [], [], [], [], []
        for r in res:
            m = f(r)
            if m.sum() < 100:
                continue
            p = final_p(r)
            sh.append(m.mean()); cr.append(r["y"][m].mean()); a.append(ap(r["y"][m], p[m]))
            ab.append(ap(r["y"][m], r["p_bg"][m])); au.append(cp.roc_auc(r["y"][m], p[m])); mp.append(p[m].mean())
        say(f"| {name} | {np.mean(sh):.3f} | {np.mean(cr):.3f} | {np.mean(a):.4f} | {np.mean(ab):.4f} | "
            f"{np.mean(au):.4f} | {np.mean(mp):.3f} |")


def target(res):
    say("## Who to target: share of the lost value captured when contacting the top k% of the whole base")
    say("Lost value of a customer = churned x trailing-180-day spend x 56/180 (the harness definition).")
    say("Also: next-56-day spend of the contacted group that is *not* lost (customers who buy anyway).\n")
    ks = [0.05, 0.10, 0.20]
    rules = {
        "random": lambda r: np.random.default_rng(0).random(len(r["y"])),
        "P(churn)": final_p,
        "trailing spend": lambda r: r["trail"],
        "P(churn) x trailing spend": lambda r: final_p(r) * r["trail"],
        "P(churn) x predicted value": lambda r: final_p(r) * np.expm1(r["value"]) if r["value"].max() < 30
        else final_p(r) * r["value"],
    }
    if "e_cond" in res[0]:
        rules["P(churn) x E[spend | buys] (C7 expected lost value)"] = lambda r: final_p(r) * r["e_cond"]
        rules["P(churn) x sqrt(trail x E[spend | buys])"] = lambda r: final_p(r) * np.sqrt(r["trail"] * r["e_cond"])
        rules["E[spend | buys]"] = lambda r: r["e_cond"]
    say("Columns: share of all lost value in the top k% of the base; `ws` = the harness worth_saving (share of the "
        "top-20%-spend segment's lost value in its top 10%); `fwd` = share of the *next-56-day spend of the "
        "segment's buyers* that the same 10% holds (contacting people who would buy anyway).\n")
    say("| rule | " + " | ".join(f"top {int(k * 100)}%" for k in ks) + " | ws | fwd | churn rate top 10% |")
    say("|---" * (len(ks) + 4) + "|")
    for name, f in rules.items():
        cap = np.zeros(len(ks)); cr = 0.0; ws = 0.0; fwd = 0.0
        for r in res:
            s = f(r)
            lost = r["y"] * r["trail"] * 56 / 180
            o = np.argsort(-s, kind="mergesort")
            c = np.cumsum(lost[o]) / lost.sum()
            cap += [c[int(k * len(o)) - 1] for k in ks]
            cr += r["y"][o[: int(0.1 * len(o))]].mean()
            ws += cp.worth_saving(r["y"], r["trail"], s)
            val = np.argsort(-r["trail"], kind="mergesort")[: int(np.ceil(0.2 * len(o)))]
            flag = val[np.argsort(-s[val], kind="mergesort")[: int(np.ceil(0.1 * len(val)))]]
            fwd += r["spend"][flag].sum() / r["spend"][val].sum()
        n = len(res)
        say(f"| {name} | " + " | ".join(f"{v / n:.3f}" for v in cap) + f" | {ws / n:.4f} | {fwd / n:.3f} | {cr / n:.3f} |")


def value(res):
    say("## Value model: money calibration (predicted vs actual 56-day spend, x100 price units)")
    say("| window | sum pred / sum actual | top-decile pred share | top-decile actual share | Spearman |")
    say("|---|---|---|---|---|")
    from scipy.stats import spearmanr
    for r in res:
        v = r.get("value_raw", np.expm1(r["value"]))
        o = np.argsort(-v)[: len(v) // 10]
        say(f"| {r['window']} | {v.sum() / r['spend'].sum():.3f} | {v[o].sum() / v.sum():.3f} | "
            f"{r['spend'][o].sum() / r['spend'].sum():.3f} | {spearmanr(v, r['spend']).statistic:.4f} |")


def errors(res):
    say("## Error analysis: confident mistakes, pooled over windows")
    for r in res[-2:]:
        p = final_p(r)
        y = r["y"]
        fp = (p > 0.85) & (y == 0)       # predicted churn, but bought
        fn = (p < 0.35) & (y == 1)       # predicted stay, but churned
        say(f"\n### {r['window']} (n={len(y)}, churn {y.mean():.3f})")
        say("| group | n | recency med | purchase days 365 med | tenure med | trailing spend med | age med |")
        say("|---|---|---|---|---|---|---|")
        for name, m in (("all", np.ones(len(y), bool)), ("confident churn, but bought (p>0.85, y=0)", fp),
                        ("confident stay, but churned (p<0.35, y=1)", fn),
                        ("correct churn (p>0.85, y=1)", (p > 0.85) & (y == 1)),
                        ("correct stay (p<0.35, y=0)", (p < 0.35) & (y == 0))):
            if m.sum() == 0:
                continue
            say(f"| {name} | {m.sum()} | {np.median(r['recency'][m]):.0f} | {np.median(r['nd365'][m]):.0f} | "
                f"{np.median(r['tenure'][m]):.0f} | {np.median(r['trail'][m]):.1f} | {np.nanmedian(r['age'][m]):.0f} |")
        # where AP is lost: churn rate by decile of p
        o = np.argsort(-p)
        dec = np.array_split(o, 10)
        say("\nChurn rate by decile of P(churn) (1 = highest): " +
            ", ".join(f"{y[d].mean():.2f}" for d in dec))


def compare(res, res_b, mode):
    """AP of tag A vs tag B by postal-code size (customers sharing the code, from the customer table)."""
    cust = cp._customers(mode)
    pcm = np.full(int(cust.cid.max()) + 1, -1, np.int64)
    pcm[cust.cid.values] = cust.postal_code.cat.codes.values
    size = np.bincount(pcm[pcm >= 0])
    top = np.argsort(-size)[:5]
    say("Largest postal codes (customers in table; churn and share of the last window's population):")
    r = res[-1]
    pr = pcm[r["ids"]]
    for c in top:
        m = pr == c
        say(f"- code #{c}: {size[c]} customers; {m.sum()} in population ({m.mean():.3%}), churn "
            f"{r['y'][m].mean() if m.any() else float('nan'):.3f}, median purchase days 365 "
            f"{np.median(r['nd365'][m]) if m.any() else float('nan'):.0f}")
    s_last = size[np.maximum(pr, 0)]
    m = (s_last > 50) & ~np.isin(pr, top[:1])
    say(f"- other codes with > 50 customers: {m.mean():.3%} of population, churn {r['y'][m].mean():.3f}")
    say("## Gain of B over A by postal-code size (pooled windows: mean AP per bucket)")
    say("| customers in postal code | share | churn | AP A | AP B | gain |\n|---|---|---|---|---|---|")
    buckets = [(1, 1), (2, 2), (3, 5), (6, 50), (51, 10 ** 9)]
    for lo, hi in buckets:
        sh, cr, a1, a2 = [], [], [], []
        for ra, rb in zip(res, res_b):
            s = size[np.maximum(pcm[ra["ids"]], 0)]
            m = (s >= lo) & (s <= hi)
            if m.sum() < 100:
                continue
            sh.append(m.mean()); cr.append(ra["y"][m].mean())
            a1.append(ap(ra["y"][m], final_p(ra)[m])); a2.append(ap(rb["y"][m], final_p(rb)[m]))
        if sh:
            say(f"| {lo}-{hi if hi < 10 ** 9 else '+'} | {np.mean(sh):.3f} | {np.mean(cr):.3f} | {np.mean(a1):.4f} | "
                f"{np.mean(a2):.4f} | {np.mean(a2) - np.mean(a1):+.4f} |")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what")
    a.add_argument("tag")
    a.add_argument("mode", nargs="?", default="full")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="")
    a.add_argument("--vs", default="")
    args = a.parse_args()
    res = load(args.tag, args.mode, args.seed)
    if args.what == "compare":
        compare(res, load(args.vs, args.mode, args.seed), args.mode)
        if args.out:
            open(args.out, "w").write("\n".join(OUT) + "\n")
        return
    whats = ["blend", "calib", "segments", "target", "errors"] if args.what == "all" else args.what.split(",")
    for w in whats:
        {"blend": blend, "calib": calib, "segments": segments, "target": target, "errors": errors,
         "value": value, "stack": stack, "mlp": mlp}[w](res)
        say()
    if args.out:
        open(args.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
