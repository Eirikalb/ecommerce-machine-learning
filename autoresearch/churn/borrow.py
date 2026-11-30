"""C133: borrowing a big retailer's model. Does a churn model trained on a bigger, similar business help a small one?

Donor: full H&M (stores and online, 1.4M customers). At each of the 13 four-weekly wave dates T of the C112 year,
  donor     the full churn model (churn_train.fit_predict, the same configuration and training cutoffs) fitted on
            full H&M data before T; the booster is saved and applied as is to the replica's active base, with every
            feature computed from the replica's own purchase log (its own product and postal statistics), as a small
            retailer receiving the model would. Variants: raw; shifted by one logit constant so its mean equals the
            replica's churn rate at its latest training cutoff (the level the replica's own model was trained on);
            and a 50/50 logit blend with the replica's own model.
  bg_donor  BG/NBD fitted on full H&M before T (150k customers), its four parameters applied to the replica's
            customers, x trailing spend.
Against: the replica's own weekly-refitted full model (C112's scores) and BG/NBD fitted on the replica (C127/C130).
Scored on the five replica samples: PR-AUC of P(churn), the 5% list's share of the value at risk, the level error
(mean predicted against the realised churn rate), and the C112-year programme (cadence (a) + day-14 nudge, 35%
returns) through annual.py's helpers.

usage: borrow.py donor <i0> <i1>          fit the donor at wave dates i0..i1-1 (skips dates already saved)
       borrow.py apply [--samples ...]    score the replicas with the saved donors
       borrow.py report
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
import annual as an  # noqa: E402
import lifetime as lt  # noqa: E402

DIR = os.path.join(HERE, ".cache", "borrow")
WAVES = an.dates()[::4]
VARIANTS = ["own", "bg_own", "donor", "donor_level", "blend", "bg_donor"]
LABEL = {"own": "replica's own full model (C112)", "bg_own": "BG/NBD on the replica × spend (C127)",
         "donor": "H&M-trained model, as is", "donor_level": "H&M-trained model, level shifted to the replica",
         "blend": "50/50 blend: own + H&M-trained (level shifted)", "bg_donor": "BG/NBD fitted on H&M × spend"}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def shift_to(p, level):
    """One logit constant c so that mean(sigmoid(logit p + c)) = level (bisection)."""
    z = logit(p)
    lo, hi = -10.0, 10.0
    for _ in range(60):
        c = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + c)))).mean() < level:
            lo = c
        else:
            hi = c
    return 1 / (1 + np.exp(-(z + (lo + hi) / 2)))


def donor(i0, i1):
    import churn_train as ct
    cp.DATA = os.path.expanduser("~/.cache/hm")
    cp.CACHE = os.path.join(HERE, ".cache")
    ct.DUMP_TAG = ""
    os.makedirs(DIR, exist_ok=True)
    tx = cp._load("full")
    cust, art = cp._customers("full"), cp._articles()
    t_start = time.time()
    for i in range(i0, min(i1, len(WAVES))):
        T = WAVES[i]
        f = os.path.join(DIR, f"donor_{cp.date(T)}.json")
        if os.path.exists(f):
            continue
        t1 = time.time()
        ctx = cp.Ctx(tx, T, "full", cust, art)
        rng = np.random.default_rng(1)
        S = lt.summary(ctx.tx, T)
        seen = np.flatnonzero(S[0] > 0)
        fit_ids = np.sort(rng.choice(seen, min(150_000, len(seen)), replace=False))
        bg = lt.bg_fit(*lt.take(S, T, fit_ids)[:3])
        del S, seen, fit_ids
        n_active = len(ctx.test_ids)
        ctx.test_ids = np.sort(rng.choice(ctx.test_ids, 50_000, replace=False))   # a check sample of the donor
        out = ct.fit_predict(ctx)
        y, _ = cp._outcome(tx, T, ctx.test_ids)
        tl = ctx.train_cutoffs[-1]
        yl, _ = ctx.labels(tl, ctx.population(tl))
        ct.LAST["clf"].save_model(os.path.join(DIR, f"donor_{cp.date(T)}.lgb"))
        meta = {"T": cp.date(T), "names": ct.LAST["names"], "bg": [float(v) for v in bg],
                "donor_ap": float(cp.average_precision(y, out["p_churn"])), "donor_churn": float(y.mean()),
                "donor_mean_pred": float(np.mean(out["p_churn"])), "donor_level_train": float(yl.mean()),
                "donor_active": int(n_active), "train_cutoffs": [cp.date(t) for t in ctx.train_cutoffs[-4:]],
                "fit_s": time.time() - t1}
        json.dump(meta, open(f, "w"), indent=1)
        print(f"  donor {cp.date(T)}: AP {meta['donor_ap']:.4f} on 50k of {n_active:,}, churn {y.mean():.3f}, "
              f"bg {np.round(bg, 3).tolist()}, {time.time() - t1:.0f}s (total {time.time() - t_start:.0f}s)",
              flush=True)


def apply(samples):
    import lightgbm as lgb
    import churn_train as ct
    for s in samples:
        W = an.load_weeks(s)
        if W is None:
            continue
        tx = cp._load("full")
        cust, art = cp._customers("full"), cp._articles()
        t0 = time.time()
        for w in W[::4]:
            T = w["T"]
            fo = os.path.join(DIR, f"s{s}_{cp.date(T)}.npz")
            fm = os.path.join(DIR, f"donor_{cp.date(T)}.json")
            if os.path.exists(fo) or not os.path.exists(fm):
                continue
            meta = json.load(open(fm))
            clf = lgb.Booster(model_file=os.path.join(DIR, f"donor_{cp.date(T)}.lgb"))
            ctx = cp.Ctx(tx, T, "full", cust, art)
            ids = ctx.test_ids
            assert np.array_equal(ids.astype(np.int64), w["ids"]), "replica active base differs from C112's"
            rng = np.random.default_rng(0)
            pstats = ct.prod_stats(ctx)
            names, Xt = ct.build(ctx.tx, T, ids, rng, art, cust, pstats)
            te = ct.postal_time_te(ct.postal_stats(ctx), T, ids)[0]
            pc = ct.postal(cust, ids)
            size = ct._CUST["pc_size"]
            ph = int(np.argmax(size))
            med = float(np.median(size[size > 0]))
            te = np.where((pc == ph) & np.isfinite(te), 0.0, te)
            sz = np.where(pc == ph, med, np.where(pc >= 0, size[np.maximum(pc, 0)], np.nan))
            Xt = np.hstack([Xt, np.column_stack([te, sz]).astype(np.float32)])
            assert names + ["pc_churn_te", "pc_size"] == meta["names"], "feature names differ from the donor's"
            p_donor = clf.predict(Xt)
            tl = ctx.train_cutoffs[-1]
            yl, _ = ctx.labels(tl, ctx.population(tl))
            S = lt.summary(ctx.tx, T)
            x, txr, T_, _ = lt.take(S, T, ids)
            seen = np.flatnonzero(S[0] > 0)
            fit_ids = np.sort(rng.choice(seen, min(150_000, len(seen)), replace=False))
            bg_own = lt.bg_pchurn(lt.bg_fit(*lt.take(S, T, fit_ids)[:3]), x, txr, T_)
            bg_donor = lt.bg_pchurn(meta["bg"], x, txr, T_)
            np.savez(fo, p_donor=p_donor.astype(np.float32), bg_own=bg_own.astype(np.float32),
                     bg_donor=bg_donor.astype(np.float32), level=np.float64(yl.mean()))
            p_own = np.load(os.path.join(an.setup(s), f"{cp.date(T)}.npz"))["p"]
            print(f"  s{s} {cp.date(T)}: AP own {cp.average_precision(w['y'], p_own):.3f} donor "
                  f"{cp.average_precision(w['y'], p_donor):.3f}, bg own {cp.average_precision(w['y'], bg_own):.3f} "
                  f"donor {cp.average_precision(w['y'], bg_donor):.3f}; mean p donor {p_donor.mean():.3f} level "
                  f"{yl.mean():.3f} actual {w['y'].mean():.3f} | {time.time() - t0:.0f}s", flush=True)


def run(samples):
    res = {}
    for s in samples:
        W = an.load_weeks(s)
        if W is None:
            continue
        fs = [os.path.join(DIR, f"s{s}_{cp.date(w['T'])}.npz") for w in W[::4]]
        if not all(os.path.exists(f) for f in fs):
            print(f"s{s}: {sum(os.path.exists(f) for f in fs)} of {len(fs)} wave dates applied, skipped")
            continue
        nb = an.nudge_base(s)
        Wv = {v: [] for v in VARIANTS}
        m = {k: {v: [] for v in VARIANTS} for k in ("ap", "reach", "level_err", "mean_p")}
        for w, f in zip(W[::4], fs):
            z = np.load(f)
            z_own = np.load(os.path.join(an.setup(s), f"{cp.date(w['T'])}.npz"))["p"].astype(np.float64)
            p_lv = shift_to(z["p_donor"].astype(np.float64), float(z["level"]))
            P = {"own": z_own, "bg_own": z["bg_own"].astype(np.float64), "donor": z["p_donor"].astype(np.float64),
                 "donor_level": p_lv, "bg_donor": z["bg_donor"].astype(np.float64),
                 "blend": 1 / (1 + np.exp(-(0.5 * logit(z_own) + 0.5 * logit(p_lv))))}
            lost = w["y"] * w["rate"]
            k = int(np.ceil(0.05 * len(lost)))
            for v in VARIANTS:
                elv = P[v] * w["rate"] * an.H
                m["ap"][v].append(cp.average_precision(w["y"], P[v]))
                top = np.argsort(-elv, kind="mergesort")[:k]
                m["reach"][v].append(float(lost[top].sum() / lost.sum()))
                m["level_err"][v].append(float(P[v].mean() - w["y"].mean()))
                m["mean_p"][v].append(float(P[v].mean()))
                Wv[v].append({**w, "elv": elv})
        r = {}
        for v in VARIANTS:
            L, _ = an.run_cadence(an.net_weeks(Wv[v]), 1, 0.05, 28)
            risk, _, _ = an.no_overlap(L)
            both = an.on_list(nb, L)
            nudge = float((~nb["buy"][~both]).sum() * nb["V56"] * (1 - an.RET))
            r[v] = {"ap": float(np.mean(m["ap"][v])), "ap_dates": m["ap"][v], "reach5": float(np.mean(m["reach"][v])),
                    "level_mae": float(np.mean(np.abs(m["level_err"][v]))), "level_err": m["level_err"][v]}
            for wb in an.WINBACK:
                mg = wb * an.MARGIN * (risk + nudge) * an.EUR
                r[v][f"margin_{int(wb * 100)}"] = mg
                r[v][f"share_net_{int(wb * 100)}"] = mg / (nb["revenue"] * (1 - an.RET))
            print(f"s{s} {v:<12} AP {r[v]['ap']:.4f} reach5 {r[v]['reach5']:.4f} level MAE {r[v]['level_mae']:.3f} "
                  f"margin 10% EUR {r[v]['margin_10']:,.0f} ({r[v]['share_net_10']:.2%})", flush=True)
        res[str(s)] = r
        json.dump(r, open(os.path.join(DIR, f"result_s{s}.json"), "w"), indent=1)


def report(out_md=os.path.join(HERE, "analysis_borrow.md")):
    R = {s: json.load(open(os.path.join(DIR, f"result_s{s}.json"))) for s in "01234"
         if os.path.exists(os.path.join(DIR, f"result_s{s}.json"))}
    ss = list(R)
    D = [json.load(open(os.path.join(DIR, f"donor_{cp.date(T)}.json"))) for T in WAVES]
    g = lambda v, f: np.array([R[s][v][f] for s in ss])   # noqa: E731
    out = []
    say = out.append
    say("# C133: borrowing a big retailer's model")
    say("")
    say(f"The full churn model and BG/NBD fitted on full H&M (stores and online, {np.mean([d['donor_active'] for d in D]) / 1e3:,.0f}k "
        "active customers a date) at each of the 13 four-weekly wave dates of the C112 year, then applied as is to "
        f"the Villoid replica ({len(ss)} samples, online only, about 10k active customers a date), every feature "
        "computed from the replica's own purchase log. Level shift: one logit constant so the mean prediction equals "
        "the replica's churn rate at its latest training cutoff. Money: the C112-year programme (cadence (a) + day-14 "
        "nudge, 35% returns).")
    say("")
    say("| model | PR-AUC | 5% list reach | level error (points) | programme at 10% a year | share of net revenue | "
        "vs own model at 10%, mean (per sample) |")
    say("|---|---|---|---|---|---|---|")
    base = g("own", "margin_10")
    summ = {}
    for v in VARIANTS:
        d = g(v, "margin_10") - base
        say(f"| {LABEL[v]} | {g(v, 'ap').mean():.3f} | {g(v, 'reach5').mean():.1%} | {100 * g(v, 'level_mae').mean():.1f} | "
            f"€{g(v, 'margin_10').mean() / 1e3:,.1f}k | {g(v, 'share_net_10').mean():.2%} | "
            + ("" if v == "own" else f"€{d.mean():+,.0f} (€{d.min():+,.0f} – €{d.max():+,.0f})") + " |")
        summ[v] = {"ap": float(g(v, "ap").mean()), "ap_min": float(g(v, "ap").min()), "ap_max": float(g(v, "ap").max()),
                   "reach5": float(g(v, "reach5").mean()), "level_mae": float(g(v, "level_mae").mean()),
                   "margin_10": float(g(v, "margin_10").mean()), "share_net_10": float(g(v, "share_net_10").mean()),
                   "diff10": float(d.mean()), "diff10_min": float(d.min()), "diff10_max": float(d.max())}
    say("")
    dap = {v: g(v, "ap") - g("own", "ap") for v in VARIANTS}
    say("PR-AUC against the replica's own model, per sample: " + "; ".join(
        f"{LABEL[v]} {dap[v].mean():+.4f} ({dap[v].min():+.4f} – {dap[v].max():+.4f})" for v in VARIANTS if v != "own")
        + ".")
    say("")
    say(f"The donor on its own customers (a 50k check sample a date): PR-AUC {np.mean([d['donor_ap'] for d in D]):.3f}, "
        f"churn {np.mean([d['donor_churn'] for d in D]):.1%}. BG/NBD parameters (r, α, a, b) on H&M at the first and "
        f"last date: {np.round(D[0]['bg'], 2).tolist()}, {np.round(D[-1]['bg'], 2).tolist()}.")
    say("")
    own_ap, own_mg = g("own", "ap"), g("own", "margin_10")
    dd = g("donor", "margin_10") - own_mg
    say(f"- **A model trained on the big retailer ranks the small one's customers better.** PR-AUC "
        f"{summ['donor']['ap']:.3f} against {summ['own']['ap']:.3f} ({dap['donor'].mean():+.4f}, higher on every "
        f"sample and more than the own model's spread across samples, {own_ap.max() - own_ap.min():.4f}); the 5% "
        f"list reaches {summ['donor']['reach5']:.1%} of the value at risk against {summ['own']['reach5']:.1%}; the level "
        f"misses by {100 * summ['donor']['level_mae']:.1f} points against {100 * summ['own']['level_mae']:.1f} "
        f"({100 * summ['donor_level']['level_mae']:.1f} after the shift). About 14 times more training rows (up to 600k "
        "a date against about 40k) outweigh the mismatch: stores in the training data, and product and postal "
        "statistics that on the replica rest on few customers.")
    say(f"- **The money barely moves:** €{dd.mean():+,.0f} a year at 10% ({dd.mean() / own_mg.mean():+.1%}), higher on "
        f"{int((dd > 0).sum())} of {len(dd)} samples but inside the own model's range across samples "
        f"(€{own_mg.max() - own_mg.min():,.0f}). As in C127 and C130, the list's money is set by trailing spend; the "
        "blend adds nothing over the borrowed model alone.")
    say(f"- **BG/NBD does not transfer:** H&M's parameters, fitted on store and online customers, rank the online "
        f"replica worse ({summ['bg_donor']['ap']:.3f} against {summ['bg_own']['ap']:.3f}) and miss the level by "
        f"{100 * summ['bg_donor']['level_mae']:.1f} points. Its four numbers describe how often H&M's customers buy, "
        "which is not how often an online shop's do.")
    say("- **An upper bound.** The donor is the same retailer: the same assortment, prices and country, and its "
        "training data includes the replica customers' own past purchases (never their test windows). A real bigger "
        "business's model would fit less well. For Villoid: a model from a bigger, similar business is worth taking "
        "for ranking if one is on offer, with the level reset to its own churn rate; it does not change the case's "
        "money, and BG/NBD × trailing spend stays enough to start.")
    say("")
    json.dump({"variants": summ, "d_ap": {v: [float(dap[v].mean()), float(dap[v].min()), float(dap[v].max())]
                                          for v in VARIANTS},
               "donor_ap": float(np.mean([d["donor_ap"] for d in D])),
               "donor_active": float(np.mean([d["donor_active"] for d in D]))},
              open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["donor", "apply", "run", "report"])
    a.add_argument("i0", nargs="?", type=int, default=0)
    a.add_argument("i1", nargs="?", type=int, default=13)
    a.add_argument("--samples", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "donor":
        donor(x.i0, x.i1)
    elif x.cmd == "apply":
        apply(x.samples)
    elif x.cmd == "run":
        run(x.samples)
    else:
        report()


if __name__ == "__main__":
    main()
