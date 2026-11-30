"""C136: rank by lost value directly. Today the list ranks by expected lost value = P(churn) x usual spend, the
churn classifier's probability times trailing-180-day spend (the usual 56-day spend is trail x 56/180). One model
on the lost value itself instead, on the churn model's own features and training cutoffs:
  tweedie_lost   LightGBM Tweedie (power 1.5) on lost = 1[no purchase in 56 days] x trail x 56/180
  tweedie_short  LightGBM Tweedie on the realised shortfall max(0, trail x 56/180 - spend in the 56 days)
                 (partial lapses count too)
  weighted_clf   the churn classifier refitted with each row weighted by its trailing spend, ranked by p x trail
                 (cost-sensitive: errors on big spenders cost more)
The product form is the zero-inflated decomposition of the first target: P(lost > 0) = P(churn) and, given churn,
lost = trail x 56/180 exactly, known at T. Against: the product form (the best model's dumps on H&M, C112's weekly
scores on the replica) and BG/NBD x spend. Scored on the case's definition of value at risk (churners' trailing
spend over the 56 days): the 5% list's reach at the six H&M test dates, and on the five replica samples at the 13
wave dates of the C112 year with the year's programme (cadence (a) + day-14 nudge, 35% returns). Keep rule: the
mean reach gain on the replica must be positive on every sample and beat the product form's own reach range
across the samples.

usage: direct.py hm <date>       (one H&M test date per call)
       direct.py replica <sample>
       direct.py report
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

DIR = os.path.join(HERE, ".cache", "direct")
VARIANTS = ["tweedie_lost", "tweedie_short", "weighted_clf"]
LABEL = {"product": "P(churn) × trailing spend (today)", "bg": "BG/NBD × trailing spend (C127)",
         "tweedie_lost": "one Tweedie model on lost value", "tweedie_short": "one Tweedie model on realised shortfall",
         "weighted_clf": "classifier weighted by spend, × spend"}


def fit_direct(ctx):
    """The churn model's training rows and features (as churn_train.fit_predict builds them), three models,
    predictions for ctx.test_ids."""
    import lightgbm as lgb
    import churn_train as ct
    rng = np.random.default_rng(ctx.seed)
    pstats = ct.prod_stats(ctx)
    Xs, ys, ss, trs, idl = [], [], [], [], []
    for t in ctx.train_cutoffs[-ct.N_TRAIN_CUTOFFS:]:
        ids = ctx.population(t)
        if len(ids) > ct.PER_CUTOFF:
            ids = np.sort(rng.choice(ids, ct.PER_CUTOFF, replace=False))
        names, X = ct.build(ctx.tx, t, ids, rng, ctx.articles, ctx.customers, pstats)
        c, s = ctx.labels(t, ids)
        Xs.append(X); ys.append(c); ss.append(s); idl.append(ids)
        trs.append(cp.trailing_spend(ctx.tx, t, ids).astype(np.float64))
    X = np.vstack(Xs); y = np.concatenate(ys).astype(np.float64); s = np.concatenate(ss).astype(np.float64)
    tr = np.concatenate(trs)
    del Xs
    ids_all = np.concatenate(idl).astype(np.int64)
    pc_tr, pc_te = ct.postal(ctx.customers, ids_all), ct.postal(ctx.customers, ctx.test_ids)
    pst = ct.postal_stats(ctx)
    cuts = ctx.train_cutoffs[-ct.N_TRAIN_CUTOFFS:]
    te_tr = np.concatenate([ct.postal_time_te(pst, t, a)[0] for t, a in zip(cuts, idl)])
    te_te = ct.postal_time_te(pst, ctx.T, ctx.test_ids)[0]
    del pst
    size = ct._CUST["pc_size"]
    ph = int(np.argmax(size))
    med = float(np.median(size[size > 0]))
    te_tr = np.where((pc_tr == ph) & np.isfinite(te_tr), 0.0, te_tr)
    te_te = np.where((pc_te == ph) & np.isfinite(te_te), 0.0, te_te)
    sz = lambda pc: np.where(pc == ph, med, np.where(pc >= 0, size[np.maximum(pc, 0)], np.nan))   # noqa: E731
    X = np.hstack([X, np.column_stack([te_tr, sz(pc_tr)]).astype(np.float32)])
    names = names + ["pc_churn_te", "pc_size"]
    base = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, num_threads=ctx.num_threads, seed=ctx.seed, verbose=-1,
                deterministic=True, force_row_wise=True)
    usual = tr * cp.HORIZON / cp.LOOKBACK
    targets = {"tweedie_lost": y * usual, "tweedie_short": np.maximum(usual - s, 0.0)}
    models = {}
    for k, tg in targets.items():
        m = lgb.train({**base, "objective": "tweedie", "tweedie_variance_power": 1.5},
                      lgb.Dataset(X, tg * 100, feature_name=names), num_boost_round=300)
        m.free_dataset()
        models[k] = m
    w = np.maximum(tr, 1e-3)
    m = lgb.train({**base, "objective": "binary", **ct.CLF_PARAMS},
                  lgb.Dataset(X, y, weight=w / w.mean(), feature_name=names), num_boost_round=ct.CLF_ROUNDS)
    m.free_dataset()
    models["weighted_clf"] = m
    del X
    _, Xt = ct.build(ctx.tx, ctx.T, ctx.test_ids, rng, ctx.articles, ctx.customers, pstats)
    Xt = np.hstack([Xt, np.column_stack([te_te, sz(pc_te)]).astype(np.float32)])
    trail_t = cp.trailing_spend(ctx.tx, ctx.T, ctx.test_ids).astype(np.float64)
    out = {k: models[k].predict(Xt) / 100 for k in targets}
    out["weighted_clf"] = models["weighted_clf"].predict(Xt) * trail_t * cp.HORIZON / cp.LOOKBACK
    out["weighted_clf_p"] = models["weighted_clf"].predict(Xt)
    return out


def reach(score, lost, share=0.05):
    top = np.argsort(-score, kind="mergesort")[:int(np.ceil(share * len(score)))]
    return float(lost[top].sum() / lost.sum())


def hm(d):
    import churn_train as ct
    ct.DUMP_TAG = ""
    os.makedirs(DIR, exist_ok=True)
    f = os.path.join(DIR, f"hm_{d}.json")
    if os.path.exists(f):
        return
    t0 = time.time()
    tx = cp._load("full")
    T = cp.day(d)
    ctx = cp.Ctx(tx, T, "full", cp._customers("full"), cp._articles())
    out = fit_direct(ctx)
    z = np.load(os.path.join(HERE, ".cache", "dumps", f"best_full_{d}_s0.npz"))
    assert np.array_equal(z["ids"], ctx.test_ids)
    y, _ = cp._outcome(tx, T, ctx.test_ids)
    trail = cp.trailing_spend(ctx.tx, T, ctx.test_ids).astype(np.float64)
    lost = y * trail
    sc = {"product": z["p_final"] * trail, "bg": z["p_bg"] * trail, **{k: out[k] for k in VARIANTS}}
    r = {k: {"reach5": reach(v, lost), "reach10": reach(v, lost, 0.10)} for k, v in sc.items()}
    r["weighted_clf"]["ap"] = cp.average_precision(y, out["weighted_clf_p"])
    r["product"]["ap"] = cp.average_precision(y, z["p_final"])
    json.dump({"date": d, "results": r, "seconds": time.time() - t0}, open(f, "w"), indent=1)
    print(f"  {d}: " + " ".join(f"{k} {v['reach5']:.4f}" for k, v in r.items()) + f" | {time.time() - t0:.0f}s",
          flush=True)


def replica(s):
    import annual as an
    import lifetime as lt
    import churn_train as ct
    ct.DUMP_TAG = ""
    W = an.load_weeks(s)
    tx = cp._load("full")
    cust, art = cp._customers("full"), cp._articles()
    os.makedirs(DIR, exist_ok=True)
    t0 = time.time()
    for w in W[::4]:
        T = w["T"]
        f = os.path.join(DIR, f"s{s}_{cp.date(T)}.npz")
        if os.path.exists(f):
            continue
        ctx = cp.Ctx(tx, T, "full", cust, art)
        assert np.array_equal(ctx.test_ids.astype(np.int64), w["ids"])
        out = fit_direct(ctx)
        S = lt.summary(ctx.tx, T)
        x, txr, T_, _ = lt.take(S, T, ctx.test_ids)
        rng = np.random.default_rng(0)
        seen = np.flatnonzero(S[0] > 0)
        fit_ids = np.sort(rng.choice(seen, min(150_000, len(seen)), replace=False))
        bg = lt.bg_pchurn(lt.bg_fit(*lt.take(S, T, fit_ids)[:3]), x, txr, T_)
        np.savez(f, bg=bg.astype(np.float32), **{k: out[k].astype(np.float32) for k in VARIANTS})
        lost = w["y"] * w["rate"]
        print(f"  s{s} {cp.date(T)}: reach5 product {reach(w['elv'], lost):.3f} " + " ".join(
            f"{k} {reach(out[k], lost):.3f}" for k in VARIANTS) + f" | {time.time() - t0:.0f}s", flush=True)


def replica_money(s):
    import annual as an
    W = an.load_weeks(s)
    nb = an.nudge_base(s)
    Wv = {k: [] for k in ["product", "bg", *VARIANTS]}
    rc = {k: [] for k in Wv}
    for w in W[::4]:
        z = np.load(os.path.join(DIR, f"s{s}_{cp.date(w['T'])}.npz"))
        sc = {"product": w["elv"], "bg": z["bg"].astype(np.float64) * w["rate"] * an.H,
              **{k: z[k].astype(np.float64) for k in VARIANTS}}
        lost = w["y"] * w["rate"]
        for k, v in sc.items():
            rc[k].append(reach(v, lost))
            Wv[k].append({**w, "elv": v})
    r = {}
    for k in Wv:
        L, _ = an.run_cadence(an.net_weeks(Wv[k]), 1, 0.05, 28)
        risk, _, _ = an.no_overlap(L)
        both = an.on_list(nb, L)
        nudge = float((~nb["buy"][~both]).sum() * nb["V56"] * (1 - an.RET))
        mg = 0.10 * an.MARGIN * (risk + nudge) * an.EUR
        r[k] = {"reach5": float(np.mean(rc[k])), "margin_10": mg, "share_net_10": mg / (nb["revenue"] * (1 - an.RET))}
    return r


def report(out_md=os.path.join(HERE, "analysis_direct.md")):
    out = []
    say = out.append
    ks = ["product", "bg", *VARIANTS]
    H = [json.load(open(os.path.join(DIR, f"hm_{d}.json"))) for d in cp.TEST_DATES
         if os.path.exists(os.path.join(DIR, f"hm_{d}.json"))]
    R = {}
    for s in range(5):
        if all(os.path.exists(os.path.join(DIR, f"s{s}_{d}.npz")) for d in
               [cp.date(T) for T in __import__("annual").dates()[::4]]):
            R[s] = replica_money(s)
    say("# C136: ranking by lost value directly")
    say("")
    say("One model on the lost value instead of P(churn) × trailing spend from the churn classifier, on the same "
        "features and training cutoffs. Value at risk as in the case: churners' trailing spend over the 56 days. The "
        "product form is already the zero-inflated decomposition of the first target (P(lost > 0) = P(churn); given "
        "churn the loss is trailing spend × 56/180, known at T).")
    say("")
    say(f"**Full H&M, {len(H)} test dates** (5% list's share of the value at risk; the 10% list in brackets):")
    say("")
    say("| ranking | " + " | ".join(h["date"] for h in H) + " | mean | vs today, dates up |")
    say("|---|" + "---|" * (len(H) + 2))
    summ = {"hm": {}, "replica": {}}
    for k in ks:
        v = np.array([h["results"][k]["reach5"] for h in H])
        v10 = np.array([h["results"][k]["reach10"] for h in H])
        b = np.array([h["results"]["product"]["reach5"] for h in H])
        say(f"| {LABEL[k]} | " + " | ".join(f"{x:.1%}" for x in v) + f" | {v.mean():.2%} ({v10.mean():.1%}) | "
            + ("" if k == "product" else f"{100 * (v - b).mean():+.2f} points, {int((v > b).sum())}/{len(H)}") + " |")
        summ["hm"][k] = {"reach5": float(v.mean()), "reach10": float(v10.mean()), "d_reach5": float((v - b).mean()),
                         "dates_up": int((v > b).sum())}
    say("")
    if R:
        ss = list(R)
        g = lambda k, f: np.array([R[s][k][f] for s in ss])   # noqa: E731
        rng_r = g("product", "reach5").max() - g("product", "reach5").min()
        say(f"**Villoid replica, {len(ss)} samples, the 13 wave dates of the C112 year** (cadence (a) + nudge, 35% "
            "returns):")
        say("")
        say("| ranking | 5% list reach | vs today, per sample | programme at 10% a year | vs today, per sample | kept |")
        say("|---|---|---|---|---|---|")
        for k in ks:
            dr = g(k, "reach5") - g("product", "reach5")
            dm = g(k, "margin_10") - g("product", "margin_10")
            keep = k in VARIANTS and dr.min() > 0 and dr.mean() > rng_r
            say(f"| {LABEL[k]} | {g(k, 'reach5').mean():.2%} | "
                + ("" if k == "product" else f"{100 * dr.mean():+.2f} ({100 * dr.min():+.2f} – {100 * dr.max():+.2f})")
                + f" | €{g(k, 'margin_10').mean() / 1e3:,.1f}k | "
                + ("" if k == "product" else f"€{dm.mean():+,.0f} (€{dm.min():+,.0f} – €{dm.max():+,.0f})")
                + f" | {'yes' if keep else ('baseline' if k == 'product' else 'no')} |")
            summ["replica"][k] = {"reach5": float(g(k, "reach5").mean()), "d_reach5": float(dr.mean()),
                                  "d_reach5_min": float(dr.min()), "d_reach5_max": float(dr.max()),
                                  "margin_10": float(g(k, "margin_10").mean()), "d_margin": float(dm.mean()),
                                  "d_margin_min": float(dm.min()), "d_margin_max": float(dm.max()), "kept": bool(keep)}
        say("")
        say(f"The product form's own reach range across the samples: {100 * rng_r:.2f} points.")
        summ["replica_reach_range"] = float(rng_r)
        say("")
        hr, rr = summ["hm"], summ["replica"]
        say(f"- **Not kept: one model on the lost value ranks worse than the product.** The Tweedie model on lost "
            f"value moves the 5% list's reach by {100 * hr['tweedie_lost']['d_reach5']:+.2f} points on H&M and "
            f"{100 * rr['tweedie_lost']['d_reach5']:+.2f} on the replica (every sample lower; "
            f"€{rr['tweedie_lost']['d_margin']:+,.0f} a year at 10%). Given churn, the loss is trailing spend × "
            "56/180, which is known at T; the product uses it exactly, while a single model has to relearn that "
            "scale through its trees, and the spread of spend, not churn, dominates its loss.")
        say(f"- **Realised shortfall is the wrong target for this list** ({100 * hr['tweedie_short']['d_reach5']:+.1f} "
            f"and {100 * rr['tweedie_short']['d_reach5']:+.1f} points): it also counts customers who buy a little "
            "less, which is mostly noise in a 56-day window and is not what a win-back message can recover.")
        say(f"- **Weighting the classifier by spend** comes closest ({100 * hr['weighted_clf']['d_reach5']:+.2f} on "
            f"H&M, {100 * rr['weighted_clf']['d_reach5']:+.2f} on the replica): heavy-tailed weights shrink the "
            "effective sample without telling the model anything new.")
        say("- **Keep the two-part form:** an unweighted P(churn) times the known trailing spend. It is also what "
            "BG/NBD × spend does (C127, C130), and why the list's money hardly depends on the churn model.")
        say("")
    json.dump(summ, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["hm", "replica", "report"])
    a.add_argument("arg", nargs="?", default="")
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "hm":
        hm(x.arg)
    elif x.cmd == "replica":
        replica(int(x.arg))
    else:
        report()


if __name__ == "__main__":
    main()
