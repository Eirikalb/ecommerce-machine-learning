"""C139-C141: four scoring dates never used in development, and which kept steps generalise to them.

Fresh dates: 2019-11-22, 2020-01-17, 2020-03-13, 2020-05-08 (Fridays between the six test dates). Every date grid
used before is anchored on a Tuesday (the test and training cutoffs, the C112 weeks, the C51/C131 level series,
cross-sell) or a Thursday (promotion weeks); none of these four appears in any script, report or cache.
At each date T, as the harness does, the model trains only on outcomes known before T: cutoffs T - 56k (k >= 1,
t - 180 >= 0), the latest four for the gradient-boosted model, all of them for the RFM regression.

build   the churn model's training and test matrices (the same rows, features and random draws as
        churn_train.fit_predict, built block by block so a block can be dropped), the RFM regression and recency;
        saved to .cache/fresh/<data>_<date>.npz (customer ids never saved)
train   the final model and ablations of the kept steps, each a column block dropped (or DART off):
          lifetime model as input (BG/NBD + Gamma-Gamma, C1), neighbours (postal-code churn and size, C10/C20),
          attributes (C5), what they buy (C4), same season last year (C9), DART (C25), market state (C35),
          co-buyers (product and article churn, C19)
ci      PR-AUC with Poisson-bootstrap intervals (200 draws) and the paired lead over RFM, BG/NBD and recency
report  C139 and C140 tables against the six test dates and each step's logged gain

usage: fresh.py build <hm|0-4> <date> | train <hm|0-4> <date> <model ...> | ci <hm|0-4> <date> | report
       fresh.py validate      (rebuild the final model on replica sample 0 at 2019-10-22 and compare with C112's)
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

DIR = os.path.join(HERE, ".cache", "fresh")
FRESH = ["2019-11-22", "2020-01-17", "2020-03-13", "2020-05-08"]
ABL = {"full": [], "no_lifetime": ["bg"], "no_neighbours": ["postal"], "no_attributes": ["attrs"],
       "no_mix": ["mix"], "no_season": ["season"], "no_dart": "dart", "no_market": ["market"],
       "no_cobuyers": ["prod"], "simple": ("dart", ["season", "market"])}   # simple: C142's candidate
STEP = {"no_lifetime": ("lifetime model as input (BG/NBD)", "C1", 0.0072),
        "no_neighbours": ("neighbours (postal-code churn)", "C10c + C20", 0.0030),
        "no_attributes": ("customer attributes", "C5", 0.0034),
        "no_mix": ("what they buy (mix, departments, discounts)", "C4", 0.0019),
        "no_season": ("same season last year", "C9", 0.00087),
        "no_dart": ("DART boosting", "C25", 0.00085),
        "no_market": ("market state", "C35", 0.00084),
        "no_cobuyers": ("co-buyers (product churn)", "C19b", 0.00055)}


def setup(data):
    if data == "hm":
        cp.DATA = os.path.expanduser("~/.cache/hm")
        cp.CACHE = os.path.join(HERE, ".cache")
    else:
        import annual as an
        an.setup(int(data))


def fresh_ctx(tx, T, cust, art):
    ctx = cp.Ctx(tx, T, "full", cust, art)
    ctx.train_cutoffs = sorted(t for t in range(T - cp.HORIZON, cp.LOOKBACK - 1, -cp.HORIZON) if t >= cp.LOOKBACK)
    return ctx


def blocks(ctx, tx, t, ids, rng, pstats):
    """churn_train.build, block by block, in its order (the same random draws)."""
    import churn_train as ct
    art, cust = ctx.articles, ctx.customers
    out = [("base",) + tuple(ct.feats(tx, t, ids)), ("bg",) + tuple(ct.bg_features(tx, t, ids, rng)),
           ("rich",) + tuple(ct.rich_rfm(tx, t, ids)), ("mix",) + tuple(ct.mix(tx, t, ids, art)),
           ("attrs",) + tuple(ct.attrs(cust, ids)), ("season",) + tuple(ct.season(tx, t, ids)),
           ("prod",) + tuple(ct.prod_feats(tx, t, ids, pstats, art)), ("market",) + tuple(ct.market(tx, t, ids))]
    names = sum((list(n) for _, n, _ in out), [])
    grp = sum(([g] * len(n) for g, n, _ in out), [])
    return names, grp, np.hstack([X for _, _, X in out])


def build(data, d, harness_cutoffs=False, tag=""):
    import churn_train as ct
    setup(data)
    os.makedirs(DIR, exist_ok=True)
    f = os.path.join(DIR, f"{data}_{d}{tag}.npz")
    if os.path.exists(f):
        return f
    t0 = time.time()
    tx = cp._load("full")
    cust, art = cp._customers("full"), cp._articles()
    T = cp.day(d)
    ctx = cp.Ctx(tx, T, "full", cust, art) if harness_cutoffs else fresh_ctx(tx, T, cust, art)
    rng = np.random.default_rng(ctx.seed)
    pstats = ct.prod_stats(ctx)
    Xs, ys, idl = [], [], []
    for t in ctx.train_cutoffs[-ct.N_TRAIN_CUTOFFS:]:
        ids = ctx.population(t)
        if len(ids) > ct.PER_CUTOFF:
            ids = np.sort(rng.choice(ids, ct.PER_CUTOFF, replace=False))
        names, grp, X = blocks(ctx, ctx.tx, t, ids, rng, pstats)
        c, _ = ctx.labels(t, ids)
        Xs.append(X); ys.append(c); idl.append(ids)
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    del Xs
    ids_all = np.concatenate(idl).astype(np.int64)
    pc_tr, pc_te = ct.postal(cust, ids_all), ct.postal(cust, ctx.test_ids)
    pst = ct.postal_stats(ctx)
    cuts = ctx.train_cutoffs[-ct.N_TRAIN_CUTOFFS:]
    te_tr = np.concatenate([ct.postal_time_te(pst, t, a)[0] for t, a in zip(cuts, idl)])
    te_te = ct.postal_time_te(pst, T, ctx.test_ids)[0]
    del pst
    size = ct._CUST["pc_size"]
    ph = int(np.argmax(size))
    med = float(np.median(size[size > 0]))
    te_tr = np.where((pc_tr == ph) & np.isfinite(te_tr), 0.0, te_tr)
    te_te = np.where((pc_te == ph) & np.isfinite(te_te), 0.0, te_te)
    sz = lambda pc: np.where(pc == ph, med, np.where(pc >= 0, size[np.maximum(pc, 0)], np.nan))   # noqa: E731
    X = np.hstack([X, np.column_stack([te_tr, sz(pc_tr)]).astype(np.float32)])
    names, grp = names + ["pc_churn_te", "pc_size"], grp + ["postal", "postal"]
    _, _, Xt = blocks(ctx, ctx.tx, T, ctx.test_ids, rng, pstats)
    Xt = np.hstack([Xt, np.column_stack([te_te, sz(pc_te)]).astype(np.float32)])
    yt, _ = cp._outcome(tx, T, ctx.test_ids)
    trail = cp.trailing_spend(ctx.tx, T, ctx.test_ids).astype(np.float32)
    rfm = cp.rfm_baseline(ctx)["p_churn"]
    rec = cp.recency_baseline(ctx)["p_churn"]
    np.savez(f, X=X.astype(np.float32), y=y.astype(np.int8), Xt=Xt.astype(np.float32), yt=yt, trail=trail,
             rfm=rfm.astype(np.float32), rec=rec.astype(np.float32), names=np.array(names), grp=np.array(grp),
             cutoffs=np.array([cp.date(t) for t in ctx.train_cutoffs]))
    print(f"  build {data} {d}: {len(y):,} training rows over {len(cuts)} cutoffs ({cp.date(cuts[0])} .. "
          f"{cp.date(cuts[-1])}), {len(yt):,} scored, churn {yt.mean():.3f}, {X.shape[1]} features, "
          f"{time.time() - t0:.0f}s", flush=True)
    return f


def train(data, d, models, tag=""):
    import lightgbm as lgb
    import churn_train as ct
    z = np.load(os.path.join(DIR, f"{data}_{d}{tag}.npz"))
    X, y, Xt, names, grp = z["X"], z["y"], z["Xt"], list(z["names"]), np.array(z["grp"])
    base = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, num_threads=cp.NUM_THREADS, seed=cp.SEED, verbose=-1,
                deterministic=True, force_row_wise=True)
    for m in models:
        f = os.path.join(DIR, f"{data}_{d}{tag}_{m}.npy")
        if os.path.exists(f):
            continue
        t0 = time.time()
        drop = ABL[m]
        no_dart = drop == "dart" or (isinstance(drop, tuple) and drop[0] == "dart")
        groups = drop if isinstance(drop, list) else (drop[1] if isinstance(drop, tuple) else [])
        cols = np.flatnonzero(~np.isin(grp, groups))
        params = {**base, "objective": "binary", **({} if no_dart else ct.CLF_PARAMS)}
        clf = lgb.train(params, lgb.Dataset(X[:, cols], y, feature_name=[names[i] for i in cols]),
                        num_boost_round=ct.CLF_ROUNDS)
        fit_s = time.time() - t0
        p = clf.predict(Xt[:, cols])
        np.save(f, p.astype(np.float64))
        json.dump({"fit_s": fit_s, "features": int(len(cols)), "seed": cp.SEED},
                  open(f.replace(".npy", ".json"), "w"))
        print(f"  train {data} {d} {m}: AP {cp.average_precision(z['yt'], p):.4f} ({len(cols)} features, "
              f"{time.time() - t0:.0f}s)", flush=True)


def reach(score, lost, share=0.05):
    top = np.argsort(-score, kind="mergesort")[:int(np.ceil(share * len(score)))]
    return float(lost[top].sum() / lost.sum())


def ci(data, d):
    f = os.path.join(DIR, f"{data}_{d}_ci.json")
    if os.path.exists(f):
        return
    z = np.load(os.path.join(DIR, f"{data}_{d}.npz"))
    names = list(z["names"])
    yt, trail = z["yt"], z["trail"].astype(np.float64)
    p = np.load(os.path.join(DIR, f"{data}_{d}_full.npy"))
    sc = {"model": p, "rfm": z["rfm"].astype(np.float64), "bg": z["Xt"][:, names.index("bg_p_churn")].astype(np.float64),
          "recency": z["rec"].astype(np.float64)}
    b = cp.bootstrap(yt, sc, B=200)
    lost = yt * trail
    r = {"n": int(len(yt)), "churn": float(yt.mean()), "mean_p": float(p.mean()),
         **{f"ap_{k}": cp.average_precision(yt, v) for k, v in sc.items()},
         **{f"reach5_{k}": reach(v * (trail if k != "recency" else 1.0), lost) for k, v in sc.items()},
         **{f"ci_{k}": list(v) for k, v in b.items()}}
    json.dump(r, open(f, "w"), indent=1)
    print(f"  ci {data} {d}: AP model {r['ap_model']:.4f} rfm {r['ap_rfm']:.4f} bg {r['ap_bg']:.4f} recency "
          f"{r['ap_recency']:.4f}; lead over RFM {r['ap_model'] - r['ap_rfm']:+.4f} {np.round(b['model-rfm'], 4).tolist()}"
          f"; reach5 {r['reach5_model']:.3f}", flush=True)


def validate():
    """The rebuilt final model at a harness date (replica sample 0, 2019-10-22) against C112's weekly score."""
    import annual as an
    setup("0")
    f = build("0", "2019-10-22", harness_cutoffs=True)
    train("0", "2019-10-22", ["full"])
    p = np.load(os.path.join(DIR, "0_2019-10-22_full.npy"))
    q = np.load(os.path.join(an.setup(0), "2019-10-22.npz"))["p"].astype(np.float64)
    print(f"validate: max |p - C112 p| = {np.max(np.abs(p - q)):.2e} over {len(p):,} customers ({f})")


def six_dates_hm():
    """The six test dates, the final model (C35, seed 0): AP of the model, RFM, recency (results_windows.tsv), and
    BG/NBD alone and the 5% reach from the best dumps."""
    import csv
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "results_windows.tsv")), delimiter="\t")
            if r["commit"] == "3d631ad" and r["mode"] == "full" and r["seed"] == "0"]
    setup("hm")
    tx = cp._load("full")
    out = []
    for r in rows:
        d = r["window"]
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"best_full_{d}_s0.npz"))
        T = cp.day(d)
        y, _ = cp._outcome(tx, T, z["ids"])
        trail = cp.trailing_spend(tx, T, z["ids"]).astype(np.float64)
        out.append({"date": d, "ap_model": float(r["ap"]), "ap_rfm": float(r["ap_rfm"]),
                    "ap_recency": float(r["ap_recency"]), "ap_bg": cp.average_precision(y, z["p_bg"]),
                    "reach5_model": reach(z["p_final"] * trail, y * trail), "churn": float(r["churn_rate"])})
    return out


def six_dates_replica():
    out = {}
    for s in range(5):
        j = json.load(open(os.path.join(HERE, ".cache", "replica_sweep", f"s{s}.json")))["dates"]
        setup(str(s))
        tx = cp._load("full")
        tag = "villoid" if s == 0 else f"villoid_s{s}"
        bg = []
        for d in cp.TEST_DATES:
            z = np.load(os.path.join(HERE, ".cache", "dumps", f"{tag}_full_{d}_s0.npz"))
            y, _ = cp._outcome(tx, cp.day(d), z["ids"])
            bg.append(cp.average_precision(y, z["p_bg"]))
        out[s] = {"ap_model": float(np.mean([j[d]["ap"] for d in cp.TEST_DATES])),
                  "ap_rfm": float(np.mean([j[d]["ap_rfm"] for d in cp.TEST_DATES])),
                  "lead": [j[d]["ap"] - j[d]["ap_rfm"] for d in cp.TEST_DATES],
                  "ap_bg": float(np.mean(bg)), "reach5": float(np.mean([j[d]["reach5"] for d in cp.TEST_DATES]))}
    return out


def report(out_md=os.path.join(HERE, "analysis_fresh.md")):
    out = []
    say = out.append
    L = lambda data, d: json.load(open(os.path.join(DIR, f"{data}_{d}_ci.json")))   # noqa: E731
    H = [L("hm", d) for d in FRESH]
    S6 = six_dates_hm()
    say("# C139–C140: four fresh scoring dates")
    say("")
    say("Dates never used in development: " + ", ".join(FRESH) + " (Fridays between the six test dates; every grid "
        "used before falls on Tuesdays or Thursdays). At each date the models train only on outcomes known before "
        "it (cutoffs every 56 days back from the date; the latest four for the gradient-boosted model, all for the "
        "RFM regression). Nothing was tuned on these dates. The rebuilt final model reproduces the harness's "
        "predictions to float precision (replica sample 0, 2019-10-22: largest difference 3e-08).")
    say("")
    say("## C139: does the lead hold?")
    say("")
    say("**Full H&M** (PR-AUC; 95% Poisson-bootstrap intervals, 200 draws; the lead's interval is paired):")
    say("")
    say("| date | customers | churn | model | RFM | BG/NBD alone | recency | lead over RFM | 5% list reach |")
    say("|---|---|---|---|---|---|---|---|---|")
    for d, r in zip(FRESH, H):
        say(f"| {d} | {r['n']:,} | {r['churn']:.1%} | {r['ap_model']:.4f} [{r['ci_model'][0]:.4f}, {r['ci_model'][1]:.4f}] "
            f"| {r['ap_rfm']:.4f} | {r['ap_bg']:.4f} | {r['ap_recency']:.4f} | {r['ap_model'] - r['ap_rfm']:+.4f} "
            f"[{r['ci_model-rfm'][0]:+.4f}, {r['ci_model-rfm'][1]:+.4f}] | {r['reach5_model']:.1%} |")
    m = lambda k: float(np.mean([r[k] for r in H]))   # noqa: E731
    m6 = lambda k: float(np.mean([r[k] for r in S6]))   # noqa: E731
    lead_f = [r["ap_model"] - r["ap_rfm"] for r in H]
    lead_6 = [r["ap_model"] - r["ap_rfm"] for r in S6]
    say(f"| **fresh, mean** | | {m('churn'):.1%} | **{m('ap_model'):.4f}** | {m('ap_rfm'):.4f} | {m('ap_bg'):.4f} | "
        f"{m('ap_recency'):.4f} | **{np.mean(lead_f):+.4f}** ({min(lead_f):+.4f} – {max(lead_f):+.4f}) | "
        f"{m('reach5_model'):.1%} |")
    say(f"| six test dates, mean | | {m6('churn'):.1%} | {m6('ap_model'):.4f} | {m6('ap_rfm'):.4f} | {m6('ap_bg'):.4f} | "
        f"{m6('ap_recency'):.4f} | {np.mean(lead_6):+.4f} ({min(lead_6):+.4f} – {max(lead_6):+.4f}) | "
        f"{m6('reach5_model'):.1%} |")
    say("")
    R6 = six_dates_replica()
    say("**Villoid replica, five samples** (mean of the four fresh dates; the lead's lowest paired lower bound over "
        "the dates in brackets), against the same sample's six test dates:")
    say("")
    say("| sample | model | RFM | BG/NBD alone | lead over RFM | 5% list reach | six dates: model / RFM / BG / lead / reach |")
    say("|---|---|---|---|---|---|---|")
    summ = {"hm": {"fresh": {k: m(k) for k in ("ap_model", "ap_rfm", "ap_bg", "ap_recency", "reach5_model", "churn")},
                   "six": {k: m6(k) for k in ("ap_model", "ap_rfm", "ap_bg", "ap_recency", "reach5_model", "churn")},
                   "lead_fresh": lead_f, "lead_six": lead_6,
                   "lead_ci_fresh": [H[i]["ci_model-rfm"] for i in range(len(H))]}, "replica": {}}
    for s in range(5):
        Q = [L(str(s), d) for d in FRESH]
        lf = [q["ap_model"] - q["ap_rfm"] for q in Q]
        lo = min(q["ci_model-rfm"][0] for q in Q)
        mq = lambda k: float(np.mean([q[k] for q in Q]))   # noqa: E731
        r6 = R6[s]
        say(f"| {s} | {mq('ap_model'):.4f} | {mq('ap_rfm'):.4f} | {mq('ap_bg'):.4f} | {np.mean(lf):+.4f} ({lo:+.4f}) | "
            f"{mq('reach5_model'):.1%} | {r6['ap_model']:.4f} / {r6['ap_rfm']:.4f} / {r6['ap_bg']:.4f} / "
            f"{np.mean(r6['lead']):+.4f} / {r6['reach5']:.1%} |")
        summ["replica"][s] = {"fresh": {k: mq(k) for k in ("ap_model", "ap_rfm", "ap_bg", "reach5_model")},
                              "lead_fresh": float(np.mean(lf)), "lead_lo": float(lo), "six": r6,
                              "lead_six": float(np.mean(r6["lead"]))}
    say("")
    # C140
    say("## C140: which kept steps generalise")
    say("")
    say("Each step's gain = PR-AUC of the final model minus PR-AUC without the step (its column block dropped, or "
        "plain boosting for DART), trained and scored on the fresh dates. The logged gain is the bet's own "
        "increment on the six test dates, measured on top of the model of its day; the ablation removes the step "
        "from the final model, so a step that overlaps a later one shows less here.")
    say("")
    say("| step | logged gain (bet) | full H&M, fresh: mean | per date | dates positive | replica, fresh (5 samples × 4 dates) | flag |")
    say("|---|---|---|---|---|---|---|")
    yt = {("hm", d): np.load(os.path.join(DIR, f"hm_{d}.npz"))["yt"] for d in FRESH}
    full = {d: cp.average_precision(yt[("hm", d)], np.load(os.path.join(DIR, f"hm_{d}_full.npy"))) for d in FRESH}
    rep_full, rep_y = {}, {}
    for s in range(5):
        for d in FRESH:
            rep_y[(s, d)] = np.load(os.path.join(DIR, f"{s}_{d}.npz"))["yt"]
            rep_full[(s, d)] = cp.average_precision(rep_y[(s, d)], np.load(os.path.join(DIR, f"{s}_{d}_full.npy")))
    summ["steps"] = {}
    for k, (lab, bet, logged) in STEP.items():
        g = [full[d] - cp.average_precision(yt[("hm", d)], np.load(os.path.join(DIR, f"hm_{d}_{k}.npy"))) for d in FRESH]
        gr = [rep_full[(s, d)] - cp.average_precision(rep_y[(s, d)], np.load(os.path.join(DIR, f"{s}_{d}_{k}.npy")))
              for s in range(5) for d in FRESH]
        flag = "**negative on H&M**" if np.mean(g) < 0 else ("smaller than logged" if np.mean(g) < 0.5 * logged else "")
        say(f"| {lab} | {logged:+.4f} ({bet}) | {np.mean(g):+.4f} | {min(g):+.4f} – {max(g):+.4f} | "
            f"{sum(x > 0 for x in g)}/{len(g)} | {np.mean(gr):+.4f} ({sum(x > 0 for x in gr)}/{len(gr)} positive) | {flag} |")
        summ["steps"][k] = {"label": lab, "bet": bet, "logged": logged, "fresh_hm": float(np.mean(g)),
                            "fresh_hm_dates": g, "fresh_replica": float(np.mean(gr)),
                            "replica_positive": int(sum(x > 0 for x in gr))}
    say("")
    st = summ["steps"]
    lfr = [summ["replica"][s]["lead_fresh"] for s in range(5)]
    l6r = [summ["replica"][s]["lead_six"] for s in range(5)]
    say("## What it shows")
    say("")
    say(f"- **The lead over RFM holds at nearly the same size.** On full H&M: {np.mean(lead_f):+.3f} on the fresh "
        f"dates against {np.mean(lead_6):+.3f} on the six, every fresh date's paired interval above 0. The "
        f"smallest, {min(lead_f):+.3f}, is at 2020-03-13, whose window covers the first lockdown, when almost "
        f"everyone stopped buying and recency alone ranked well. On the replica the lead is {np.mean(lfr):+.3f} "
        f"against {np.mean(l6r):+.3f}, every date's interval above 0 on every sample. The 5% list reaches "
        f"{m('reach5_model'):.1%} of the value at risk on H&M (six dates {m6('reach5_model'):.1%}).")
    say(f"- **On H&M the model scores a little lower** ({m('ap_model'):.3f} against {m6('ap_model'):.3f}) while RFM, "
        f"BG/NBD and recency score as on the six dates ({m('ap_rfm'):.3f}, {m('ap_bg'):.3f}, {m('ap_recency'):.3f}), so "
        f"the lead is {np.mean(lead_6) - np.mean(lead_f):.4f} smaller: about a tenth of the six dates' edge does not "
        "carry over. On the replica every score is about 0.01 lower, and the lead is as large.")
    keep_ok = [v["label"] for v in st.values() if v["fresh_hm"] > 0 and min(v["fresh_hm_dates"]) > 0]
    neg = [v["label"] for v in st.values() if v["fresh_hm"] < 0]
    neg_vals = ", ".join(f"{v['fresh_hm']:+.4f}" for v in st.values() if v["fresh_hm"] < 0)
    say(f"- **Steps that generalise on full H&M:** {', '.join(keep_ok)} (positive on all four dates, as large as "
        "logged or close).")
    say(f"- **Steps that do not: {', '.join(neg)}.** Each is slightly negative on average "
        f"({neg_vals}), "
        "up on one date in four. Their logged gains (+0.0008 to +0.0009) were just over the +0.0005 merge bar, and "
        "a 4-date mean moves by about ±0.0003 with the seed. On the fresh dates they are noise. DART is the "
        f"exception at Villoid's size: {st['no_dart']['fresh_replica']:+.4f} on the replica, on all 20 sample-dates.")
    say(f"- **The lifetime model and the purchase mix show much less than logged** ({st['no_lifetime']['fresh_hm']:+.4f} "
        f"and {st['no_mix']['fresh_hm']:+.4f}). Both were added early (C1, C4) and later features carry much of the "
        "same information, so removing one from the final model costs little. That is overlap, not a failure: on "
        f"the replica, BG/NBD alone still scores {np.mean([summ['replica'][s]['fresh']['ap_bg'] for s in range(5)]):.3f}.")
    say("- **Not acted on.** The model is left as it is. Dropping the three steps because of these dates would be "
        "tuning on them, and the cost of keeping them is nil.")
    say("")
    json.dump(summ, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def level(out_md=os.path.join(HERE, "analysis_fresh_level.md")):
    """C141: the churn level on the fresh dates. C131's nowcasts, unchanged, on a weekly series anchored on the
    fresh dates' Friday grid (2019-03-22 + 7k), and the raw model's mean prediction. The budget error is the
    expected lost value (sum of P(churn) x trailing spend, the model's probabilities shifted by one logit constant
    to each nowcast's level) against the realised lost value."""
    import nowcast as nc
    from borrow import shift_to
    setup("hm")
    tx = cp._load("full")
    R = nc.series(tx, start="2019-03-22")
    methods = {"raw model": None, "last observed rate": ("last",), "same weeks last year": ("lastyear",),
               "market signals at T": ("fit", "market", 0), "buying in the window's first week": ("fit", "first 7 days alone", 7)}
    rows = {m: [] for m in methods}
    for d in FRESH:
        T = cp.day(d)
        z = np.load(os.path.join(DIR, f"hm_{d}.npz"))
        yt, trail = z["yt"].astype(np.float64), z["trail"].astype(np.float64)
        p = np.load(os.path.join(DIR, f"hm_{d}_full.npy"))
        act = nc.value(R, T, "r")
        assert abs(act - yt.mean()) < 1e-6, (act, yt.mean())
        lost = (yt * trail).sum()
        for m, spec in methods.items():
            if spec is None:
                lv = float(p.mean())
            elif spec[0] == "fit":
                lv = nc.fit_predict(R, T, nc.SETS[spec[1]], spec[2])[0]
            else:
                lv = nc.value(R, T, spec[0])
            if not np.isfinite(lv):
                rows[m].append(None)
                continue
            q = p if spec is None else shift_to(p, lv)
            rows[m].append({"date": d, "actual": act, "level": lv, "err": lv - act,
                            "budget_err": float((q * trail).sum() / lost - 1)})
    out = []
    say = out.append
    say("# C141: the churn level on the fresh dates (full H&M)")
    say("")
    say("C131's nowcasts unchanged (the same signals, ridge and refitting rule), on a weekly series anchored on the "
        "fresh dates' Friday grid. Level error = predicted − actual churn rate, in points; budget error = expected "
        "lost value (P(churn) × trailing spend, the model's probabilities shifted to the nowcast's level) against the "
        "realised value at risk.")
    say("")
    say("| nowcast | " + " | ".join(FRESH) + " | mean absolute level error | mean absolute budget error |")
    say("|---|" + "---|" * (len(FRESH) + 2))
    say("| actual churn rate | " + " | ".join(f"{r['actual']:.1%}" for r in rows["raw model"]) + " | | |")
    summ = {}
    for m in methods:
        rr = [r for r in rows[m] if r]
        cells = [f"{r['err'] * 100:+.1f} ({r['budget_err']:+.1%})" if r else "–" for r in rows[m]]
        mae = 100 * float(np.mean([abs(r["err"]) for r in rr]))
        mbe = float(np.mean([abs(r["budget_err"]) for r in rr]))
        say(f"| {m} | " + " | ".join(cells) + f" | {mae:.1f}" + (f" ({len(rr)} date)" if len(rr) < len(FRESH) else "")
            + f" | {mbe:.1%} |")
        summ[m] = {"level_mae": mae, "budget_mae": mbe, "n": len(rr), "rows": rr}
    say("")
    c131 = json.load(open(os.path.join(HERE, ".cache", "nowcast", "summary.json")))
    say(f"On the six test dates (C131): raw model {c131['raw_model_test']:.1f}, last observed rate "
        f"{c131['persistence_test']:.1f}, market {c131['market_test']:.1f}, first week "
        f"{c131['first 7 days alone_test']:.1f}, same weeks last year {c131['same as last year_test']:.1f} (3 dates) "
        "points.")
    say("")
    rep = []
    for s in range(5):
        for d in FRESH:
            z = np.load(os.path.join(DIR, f"{s}_{d}.npz"))
            yt, trail = z["yt"].astype(np.float64), z["trail"].astype(np.float64)
            p = np.load(os.path.join(DIR, f"{s}_{d}_full.npy"))
            rep.append({"err": float(p.mean() - yt.mean()), "budget_err": float((p * trail).sum() / (yt * trail).sum() - 1),
                        "lost_eur": float((yt * trail).sum() * cp.HORIZON / cp.LOOKBACK * 409.0)})
    e = np.array([r["err"] for r in rep])
    b = np.array([r["budget_err"] for r in rep])
    eur = np.array([abs(r["budget_err"]) * r["lost_eur"] for r in rep])
    say(f"**Villoid replica, the raw model on the fresh dates** (5 samples × 4 dates): level error {100 * e.mean():+.1f} "
        f"points on average ({100 * e.min():+.1f} to {100 * e.max():+.1f}), budget error {b.mean():+.1%} "
        f"({b.min():+.1%} to {b.max():+.1%}), about €{eur.mean() / 1e3:,.1f}k of a 56-day value at risk of "
        f"€{np.mean([r['lost_eur'] for r in rep]) / 1e3:,.0f}k.")
    say("")
    raw = summ["raw model"]
    fw = summ["buying in the window's first week"]
    worst = max(raw["rows"], key=lambda r: abs(r["err"]))
    say(f"- **The level is worse on the fresh dates than on the six:** the raw model misses by {raw['level_mae']:.1f} "
        f"points on average (six dates: {c131['raw_model_test']:.1f}), most at {worst['date']} "
        f"({100 * worst['err']:+.1f} points, {worst['budget_err']:+.0%} of the value-at-risk budget). Two fresh dates "
        "have outcome windows over a COVID shock: 2020-03-13 over the first lockdown and 2020-05-08 over the "
        "reopening. Nothing known at the date foresaw either.")
    say(f"- **The market nowcast generalises best** ({summ['market signals at T']['level_mae']:.1f} points, "
        f"{summ['market signals at T']['budget_mae']:.1%} budget error), ahead of the window's first week "
        f"({fw['level_mae']:.1f}) and the last observed "
        f"rate ({summ['last observed rate']['level_mae']:.1f}). The same weeks last year exist for one fresh date only "
        f"({summ['same weeks last year']['level_mae']:.1f} points there), so C131's advice cannot be re-tested here.")
    say("- **For a budget:** C131's ±3–4-point band holds on the two pre-COVID fresh dates and fails on the two "
        "COVID ones: the raw model is 7–11 points off there, and even a week into the window the nowcast still "
        "misses by 4.5–7.6. Quote the band for normal trading, and when the market shifts budget for scenarios "
        "rather than one level.")
    say("")
    summ["replica_raw"] = {"err_mean": float(e.mean()), "err_min": float(e.min()), "err_max": float(e.max()),
                           "budget_mean": float(b.mean()), "budget_min": float(b.min()), "budget_max": float(b.max()),
                           "eur_abs_mean": float(eur.mean()), "lost_eur_mean": float(np.mean([r["lost_eur"] for r in rep]))}
    json.dump(summ, open(os.path.join(DIR, "level_summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def run_all(data):
    """Everything for one data set, in order, skipping what is saved (rerun after a watchdog stop)."""
    for d in FRESH:
        build(data, d)
        train(data, d, ["full"])
        ci(data, d)
    for d in FRESH:
        train(data, d, list(ABL))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["build", "train", "ci", "report", "validate", "all", "level"])
    a.add_argument("data", nargs="?", default="")
    a.add_argument("date", nargs="?", default="")
    a.add_argument("models", nargs="*", default=[])
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "build":
        build(x.data, x.date)
    elif x.cmd == "train":
        train(x.data, x.date, x.models or list(ABL))
    elif x.cmd == "ci":
        ci(x.data, x.date)
    elif x.cmd == "validate":
        validate()
    elif x.cmd == "all":
        run_all(x.data)
    elif x.cmd == "level":
        level()
    else:
        report()


if __name__ == "__main__":
    main()
