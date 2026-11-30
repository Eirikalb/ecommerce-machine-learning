"""C148: what each data source is worth on day one. The C112 year (five samples, the 13 four-weekly waves) with
nested input sets for the churn score:
  1   order table only, BG/NBD x trailing spend (no learned model)
  1b  order table only, the gradient-boosted model on what the orders alone give (recency, frequency, spend
      windows, BG/NBD, same window last year, market state)
  2   + customer age
  3   + postal code (neighbours' churn and the code's size)
  4   + the product table (department mix, discount and price features, co-buyers' churn)
  5   + club and newsletter flags = the full model (C112's weekly scores)
Each set is refitted at every wave date like C112 (fresh.py's matrices, harness cutoffs, seed 0, DART) and
judged by the money of a budgeted programme where the ranking matters. Each wave the consented customers (the
newsletter flag, C121) are ranked by expected lost value and the top 5% of the active base's size is emailed,
with the 28-day cap and the 10% holdout. The day-14 nudge goes to the consented (the same for every set). Value net
of 35% returns, email EUR 0.002, 50% margin.

usage: datasets.py run <sample> | report
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import fresh as fr  # noqa: E402
import annual as an  # noqa: E402

DIR = os.path.join(HERE, ".cache", "datasets")
ORDERS = ["base", "bg", "rich", "season", "market"]
SETS = {"orders_gbm": (ORDERS, []), "plus_age": (ORDERS, ["age"]),
        "plus_postal": (ORDERS + ["postal"], ["age"]), "plus_products": (ORDERS + ["postal", "mix", "prod"], ["age"])}
ORDER = ["bg", "orders_gbm", "plus_age", "plus_postal", "plus_products", "full"]
LABEL = {"bg": "1. order table only: BG/NBD × trailing spend", "orders_gbm": "1b. order table only: learned model",
         "plus_age": "2. + customer age", "plus_postal": "3. + postal code (neighbours)",
         "plus_products": "4. + product table (mix, co-buyers)", "full": "5. + club and newsletter flags (full model)"}
TAG = "_c112"


def fit(s, d, nm):
    import lightgbm as lgb
    import churn_train as ct
    f = os.path.join(DIR, f"{s}_{d}_{nm}.npy")
    if os.path.exists(f):
        return
    z = np.load(os.path.join(fr.DIR, f"{s}_{d}{TAG}.npz"))
    names, grp = list(z["names"]), np.array(z["grp"])
    groups, extra = SETS[nm]
    cols = np.flatnonzero(np.isin(grp, groups) | np.isin(np.array(names), extra))
    base = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, num_threads=cp.NUM_THREADS, seed=cp.SEED, verbose=-1,
                deterministic=True, force_row_wise=True)
    clf = lgb.train({**base, "objective": "binary", **ct.CLF_PARAMS},
                    lgb.Dataset(z["X"][:, cols], z["y"], feature_name=[names[i] for i in cols]),
                    num_boost_round=ct.CLF_ROUNDS)
    np.save(f, clf.predict(z["Xt"][:, cols]).astype(np.float64))


def run(s):
    os.makedirs(DIR, exist_ok=True)
    cp.SEED = 0
    W = an.load_weeks(s)
    for w in W[::4]:
        d = cp.date(w["T"])
        fr.build(str(s), d, harness_cutoffs=True, tag=TAG)
        for nm in SETS:
            fit(s, d, nm)
        print(f"  s{s} {d}: done", flush=True)


def money(s):
    W = an.load_weeks(s)
    flag = an.consent_flag()
    nb = an.nudge_base(s)
    nbf = flag[np.minimum(nb["c"], len(flag) - 1)]
    d0 = an.setup(s)
    res = {}
    for nm in ORDER:
        Wv, ap, rc = [], [], []
        for w in W[::4]:
            d = cp.date(w["T"])
            if nm == "full":
                p = np.load(os.path.join(d0, f"{d}.npz"))["p"].astype(np.float64)
            elif nm == "bg":
                z = np.load(os.path.join(fr.DIR, f"{s}_{d}{TAG}.npz"))
                p = z["Xt"][:, list(z["names"]).index("bg_p_churn")].astype(np.float64)
            else:
                p = np.load(os.path.join(DIR, f"{s}_{d}_{nm}.npy"))
            elv = p * w["rate"] * an.H
            ap.append(cp.average_precision(w["y"], p))
            lost = w["y"] * w["rate"]
            rc.append(fr.reach(elv, lost))
            Wv.append({**w, "elv": np.where(flag[w["ids"]], elv, -1.0)})
        L, _ = an.run_cadence(an.net_weeks(Wv), 1, 0.05, 28)
        L = L[flag[L.cid.values]]
        risk, _, _ = an.no_overlap(L)
        contacts = int(L.treated.sum())
        both = an.on_list(nb, L)
        r = {"ap": float(np.mean(ap)), "reach5_all": float(np.mean(rc)), "contacts": contacts}
        for wb in an.WINBACK:
            k = nbf & ~both
            mn = wb * an.MARGIN * float((~nb["buy"][k]).sum()) * nb["V56"] * (1 - an.RET) * an.EUR - an.EMAIL * int(k.sum())
            m = wb * an.MARGIN * risk * an.EUR - an.EMAIL * contacts + mn
            r[f"margin_{int(wb * 100)}"] = m
            r[f"share_net_{int(wb * 100)}"] = m / (nb["revenue"] * (1 - an.RET))
        res[nm] = r
    return res


def report(out_md=os.path.join(HERE, "analysis_datasets.md")):
    R = {s: money(s) for s in range(5)}
    json.dump(R, open(os.path.join(DIR, "money.json"), "w"), indent=1)
    g = lambda nm, f: np.array([R[s][nm][f] for s in R])   # noqa: E731
    out = []
    say = out.append
    say("# C148: what each data source is worth on day one")
    say("")
    say("The C112 year on five samples. Each wave emails the top 5% of the active base's size from the consented "
        "customers, ranked by each input set's expected lost value (28-day cap, 10% holdout), plus the day-14 nudge "
        "to the consented. Value net of 35% returns, email €0.002, 50% margin. Every set is refitted at each wave "
        "date as C112 does. Share of net revenue; added = against the set above it, mean (lowest – highest over the "
        "samples).")
    say("")
    say("| input set | PR-AUC | 5% reach (all active) | share of net revenue at 5 / 10 / 20% | added at 10% | €k a year at 10% |")
    say("|---|---|---|---|---|---|")
    summ = {}
    prev = None
    for nm in ORDER:
        s10 = g(nm, "share_net_10")
        add = "" if prev is None else (lambda d: f"{100 * d.mean():+.3f} points ({100 * d.min():+.3f} – "
                                                 f"{100 * d.max():+.3f})")(s10 - g(prev, "share_net_10"))
        say(f"| {LABEL[nm]} | {g(nm, 'ap').mean():.4f} | {g(nm, 'reach5_all').mean():.2%} | "
            + " / ".join(f"{g(nm, f'share_net_{w}').mean():.2%}" for w in (5, 10, 20))
            + f" | {add} | €{g(nm, 'margin_10').mean() / 1e3:,.2f}k |")
        summ[nm] = {"ap": float(g(nm, "ap").mean()), "reach5": float(g(nm, "reach5_all").mean()),
                    **{f"share_net_{w}": float(g(nm, f"share_net_{w}").mean()) for w in (5, 10, 20)},
                    "margin_10": float(g(nm, "margin_10").mean()),
                    "add_10": None if prev is None else float((s10 - g(prev, "share_net_10")).mean()),
                    "add_10_min": None if prev is None else float((s10 - g(prev, "share_net_10")).min()),
                    "add_10_max": None if prev is None else float((s10 - g(prev, "share_net_10")).max())}
        prev = nm
    say("")
    full, bg = summ["full"], summ["bg"]
    spread = (g("full", "share_net_10").max() - g("full", "share_net_10").min()) * 100
    say(f"- **The order table carries the money.** BG/NBD × trailing spend earns {bg['share_net_10']:.2%} of net "
        f"revenue at 10% win-back, and the full model {full['share_net_10']:.2%} "
        f"({100 * (full['share_net_10'] - bg['share_net_10']):+.3f} points, against a spread of {spread:.3f} points "
        "across the samples). Every later data source adds less than the samples differ by.")
    say(f"- **Ranking quality does rise with each source** (PR-AUC {bg['ap']:.3f} → {summ['orders_gbm']['ap']:.3f} with a "
        f"learned model → {full['ap']:.3f} with everything). The money barely follows, because who is worth "
        "contacting is set by trailing spend, which is in the order table.")
    say("- **Day one:** orders and order lines with customer ids, dates, prices and channel, plus consent. Age, postal "
        "code, products and club flags can come later; they improve the score more than the money.")
    say("")
    json.dump(summ, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "report"])
    a.add_argument("sample", nargs="?", type=int, default=0)
    x = a.parse_args()
    cp._watchdog(585)
    run(x.sample) if x.cmd == "run" else report()


if __name__ == "__main__":
    main()
