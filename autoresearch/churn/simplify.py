"""C142: the pre-registered simplification test (PREREG_C142.md, committed in 39efa38 before any run).

Candidate ("simple"): the final model without the season block, the market block and DART (plain boosting).
six <seed>   build the six test dates' training and test matrices for that seed (harness cutoffs) and fit the
             candidate; seed 1 also refits the full model (seed 0's full model is the C35 dumps; one seed-0 refit
             at 2019-10-22 checks that the rebuild matches them)
fresh        the confirmation: the candidate on the four fresh dates (seed 0), and on the replica's fresh dates
report       the pre-registered decision, written to analysis_simplify.md

usage: simplify.py six <0|1> | fresh | report
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import fresh as fr  # noqa: E402

TAG = {0: "_six_s0", 1: "_six_s1"}
LOGGED = {"0": "3d631ad", "1": "4ca39de"}           # C35's full runs, seed 0 and seed 1 (results_windows.tsv)


def six(seed):
    cp.SEED = seed
    for d in cp.TEST_DATES:
        fr.build("hm", d, harness_cutoffs=True, tag=TAG[seed])
        models = ["simple"] + (["full"] if seed == 1 or d == cp.TEST_DATES[0] else [])
        fr.train("hm", d, models, tag=TAG[seed])


def fresh():
    """Only after the six-date test accepted (the pre-registration)."""
    S = json.load(open(os.path.join(fr.DIR, "simplify_summary.json")))
    assert S["accepted"], "not accepted on the six dates: no confirmation run"
    cp.SEED = 0
    for d in fr.FRESH:
        fr.train("hm", d, ["simple"])


def replica():
    cp.SEED = 0
    for s in range(5):
        for d in fr.FRESH:
            fr.train(str(s), d, ["simple"])


def reach(p, z):
    trail = z["trail"].astype(np.float64)
    return fr.reach(p * trail, z["yt"] * trail)


def logged_ap():
    out = {}
    for r in csv.DictReader(open(os.path.join(HERE, "results_windows.tsv")), delimiter="\t"):
        for s, c in LOGGED.items():
            if r["commit"] == c and r["mode"] == "full" and r["seed"] == s:
                out[(int(s), r["window"])] = float(r["ap"])
    return out


def report(out_md=os.path.join(HERE, "analysis_simplify.md")):
    L = logged_ap()
    rows, checks = [], []
    for d in cp.TEST_DATES:
        r = {"date": d}
        for seed in (0, 1):
            z = np.load(os.path.join(fr.DIR, f"hm_{d}{TAG[seed]}.npz"))
            ps = np.load(os.path.join(fr.DIR, f"hm_{d}{TAG[seed]}_simple.npy"))
            if seed == 0:
                dump = np.load(os.path.join(HERE, ".cache", "dumps", f"best_full_{d}_s0.npz"))
                pf = dump["p_final"].astype(np.float64)
                assert len(pf) == len(z["yt"])
                if d == cp.TEST_DATES[0]:
                    pr = np.load(os.path.join(fr.DIR, f"hm_{d}{TAG[0]}_full.npy"))
                    checks.append(f"seed-0 rebuild against the C35 dump at {d}: largest difference in P(churn) "
                                  f"{np.max(np.abs(pr - pf)):.1e}")
            else:
                pf = np.load(os.path.join(fr.DIR, f"hm_{d}{TAG[seed]}_full.npy"))
            apf, aps = cp.average_precision(z["yt"], pf), cp.average_precision(z["yt"], ps)
            if seed == 1:
                checks.append(f"seed-1 refit at {d}: PR-AUC {apf:.6f} against logged {L[(1, d)]:.6f} "
                              f"({'ok' if abs(apf - L[(1, d)]) <= 1e-5 else 'MISMATCH'})")
            r[f"ap_full_{seed}"], r[f"ap_simple_{seed}"] = apf, aps
            r[f"reach_full_{seed}"], r[f"reach_simple_{seed}"] = reach(pf, z), reach(ps, z)
        for k in ("ap_full", "ap_simple", "reach_full", "reach_simple"):
            r[k] = (r[f"{k}_0"] + r[f"{k}_1"]) / 2
        r["d_ap"] = r["ap_full"] - r["ap_simple"]
        r["d_reach"] = r["reach_simple"] - r["reach_full"]
        rows.append(r)
    mismatch = any("MISMATCH" in c for c in checks)
    loss = float(np.mean([r["d_ap"] for r in rows]))
    dre = float(np.mean([r["d_reach"] for r in rows]))
    n_noise = sum(abs(r["d_ap"]) <= 0.0005 for r in rows)
    c1, c2, c3 = loss < 0.0005, abs(dre) <= 0.002, n_noise >= 4
    accepted = (not mismatch) and c1 and c2 and c3
    T = lambda m: [json.load(open(os.path.join(fr.DIR, f"hm_{d}{TAG[1]}_{m}.json"))) for d in cp.TEST_DATES]   # noqa
    tf, ts = T("full"), T("simple")
    out = []
    say = out.append
    say("# C142: a pre-registered simplification")
    say("")
    say("The test as committed before any run (`PREREG_C142.md`, 39efa38). The candidate is the final model without "
        "same window last year, market state and DART. It was judged on full H&M at the six original test dates, "
        "seeds 0 and 1 (two-seed means).")
    say("")
    say("| date | PR-AUC full | PR-AUC candidate | loss | within noise (≤ 0.0005) | 5% reach full | candidate |")
    say("|---|---|---|---|---|---|---|")
    for r in rows:
        say(f"| {r['date']} | {r['ap_full']:.5f} | {r['ap_simple']:.5f} | {r['d_ap']:+.5f} | "
            f"{'yes' if abs(r['d_ap']) <= 0.0005 else 'no'} | {r['reach_full']:.2%} | {r['reach_simple']:.2%} |")
    say(f"| **mean** | {np.mean([r['ap_full'] for r in rows]):.5f} | {np.mean([r['ap_simple'] for r in rows]):.5f} | "
        f"**{loss:+.5f}** | **{n_noise}/6** | {np.mean([r['reach_full'] for r in rows]):.2%} | "
        f"{np.mean([r['reach_simple'] for r in rows]):.2%} |")
    say("")
    say("Pre-registered criteria:")
    say(f"1. PR-AUC loss under 0.0005: {loss:+.5f}, {'met' if c1 else '**not met**'};")
    say(f"2. reach within 0.2 points: {100 * dre:+.2f} points, {'met' if c2 else '**not met**'};")
    say(f"3. at least 4 of 6 dates within noise: {n_noise} of 6, {'met' if c3 else '**not met**'}.")
    say("")
    say(f"**Decision on the six dates: {'accepted' if accepted else 'not accepted'}.**")
    say("")
    say("Checks: " + "; ".join(checks) + ".")
    say("")
    say(f"Fit (classifier only, full H&M, seed 1, mean of six dates): full model {np.mean([t['fit_s'] for t in tf]):.0f} s "
        f"with {tf[0]['features']} features; candidate {np.mean([t['fit_s'] for t in ts]):.0f} s with "
        f"{ts[0]['features']} features.")
    say("")
    summ = {"rows": rows, "loss": loss, "d_reach": dre, "n_noise": n_noise, "accepted": bool(accepted),
            "checks": checks, "fit_full_s": float(np.mean([t["fit_s"] for t in tf])),
            "fit_simple_s": float(np.mean([t["fit_s"] for t in ts])), "features_full": tf[0]["features"],
            "features_simple": ts[0]["features"]}
    # confirmation on the fresh dates (only run if accepted; reported whenever present)
    have = all(os.path.exists(os.path.join(fr.DIR, f"hm_{d}_simple.npy")) for d in fr.FRESH)
    if have:
        fz = []
        for d in fr.FRESH:
            z = np.load(os.path.join(fr.DIR, f"hm_{d}.npz"))
            pf = np.load(os.path.join(fr.DIR, f"hm_{d}_full.npy"))
            ps = np.load(os.path.join(fr.DIR, f"hm_{d}_simple.npy"))
            fz.append({"date": d, "d_ap": cp.average_precision(z["yt"], pf) - cp.average_precision(z["yt"], ps),
                       "d_reach": reach(ps, z) - reach(pf, z)})
        fl = float(np.mean([r["d_ap"] for r in fz]))
        fdr = float(np.mean([r["d_reach"] for r in fz]))
        fn = sum(abs(r["d_ap"]) <= 0.0005 for r in fz)
        conf = fl < 0.0005 and abs(fdr) <= 0.002 and fn >= 3
        say(f"**Confirmation on the four fresh dates** (seed 0): loss {fl:+.5f}, reach {100 * fdr:+.2f} points, {fn} of 4 "
            f"dates within noise: {'confirmed' if conf else 'not confirmed'}. Per date: " + "; ".join(
                f"{r['date']} {r['d_ap']:+.5f}" for r in fz) + ".")
        say("")
        summ.update(fresh=fz, fresh_loss=fl, fresh_d_reach=fdr, fresh_n_noise=fn, confirmed=bool(conf))
    rep = []
    for s in range(5):
        for d in fr.FRESH:
            f = os.path.join(fr.DIR, f"{s}_{d}_simple.npy")
            if os.path.exists(f):
                z = np.load(os.path.join(fr.DIR, f"{s}_{d}.npz"))
                rep.append(cp.average_precision(z["yt"], np.load(os.path.join(fr.DIR, f"{s}_{d}_full.npy")))
                           - cp.average_precision(z["yt"], np.load(f)))
    if rep:
        say(f"Replica, fresh dates (reported, not decisive): the candidate loses {np.mean(rep):+.4f} PR-AUC on average "
            f"({sum(x > 0 for x in rep)} of {len(rep)} sample-dates lower), mostly DART's share (C140).")
        say("")
        summ["replica_loss"] = float(np.mean(rep))
    if not accepted:
        worst = max(rows, key=lambda r: r["d_ap"])
        say("**What it means:**")
        say(f"- **The current default stays,** as pre-registered. No fresh-date confirmation was run: the rule allows "
            f"one only after acceptance. On the dates they were chosen on, the three steps are worth {loss:+.4f}, "
            f"close to their summed logged gains (+0.0025). They are positive at every date, most at {worst['date']} "
            f"({worst['d_ap']:+.4f}), the reopening, where the market state was built to help.")
        say("- **On the fresh dates the same three steps came out at about zero** (C140: −0.0002, −0.0005, −0.0005, "
            "each removed alone). Two kinds of evidence disagree:")
        say("  - the six dates, which favour the incumbent because the steps were selected on them;")
        say("  - four new dates, at one seed and judged one step at a time.")
        say("  The honest reading is that the three steps are worth between 0 and +0.002. That is too uncertain to "
            "drop them, and not worth adding them again elsewhere.")
        say(f"- **The cost of keeping them is fit time:** {summ['fit_full_s']:.0f} s against {summ['fit_simple_s']:.0f} s "
            f"for the classifier on full H&M, a factor of {summ['fit_full_s'] / summ['fit_simple_s']:.0f}, almost all "
            f"from DART. The feature count goes from {summ['features_full']} to {summ['features_simple']}. A monthly "
            "refit of a few minutes does not justify a change.")
        say("- **At Villoid's size the decision is not close:** without DART the replica loses 0.0064 PR-AUC on all "
            "20 sample-dates.")
        say("")
    json.dump(summ, open(os.path.join(fr.DIR, "simplify_summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["six", "fresh", "replica", "report"])
    a.add_argument("seed", nargs="?", type=int, default=0)
    x = a.parse_args()
    cp._watchdog(585)
    {"six": lambda: six(x.seed), "fresh": fresh, "replica": replica, "report": report}[x.cmd]()


if __name__ == "__main__":
    main()
