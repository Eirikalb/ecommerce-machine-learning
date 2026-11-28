"""C60: the churn task on a Villoid-scale replica: online-only purchases (sales_channel_id == 2) and 2% of the
customers, the folder ~/.cache/hm_villoid built by make_villoid_replica.py (branch claude/early-v3-ca58e3).

The harness is churn_prepare.py unchanged, pointed at the replica folder, with its own data cache and result files
(results_villoid*.tsv). Churn here = no online purchase in the 56 days (store purchases are not in the replica).

usage: replica.py run <best|bgnbd> [--ci] [--seed S] [--desc D]
       replica.py lists [--out analysis_villoid.md]     value-at-risk reach of 5% / 10% lists (dumps of 'run best')
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

REPLICA = os.path.expanduser("~/.cache/hm_villoid")
cp.DATA = REPLICA
cp.CACHE = os.path.join(HERE, ".cache", "villoid")
cp.RESULTS = os.path.join(HERE, "results_villoid.tsv")
cp.WINDOWS_TSV = os.path.join(HERE, "results_villoid_windows.tsv")
cp.CI_TSV = os.path.join(HERE, "results_villoid_ci.tsv")
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def run(model, ci, seed, desc, sets=()):
    cp.SEED = seed
    import ast
    import churn_train as ct
    for s in sets:                                       # ablations: --set USE_POSTAL=False ...
        k, v = s.split("=", 1)
        assert hasattr(ct, k), k
        setattr(ct, k, ast.literal_eval(v))
    ct.DUMP_TAG = ("villoid" if model == "best" else "") if not sets else ""
    ct.BG_ONLY = model == "bgnbd"
    res = cp.evaluate("full", ct.fit_predict, with_baselines=True, ci=ci)
    cp._summary(res, "full")
    if ci:
        cp._write_ci(res, "full", f"villoid_{model}")
    cp._log(res, "full", f"villoid_{model}", "base", desc or f"Villoid replica (online only, 2%): {model}")
    if model == "best" and seed == 0 and not sets:
        cp._log(res, "full", "villoid_recency", "base", "Villoid replica: recency rule", sub="recency")
        cp._log(res, "full", "villoid_rfm", "base", "Villoid replica: RFM logistic", sub="rfm")


def lists(out):
    tx = cp._load("full")
    cust, art = cp._customers("full"), cp._articles()
    rows = []
    for d in cp.TEST_DATES:
        T = cp.day(d)
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"villoid_full_{d}_s0.npz"))
        ids, p, p_bg = z["ids"], z["p_final"], z["p_bg"]
        ctx = cp.Ctx(tx, T, "full", cust, art)
        assert np.array_equal(ctx.test_ids, ids)
        rfm = cp.rfm_baseline(ctx)["p_churn"]
        R, F, M = cp.rfm_features(ctx.tx, T, ids)
        y, _ = cp._outcome(tx, T, ids)
        trail = M.astype(np.float64)
        lost = y * trail
        rng = np.random.default_rng(0)
        L = {"expected lost value, model": p * trail, "expected lost value, RFM": rfm * trail,
             "expected lost value, BG/NBD": p_bg * trail, "P(churn), model": p, "recency": R,
             "top trailing spend": trail, "random": rng.random(len(ids))}
        r = {"window": d, "n": len(ids), "churn": float(y.mean())}
        for share in (0.05, 0.10):
            k = int(np.ceil(share * len(ids)))
            for name, s in L.items():
                top = np.argsort(-s, kind="mergesort")[:k]
                r[(name, share)] = float(lost[top].sum() / lost.sum())
        rows.append(r)
        print(f"  {d}: n {len(ids)}, churn {y.mean():.3f}", flush=True)
    names = list(L)
    say("## Value at risk reached by a 5% / 10% list (Villoid replica)\n")
    say("| list | " + " | ".join(r["window"] for r in rows) + " | mean |")
    say("|---|" + "---|" * (len(rows) + 1))
    for nm in names:
        cells = [f"{r[(nm, 0.05)]:.1%} / {r[(nm, 0.10)]:.1%}" for r in rows]
        say(f"| {nm} | " + " | ".join(cells) + f" | **{np.mean([r[(nm, 0.05)] for r in rows]):.1%}** / "
            f"{np.mean([r[(nm, 0.10)] for r in rows]):.1%} |")
    say("\nCustomers in the base per date: " + ", ".join(f"{r['window']} {r['n']:,} (churn {r['churn']:.2f})"
                                                       for r in rows) + ".")
    if out:
        open(out, "a").write("\n".join(OUT) + "\n")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "lists"])
    a.add_argument("model", nargs="?", default="best")
    a.add_argument("--ci", action="store_true")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--desc", default="")
    a.add_argument("--out", default="")
    a.add_argument("--set", nargs="*", default=[])
    x = a.parse_args()
    cp._watchdog(585)
    t0 = time.time()
    if x.cmd == "run":
        run(x.model, x.ci, x.seed, x.desc, x.set)
    else:
        lists(x.out)
    print(f"done in {time.time() - t0:.0f}s, peak {max(cp._PEAK[0], cp._rss_gb()):.2f} GB")


if __name__ == "__main__":
    main()
