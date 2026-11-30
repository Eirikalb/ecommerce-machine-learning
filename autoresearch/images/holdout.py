"""E30: this loop's model on the untouched August 2020 holdout (same launches and setup as the early-winner loop's
E27 / E122 / E126): launches 2020-08-01..08-18, 35-day horizon (outcome = units on days 7-34), departments with 10+
launches; trained on every launch whose 35-day outcome had ended before Aug 1. Scored once per variant and seed, not
tuned on.

Variants (early_train.py overrides):
  full     a30e8be: ViT-L/14 ridge + PCA 8 + the photo + text MLP probe, in the pre-launch and day 1-3 models
  nomlp    the same without the MLP probe (photos as ridge + PCA only; the early-winner loop's "photos-only")
  noimg    no photo features at all (text, earlier colours, price, season stay)
  robust   the brand-robust setting of E22: PROBE_DROP_WHITE + no PCA dims (MLP probe kept). Brand alignment itself
           (E24) is the identity on the house's own photos, so on H&M's holdout it cannot change anything.

  dump     one subprocess per (variant, seed) -> .holdout/<variant>_s<seed>.npz (resumable)
  compare  as the early-winner loop's holdout_compare.py: per W, units captured by each department's top 10% (weeks 2-5
           units) over the true top 10%, pooled over departments; score = mean over W = 1..3; W=0 the same with the
           pre-launch forecast. Seed-mean paired differences with 95% bootstrap intervals over departments (1000 draws,
           the same draws for every model) and over articles within departments (300 draws).

Usage: python holdout.py dump [--variants full,nomlp,noimg,robust] [--seeds 0,1,2,3] [--budget 450]
       python holdout.py compare [--log-file path]
"""
import argparse
import inspect
import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, ".holdout")
LO, HI, HORIZON, MIN = "2020-08-01", "2030-01-01", 35, 10
NOIMG = {"E10": {"pca": 0, "score": False}, "E10_W0": {"pca": 0, "score": False}, "MLP": {"on": False}}
VARIANTS = {"full": None, "nomlp": {"MLP": {"on": False}}, "noimg": NOIMG,
            "robust": {"PROBE_DROP_WHITE": True, "E10": {"pca": 0}, "E10_W0": {"pca": 0}}}
RNG = np.random.default_rng(0)


def child(variant, seed):
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    import runpy
    import early_prepare as ep
    src = textwrap.dedent(inspect.getsource(ep.load_split))
    old = '''    if mode == "val":
        test_lo, test_hi = elig.quantile(0.8), None
    else:
        test_lo, test_hi = elig.quantile(0.6), elig.quantile(0.8)'''
    assert old in src, "harness changed: window lines not found"
    src = src.replace(old, f'''    test_lo, test_hi = pd.Timestamp("{LO}"), pd.Timestamp("{HI}")''')
    src = src.replace('''    if mode not in ("val", "check"):
        raise ValueError(mode)''', "")
    ns = dict(vars(ep))
    ns["HORIZON"] = HORIZON
    ns["MIN_GROUP_TEST"] = MIN
    exec(src, ns)
    ep.load_split = ns["load_split"]
    cap = {}
    ep.report = lambda p: cap.update(p)
    ovr = VARIANTS[variant]
    g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__",
                       init_globals={"_OVERRIDE": ovr} if ovr else None)
    st = ep._STATE
    ids = st["test_ids"]
    art = st["articles"].reindex(ids)
    out = dict(ids=np.asarray(ids), y=st["y_test"].values.astype(float), grp=st["groups"].values.astype(str),
               index_group_name=art["index_group_name"].values.astype(str), n_train=len(g["tr"]),
               img_cols=np.array(g["IMG_E"] + ["|"] + g["IMG_E0"]))
    for W in (0, 1, 2, 3):
        out[f"p{W}"] = np.asarray(ep._as_pred(cap[W], ids), dtype=float)
    rows = st["test_rows"]
    out["naive1"] = rows[rows["age"] < 1].groupby("article_id").size().reindex(ids).fillna(0).values.astype(float)
    os.makedirs(OUTD, exist_ok=True)
    np.savez(os.path.join(OUTD, f"{variant}_s{seed}.npz"), **out)
    print(f"SAVED {variant} seed {seed}: {len(ids)} test launches, {len(g['tr'])} train; photo features "
          f"{g['IMG_E']} | {g['IMG_E0']}", flush=True)
    os._exit(0)


def dump(variants, seeds, budget):
    t0 = time.time()
    todo = [(v, s) for v in variants for s in seeds if not os.path.exists(os.path.join(OUTD, f"{v}_s{s}.npz"))]
    print(f"{len(todo)} runs to do", flush=True)
    for v, s in todo:
        if time.time() - t0 > budget:
            print("BUDGET stop; run again to resume", flush=True)
            return
        ts = time.time()
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "child", v, str(s)], capture_output=True,
                           text=True, timeout=560, env={**os.environ, "EARLY_SEED": str(s)})
        last = [x for x in r.stdout.splitlines() if x.startswith("SAVED")]
        print((last[-1][:90] if last else f"FAILED {v} {s}: {r.stderr[-800:]}") + f"  ({time.time() - ts:.0f}s)",
              flush=True)


def load(path):
    z = np.load(path, allow_pickle=True)
    vc = pd.Series(z["grp"]).value_counts()
    keep = pd.Series(z["grp"]).map(vc).fillna(0).values >= MIN
    return {k: z[k][keep] for k in ("ids", "y", "grp", "p0", "p1", "p2", "p3", "naive1", "index_group_name")}


def picks(y, grp, p):
    pick, best = np.zeros(len(y)), {}
    for g in np.unique(grp):
        i = np.where(grp == g)[0]
        k = max(1, int(len(i) * 0.1))
        pick[i[np.argsort(-p[i], kind="stable")[:k]]] = 1
        best[g] = y[i][np.argsort(-y[i], kind="stable")[:k]].sum()
    return pick, best


def compare(say):
    labs = [v for v in VARIANTS if any(f.startswith(v + "_s") for f in os.listdir(OUTD))]
    M = {}
    for v in labs:
        files = sorted(f for f in os.listdir(OUTD) if f.startswith(v + "_s"))
        M[v] = []
        for f in files:
            d = load(os.path.join(OUTD, f))
            d["pick"] = {W: picks(d["y"], d["grp"], d[f"p{W}"]) for W in (0, 1, 2, 3)}
            M[v].append(d)
    base = M[labs[0]][0]
    y, grp, ids = base["y"], base["grp"], base["ids"]
    for v in labs:
        for d in M[v]:
            assert (d["ids"] == ids).all()
    depts = np.unique(grp)
    dix = {g: np.where(grp == g)[0] for g in depts}

    def score(d, Ws=(1, 2, 3), dsel=None):
        dsel = depts if dsel is None else dsel
        out = []
        for W in Ws:
            pick, best = d["pick"][W]
            out.append(sum((y[dix[g]] * pick[dix[g]]).sum() for g in dsel) / sum(best[g] for g in dsel))
        return np.mean(out)
    npk, nbest = picks(y, grp, base["naive1"])
    naive = sum((y[dix[g]] * npk[dix[g]]).sum() for g in depts) / sum(nbest.values())
    say(f"E30: holdout Aug 2020 (launches 2020-08-01..08-18, days 7-34 outcome, departments with {MIN}+ launches: "
        f"{len(y)} articles, {len(depts)} departments). Naive day-1 sort: {naive:.4f} (W=1 only).")
    say("\n| model | seeds | W1-3 score per seed | mean | W=0 per seed | W=0 mean |")
    say("|---|---|---|---|---|---|")
    S = {}
    for v in labs:
        s = [score(d) for d in M[v]]
        s0 = [score(d, Ws=(0,)) for d in M[v]]
        S[v] = (np.mean(s), np.mean(s0))
        say(f"| {v} | {len(s)} | {' / '.join(f'{x:.4f}' for x in s)} | **{np.mean(s):.4f}** | "
            f"{' / '.join(f'{x:.4f}' for x in s0)} | {np.mean(s0):.4f} |")
    draws = [RNG.choice(depts, len(depts), replace=True) for _ in range(1000)]

    def boot_articles(la, lb, n=300):
        out, out0 = [], []
        for _ in range(n):
            sel = np.concatenate([RNG.choice(dix[g], len(dix[g]), replace=True) for g in depts])
            yy, gg = y[sel], grp[sel]
            val, val0 = [], []
            for lab in (la, lb):
                sc, sc0 = [], []
                for d in M[lab]:
                    ws = []
                    for W in (0, 1, 2, 3):
                        pick, best = picks(yy, gg, d[f"p{W}"][sel])
                        ws.append((yy * pick).sum() / sum(best.values()))
                    sc.append(np.mean(ws[1:]))
                    sc0.append(ws[0])
                val.append(np.mean(sc))
                val0.append(np.mean(sc0))
            out.append(val[0] - val[1])
            out0.append(val0[0] - val0[1])
        return np.percentile(out, [2.5, 97.5]), np.percentile(out0, [2.5, 97.5])
    pairs = [("full", "nomlp"), ("full", "noimg"), ("nomlp", "noimg"), ("robust", "full")]
    say("\nPaired differences of seed means, 95% bootstrap intervals (departments: 1000 draws; articles within "
        "departments: 300 draws):\n")
    say("| comparison | W1-3 difference | over departments | over articles | seeds ahead | W=0 difference | over departments | over articles |")
    say("|---|---|---|---|---|---|---|---|")
    res = {}
    for la, lb in pairs:
        if la not in M or lb not in M:
            continue
        diff, diff0 = S[la][0] - S[lb][0], S[la][1] - S[lb][1]
        bd = [np.mean([score(a, dsel=dr) for a in M[la]]) - np.mean([score(b, dsel=dr) for b in M[lb]]) for dr in draws]
        bd0 = [np.mean([score(a, Ws=(0,), dsel=dr) for a in M[la]]) - np.mean([score(b, Ws=(0,), dsel=dr) for b in M[lb]])
               for dr in draws]
        (a1, a2), (b1, b2) = boot_articles(la, lb)
        k = min(len(M[la]), len(M[lb]))
        ahead = sum(score(M[la][i]) > score(M[lb][i]) for i in range(k))
        say(f"| {la} - {lb} | {diff:+.4f} | [{np.percentile(bd, 2.5):+.4f}, {np.percentile(bd, 97.5):+.4f}] | "
            f"[{a1:+.4f}, {a2:+.4f}] | {ahead}/{k} | {diff0:+.4f} | [{np.percentile(bd0, 2.5):+.4f}, "
            f"{np.percentile(bd0, 97.5):+.4f}] | [{b1:+.4f}, {b2:+.4f}] |")
        res[(la, lb)] = (diff, np.percentile(bd, 2.5), np.percentile(bd, 97.5), diff0, ahead, k)
    return S, res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(sys.argv[2], int(sys.argv[3]))
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["dump", "compare"])
    ap.add_argument("--variants", default="full,nomlp,noimg,robust")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--budget", type=float, default=450)
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
            out.flush()
    if a.what == "dump":
        dump(a.variants.split(","), [int(x) for x in a.seeds.split(",")], a.budget)
    else:
        compare(say)
    os._exit(0)
