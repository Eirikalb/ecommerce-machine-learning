"""E13a: do image + text features transfer to an index group ("brand") the model has never seen?

For a held-out index group G and each of the 7 rolling windows: train on the window's train launches of all OTHER
groups, score G's test launches only (within-department top 10%, departments with >= 30 G launches in the window).
  full     the normal model (early_train.py FEATURE_MODE "full"), trained without G
  imgtext  image + text only (FEATURE_MODE "imgtext"): text score, image ridge score, 8 PCA dims, the image + text probe
           without a department embedding, launch price vs product type, launch month / weekday; at W=1 also the
           generic early-sales counts. No attributes, no department or brand history.
References: naive (sort by day-1 units, W=1), random (W=0: 0.10 winners caught), and in-brand = the normal model trained
WITH G's history (from predictions/winners_*_W{0,1}.csv).
Each (group, mode, window) runs in its own subprocess and is cached in .transfer_cache/, so runs resume.

Usage: python transfer_eval.py run --group Ladieswear [--budget 450]
       python transfer_eval.py report [--log-file transfer_results.txt]
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CACHE = os.path.join(HERE, ".transfer_cache")
DATA = "hm"        # --data villoid (E15c): the Villoid replica ~/.cache/hm_villoid, cached in .transfer_cache_villoid/
DATA_DIRS = {"hm": "~/.cache/hm", "villoid": "~/.cache/hm_villoid"}
GROUPS = ["Ladieswear", "Divided", "Menswear"]
MODES = ["full", "imgtext", "imgattr"]
MIN_DEPT = 30
SAVE_PREDS = False     # --save-preds: rerun cached children that have no saved per-article predictions

CHILD = r'''
import os, sys, json, runpy
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np, pandas as pd
import early_prepare as ep, rolling_eval as rv
from transfer_eval import metrics
ep.DATA_DIR = os.path.expanduser(DATA_DIR)     # before make_window_loader (it copies the module namespace)
_ld = rv.make_window_loader(ep, LO, HI)
IG = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"), columns=["article_id", "index_group_name"]
                     ).drop_duplicates("article_id").set_index("article_id")["index_group_name"]
BASE = MODE.split("_h")[0]
HIST = int(MODE.split("_h")[1]) if "_h" in MODE else 0      # months of the held-out group's own history allowed
def _wrap(*a, **k):
    s = _ld(*a, **k)
    other = IG.reindex(s.train.index).values != GROUP
    recent = s.train["first_day"].values >= s.test_start_day - 56 - 30 * HIST
    s.train = s.train[other | (recent if HIST else False)]
    s.test = s.test[IG.reindex(s.test.index).values == GROUP]
    return s
ep.load_split = _wrap
cap = {}
ep.report = lambda p: cap.update(p)
g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__",
                   init_globals={"_OVERRIDE": {"FEATURE_MODE": BASE}})
st = ep._STATE
te_idx = g["te"].index
y = pd.Series(np.asarray(st["y_test"], dtype=float), index=np.asarray(st["test_ids"])).reindex(te_idx).values
dep = g["split"].articles["department_no"].reindex(te_idx).values
e1 = g["split"].test_early(1)
naive1 = e1.groupby("article_id").size().reindex(te_idx).fillna(0).values.astype(float)
out = {"n_test": int(len(te_idx)), "n_train": int(len(g["tr"]))}
for W in (0, 1):
    uc, wc, nd = metrics(y, np.asarray(cap[W], dtype=float), dep)
    out[f"w{W}_uc"], out[f"w{W}_wc"], out["n_dept"] = uc, wc, nd
uc, wc, _ = metrics(y, naive1, dep)
out["naive1_uc"], out["naive1_wc"] = uc, wc
e2 = g["split"].test_early(2).groupby("article_id").size().reindex(te_idx).fillna(0).values.astype(float)
np.savez(PREDS, ids=np.asarray(te_idx), y=y, dep=dep, p0=np.asarray(cap[0], dtype=float),
         p2=np.asarray(cap[2], dtype=float), early2=e2)
print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
'''


def metrics(y, p, dep, min_dept=MIN_DEPT):
    """within-department top 10% units captured / winners caught over departments with >= min_dept launches."""
    cn = cd = ca = nw = 0.0
    nd = 0
    for d in np.unique(dep):
        ix = np.where(dep == d)[0]
        if len(ix) < min_dept:
            continue
        nd += 1
        k = max(1, int(len(ix) * 0.10))
        tt = ix[np.argsort(-y[ix], kind="stable")[:k]]
        pt = ix[np.argsort(-p[ix], kind="stable")[:k]]
        cn += y[pt].sum(); cd += y[tt].sum(); ca += len(np.intersect1d(tt, pt)); nw += k
    return (cn / cd if cd > 0 else float("nan")), (ca / nw if nw > 0 else float("nan")), nd


def run(group, budget, modes=None):
    from rolling_eval import WINDOWS_
    os.makedirs(CACHE, exist_ok=True)
    t0 = time.time()
    for mode in (modes or MODES):
        for i, (lo, hi) in enumerate(WINDOWS_):
            path = os.path.join(CACHE, f"{group}_{mode}_{i}.json")
            ppath = os.path.join(CACHE, f"{group}_{mode}_{i}_preds.npz")
            if os.path.exists(path) and (os.path.exists(ppath) or not SAVE_PREDS):
                continue
            if time.time() - t0 > budget:
                print("BUDGET stop; run again to resume", flush=True)
                return
            code = (f"HERE = {HERE!r}\nLO = {lo!r}\nHI = {hi!r}\nGROUP = {group!r}\nMODE = {mode!r}\nPREDS = {ppath!r}\n"
                    f"DATA_DIR = {DATA_DIRS[DATA]!r}\n" + CHILD)
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=480)
            line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
            if not line:
                print(f"FAILED {group} {mode} {lo}: {r.stdout[-500:]} {r.stderr[-1500:]}", flush=True)
                return
            res = json.loads(line[0][7:])
            json.dump(res, open(path, "w"))
            print(f"{group} {mode} {lo}: n_test {res['n_test']} depts {res['n_dept']}  W0 uc {res['w0_uc']:.3f} wc "
                  f"{res['w0_wc']:.3f}  W1 uc {res['w1_uc']:.3f} wc {res['w1_wc']:.3f}  naive1 uc {res['naive1_uc']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)


def inbrand(group):
    """the normal model (trained with G's history) on G's launches, from the predictions CSVs (H&M) or the
    photo_value.py dumps of the current model (replica: .photo_value/villoid_full/plan<w>.npz)."""
    if DATA != "hm":
        res = {}
        for W in (0, 1):
            ucs, wcs, rnd = [], [], []
            for w in range(7):
                z = np.load(os.path.join(HERE, ".photo_value", f"{DATA}_full", f"plan{w}.npz"), allow_pickle=True)
                m = z["igroup"] == group
                y, dep = z["y"][m], z["dept"][m]
                p = z[f"p{W}"][m]
                uc, wc, _ = metrics(y, p, dep)
                ucs.append(uc); wcs.append(wc)
                cn = cd = 0.0
                for d in np.unique(dep):
                    yy = np.sort(y[dep == d])[::-1]
                    if len(yy) < MIN_DEPT:
                        continue
                    k = max(1, int(len(yy) * 0.10))
                    cn += k * yy.mean(); cd += yy[:k].sum()
                rnd.append(cn / cd if cd else np.nan)
            res[W] = (np.nanmean(ucs), np.nanmean(wcs))
            res["rand"] = np.nanmean(rnd)
        return res
    art = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"), columns=["article_id", "index_group_name"])
    art["article_id"] = art["article_id"].astype(str).str.zfill(10)
    ig = art.drop_duplicates("article_id").set_index("article_id")["index_group_name"]
    res = {}
    for W in (0, 1):
        ucs, wcs = [], []
        for f in sorted(glob.glob(os.path.join(HERE, "predictions", f"winners_*_W{W}.csv"))):
            d = pd.read_csv(f, dtype={"article_id": str})
            d = d[ig.reindex(d["article_id"]).values == group]
            uc, wc, _ = metrics(d["actual_units"].values.astype(float), d["pred_units"].values.astype(float),
                                d["department_no"].values)
            ucs.append(uc); wcs.append(wc)
            if W == 0:   # expected units captured by a random top 10%: k * mean(y) per department / top-k sum
                cn = cd = 0.0
                for _, x in d.groupby("department_no"):
                    if len(x) < MIN_DEPT:
                        continue
                    yy = np.sort(x["actual_units"].values.astype(float))[::-1]
                    k = max(1, int(len(yy) * 0.10))
                    cn += k * yy.mean(); cd += yy[:k].sum()
                res.setdefault("rand", []).append(cn / cd if cd else np.nan)
        res[W] = (np.nanmean(ucs), np.nanmean(wcs))
    res["rand"] = np.nanmean(res["rand"])
    return res


def _sim(frames, initial, alpha=1.0):
    """buying_sim policies on per-window frames (columns D, p0, p2, early_units, dep); departments >= MIN_DEPT."""
    import buying_sim as bs
    bs.ALPHA = alpha
    acc = {}
    for d in frames:
        for _, x in d.groupby("dep"):
            if len(x) < MIN_DEPT or x["D"].sum() <= 0:
                continue
            x = x.copy()
            k = max(1, int(len(x) * 0.10))
            x["p2top"] = x["p2"].rank(ascending=False, method="first") <= k
            x["naivetop"] = x["early_units"].rank(ascending=False, method="first") <= k
            for pol, (s0, s1) in bs.simulate(x, initial).items():
                sold, dem = acc.get(pol, (0.0, 0.0))
                acc[pol] = (sold + np.minimum(x["D"].values, s0 + s1).sum(), dem + x["D"].sum())
    return {p: 100 * s / dm for p, (s, dm) in acc.items()}


def buy(groups, mode, initial, log_file):
    """demand served for the held-out group: the transferred model's forecasts vs the normal (in-brand) model's."""
    out = open(log_file, "w") if log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
    art = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"), columns=["article_id", "index_group_name"])
    art["article_id"] = art["article_id"].astype(str).str.zfill(10)
    ig = art.drop_duplicates("article_id").set_index("article_id")["index_group_name"]
    say(f"Buying simulation on held-out groups ({initial:.0%} bought before launch, reorder after 2 days): demand served")
    say("| Held-out group | Equal | Reorder on early sales | Pre-launch forecast only | Forecast + model reorder |")
    say("|---|---|---|---|---|")
    for g in groups:
        tf = []
        for i in range(7):
            z = np.load(os.path.join(CACHE, f"{g}_{mode}_{i}_preds.npz"), allow_pickle=True)
            tf.append(pd.DataFrame({"D": z["y"], "p0": np.expm1(z["p0"]), "p2": np.exp(z["p2"]),
                                    "early_units": z["early2"], "dep": z["dep"]}))
        ib = []
        for f0 in sorted(glob.glob(os.path.join(HERE, "predictions", "winners_*_W0.csv"))):
            d0 = pd.read_csv(f0, dtype={"article_id": str})
            d2 = pd.read_csv(f0.replace("_W0.csv", "_W2.csv"), dtype={"article_id": str})
            d = d0[["article_id", "department_no", "actual_units", "pred_units"]].merge(
                d2[["article_id", "pred_units", "early_units"]], on="article_id", suffixes=("_0", "_2"))
            d = d[ig.reindex(d["article_id"]).values == g]
            ib.append(pd.DataFrame({"D": d["actual_units"].values.astype(float), "p0": d["pred_units_0"].values,
                                    "p2": d["pred_units_2"].values, "early_units": d["early_units"].values,
                                    "dep": d["department_no"].values}))
        for name, fr in ((f"{g}, model trained on other groups ({mode})", tf), (f"{g}, normal model (own history)", ib)):
            for al in (1.0, 0.5, 0.25):
                r = _sim(fr, initial, al)
                say(f"| {name}, alpha {al:g} | {r['equal']:.1f}% | {r['naive_prop']:.1f}% | {r['image_buy']:.1f}% | "
                    f"{r['model_prop']:.1f}% |")
    if out:
        out.close()


def small(log_file, min_dept):
    """E15c: pre-launch (W=0) and day-2 numbers recomputed from the saved per-article predictions with a lower
    department threshold (for small groups such as Menswear on the replica)."""
    out = open(log_file, "w") if log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
    say(f"W=0 units captured / winners caught, departments with >= {min_dept} launches of the group; pooled over the "
        f"7 windows (sum of captured units over sum of best units); {DATA}")
    say("| Held-out group | random | in-brand | full, transferred | img + text + price | img + text + price + attributes | "
        "naive day 2 (units sold in 2 days) | departments x windows |")
    say("|---|---|---|---|---|---|---|---|")
    for g in GROUPS:
        acc = {}
        nd_tot = 0
        for i in range(7):
            z = np.load(os.path.join(HERE, ".photo_value", f"{DATA}_full", f"plan{i}.npz"), allow_pickle=True)
            m = z["igroup"] == g
            ib = pd.Series(z["p0"][m], index=z["ids"][m])
            for mode in MODES:
                pz = np.load(os.path.join(CACHE, f"{g}_{mode}_{i}_preds.npz"), allow_pickle=True)
                y, dep = pz["y"], pz["dep"]
                cols = {mode: pz["p0"], "in-brand": ib.reindex(pz["ids"]).values, "naive2": pz["early2"]}
                for name, p in cols.items():
                    if name != mode and mode != "full":
                        continue
                    for d in np.unique(dep):
                        ix = np.where(dep == d)[0]
                        if len(ix) < min_dept:
                            continue
                        if name == mode and mode == "full":
                            nd_tot += 1
                        k = max(1, int(len(ix) * 0.10))
                        tt = ix[np.argsort(-y[ix], kind="stable")[:k]]
                        pt = ix[np.argsort(-np.nan_to_num(p[ix], nan=-1e9), kind="stable")[:k]]
                        a = acc.setdefault(name, np.zeros(4))
                        a += [y[pt].sum(), y[tt].sum(), len(np.intersect1d(tt, pt)), k]
                        if name == mode and mode == "full":
                            r = acc.setdefault("random", np.zeros(4))
                            r += [k * y[ix].mean(), y[tt].sum(), 0.1 * k, k]
        f = lambda n: f"{acc[n][0] / acc[n][1]:.3f} / {acc[n][2] / acc[n][3]:.3f}"   # noqa: E731
        say(f"| {g} | {f('random')} | {f('in-brand')} | {f('full')} | {f('imgtext')} | {f('imgattr')} | {f('naive2')} | "
            f"{nd_tot} |")
    if out:
        out.close()


def report(log_file):
    out = open(log_file, "w") if log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
    say(f"E13a transfer to an unseen index group ({'full H&M' if DATA == 'hm' else DATA + ' replica'}): mean over the "
        f"7 windows (G's departments with >= 30 launches)")
    say("units captured / winners caught; W=0 random = 0.10 winners caught")
    names = {"full": "full model, transferred", "imgtext": "image + text + price, transferred",
             "imgattr": "image + text + price + catalogue attributes, transferred",
             "full_h3": "full model + the group's last 3 months of launches", "full_h6":
             "full model + the group's last 6 months of launches"}
    modes_all = MODES + [m for m in ("full_h3", "full_h6") if glob.glob(os.path.join(CACHE, f"*_{m}_*.json"))]
    say("| Held-out group | Model | Before launch | Day 1 |")
    say("|---|---|---|---|")
    per = []
    for g in GROUPS:
        r = {m: [json.load(open(os.path.join(CACHE, f"{g}_{m}_{i}.json"))) for i in range(7)
                 if os.path.exists(os.path.join(CACHE, f"{g}_{m}_{i}.json"))] for m in modes_all}
        mean = lambda m, k: np.nanmean([x[k] for x in r[m]])   # noqa: E731
        ib = inbrand(g)
        say(f"| {g} | random | {ib['rand']:.3f} / 0.100 | {ib['rand']:.3f} / 0.100 |")
        say(f"| {g} | in-brand (trained with the group's own history) | {ib[0][0]:.3f} / {ib[0][1]:.3f} | "
            f"{ib[1][0]:.3f} / {ib[1][1]:.3f} |")
        for m in modes_all:
            if len(r[m]) == 0:
                continue
            if len(r[m]) < 7:
                say(f"| {g} | {names[m]} | incomplete ({len(r[m])}/7) | |")
                continue
            say(f"| {g} | {names[m]} | {mean(m, 'w0_uc'):.3f} / {mean(m, 'w0_wc'):.3f} | "
                f"{mean(m, 'w1_uc'):.3f} / {mean(m, 'w1_wc'):.3f} |")
            per.append(f"  {g} {m} per window W0 uc: " + " ".join(f"{x['w0_uc']:.3f}" for x in r[m])
                       + "   W1 uc: " + " ".join(f"{x['w1_uc']:.3f}" for x in r[m]))
        if len(r["full"]) == 7:
            say(f"| {g} | naive (day-1 units) | - | {mean('full', 'naive1_uc'):.3f} / {mean('full', 'naive1_wc'):.3f} |")
    for line in per:
        say(line)
    if out:
        out.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "report", "buy", "small"])
    ap.add_argument("--min-dept", type=int, default=15, help="small: department threshold")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--mode", default="imgattr", help="buy: which transferred model")
    ap.add_argument("--initial", type=float, default=0.7)
    ap.add_argument("--group", default="Ladieswear")
    ap.add_argument("--budget", type=float, default=420)
    ap.add_argument("--log-file", default="")
    ap.add_argument("--modes", nargs="+", default=None, help="e.g. full_h3 full_h6: full model + 3 / 6 months of the "
                                                             "held-out group's own most recent finished launches")
    ap.add_argument("--data", default="hm", choices=list(DATA_DIRS))
    a = ap.parse_args()
    SAVE_PREDS = a.save_preds
    DATA = a.data
    if DATA != "hm":
        CACHE = os.path.join(HERE, f".transfer_cache_{DATA}")
    if a.what == "run":
        run(a.group, a.budget, a.modes)
    elif a.what == "buy":
        buy(["Ladieswear", "Divided"], a.mode, a.initial, a.log_file)
    elif a.what == "small":
        small(a.log_file, a.min_dept)
    else:
        report(a.log_file)
