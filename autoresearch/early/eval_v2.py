"""v2 evaluation driver for the early-winner agenda (outside the frozen harness).

Score = mean over test windows of the department-level units_captured averaged over W = 1..3 (seed 0).
  full   : the 7 rolling windows of rolling_eval.py (Jun 2019 .. Jul 2020)
  screen : the 2 most recent rolling windows + the original val window (2020-03-09 .. end)
Each window reruns the frozen split with only the window swapped (rolling_eval.make_window_loader) and runs the
current early_train.py unchanged. Per-window results are cached by (commit of early_train.py content, window), so a
run that hits the tool time limit can simply be started again and resumes.

Also scored (reported, not part of the score): style_uc, the same units_captured over launch waves, where a wave is
the colours of one product_code launched within 7 days of its first colour; a wave's prediction is the sum of its
colours' exp(prediction), its target the sum of their targets; departments with >= 30 test waves.

Usage: .venv/bin/python eval_v2.py screen|full --bet E1 --desc "..." [--status keep|discard|base] [--no-log] [--vs c6493d5]
Logs one row to results_v2.tsv (results_dept.tsv columns + mode + bet + style_uc) and per-window rows to
results_v2_windows.tsv. --vs prints the per-window change against that commit's logged windows and counts the falls.
The cache key covers early_train.py, early_prepare.py and the child code, so a harness change re-runs everything.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rolling_eval import WINDOWS_  # noqa: E402

VAL = ("2020-03-09", "2030-01-01")
MODES = {"full": list(WINDOWS_), "screen": [WINDOWS_[-2], WINDOWS_[-1], VAL]}
CACHE = os.path.join(HERE, ".eval_v2_cache")
HEADER = ["commit", "mean_score", "w1_uc", "w2_uc", "w3_uc", "w1_wc", "w0_uc", "peak_rss_gb", "wall_s", "status",
          "description", "mode", "bet", "style_uc"]
WHEADER = ["commit", "mode", "bet", "window", "score", "w0_uc", "w1_uc", "w2_uc", "w3_uc", "w1_wc", "style_uc",
           "style_wc", "naive_style_uc"]
MIN_WAVES = 30

CHILD = r'''
import os, sys, json, runpy, time
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np, pandas as pd
import early_prepare as ep, rolling_eval as rv
_ld = rv.make_window_loader(ep, LO, HI)
SP = {}
def _wrap(*a, **k):
    s = _ld(*a, **k)
    SP["fd"] = s.test["first_day"].copy()
    return s
ep.load_split = _wrap
cap = {}
ep.report = lambda preds: cap.update(preds)
t0 = time.time()
runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__")
st = ep._STATE
y, ids, grp, sc = st["y_test"], st["test_ids"], st["groups"], st["scored"]
out = {}
for W in (0, 1, 2, 3):
    r = ep._evaluate_wg(ep._as_pred(cap[W], ids)[sc], y[sc], grp[sc])
    out[f"w{W}_uc"], out[f"w{W}_wc"] = r["units_captured"], r["winners_caught"]
out["score"] = (out["w1_uc"] + out["w2_uc"] + out["w3_uc"]) / 3
# style level: launch waves = colours of a product_code launched within 7 days of the wave's first colour
fdt = SP["fd"].reindex(ids).values.astype(np.int64)
pc = st["articles"]["product_code"].reindex(ids).values
dep = st["articles"]["department_no"].reindex(ids).values
wave = np.empty(len(ids), dtype=np.int64); k = -1; prev = None; start = 0
for i in np.lexsort((fdt, pc)):
    if pc[i] != prev or fdt[i] > start + 7:
        k += 1; prev = pc[i]; start = fdt[i]
    wave[i] = k
yw = pd.Series(y.values, index=ids).groupby(wave).sum()
dw = pd.Series(dep).groupby(wave).first()
ok = dw.map(dw.value_counts()).values >= MIN_WAVES
rows = st["test_rows"]
for W in (1, 2, 3):
    pm = pd.Series(np.exp(np.asarray(ep._as_pred(cap[W], ids), dtype=float))).groupby(wave).sum()
    pn = pd.Series(rows[rows["age"] < W].groupby("article_id").size().reindex(ids).fillna(0).values).groupby(wave).sum()
    r = ep._evaluate_wg(pm.values[ok], yw[ok], dw[ok])
    out[f"style_uc_w{W}"], out[f"style_wc_w{W}"] = r["units_captured"], r["winners_caught"]
    out[f"naive_style_uc_w{W}"] = ep._evaluate_wg(pn.values[ok], yw[ok], dw[ok])["units_captured"]
for kk in ("style_uc", "style_wc", "naive_style_uc"):
    out[kk] = sum(out[f"{kk}_w{W}"] for W in (1, 2, 3)) / 3
out["n_waves_scored"] = int(ok.sum())
out["peak_rss_gb"] = max(ep._PEAK[0], ep._rss_gb())
out["wall_s"] = time.time() - t0
print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
'''


def run_window(lo, hi, key, seed=0, flags=""):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{key}_{lo}_{hi}.json" if seed == 0 else f"{key}_{lo}_{hi}_s{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    code = f"HERE = {HERE!r}\nLO = {lo!r}\nHI = {hi!r}\nMIN_WAVES = {MIN_WAVES}\n" + CHILD
    env = {**os.environ, "EARLY_SEED": str(seed)}
    if flags:                                       # E132: switch overrides for early_train.py (EARLY_FLAGS)
        env["EARLY_FLAGS"] = flags
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=420)
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    if not line:
        kill = [l for l in r.stdout.splitlines() if l.startswith("BUDGET_KILL")]
        raise RuntimeError(f"window {lo}..{hi} failed: {kill or r.stderr[-1500:]}")
    res = json.loads(line[0][7:])
    json.dump(res, open(path, "w"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=list(MODES))
    ap.add_argument("--bet", default="base")
    ap.add_argument("--desc", default="")
    ap.add_argument("--status", default="")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--vs", default="")
    ap.add_argument("--seed", type=int, default=0, help="EARLY_SEED; logged as mode full_s<seed>")
    ap.add_argument("--only", default="", help="comma-separated window indices: fill the cache only, no log")
    ap.add_argument("--flags", default="", help="E132: EARLY_FLAGS switch overrides, e.g. USE_CUST=0 (in the cache key)")
    ap.add_argument("--tag", default="", help="E132: name logged in the commit column instead of HEAD (use with --flags)")
    a = ap.parse_args()
    label = a.mode if a.seed == 0 else f"{a.mode}_s{a.seed}"
    src = (open(os.path.join(HERE, "early_train.py"), "rb").read() + open(os.path.join(HERE, "early_prepare.py"), "rb").read()
           + CHILD.encode() + str(MIN_WAVES).encode())
    if a.flags:                                     # without --flags the key is the same as before E132
        src += b"EARLY_FLAGS=" + a.flags.encode()
    key = hashlib.sha1(src).hexdigest()[:10]
    commit = a.tag or subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True,
                                     cwd=HERE).stdout.strip()
    res = {}
    wins = MODES[a.mode]
    if a.only:
        wins = [wins[int(i)] for i in a.only.split(",")]
        a.no_log, a.vs = True, ""
    for lo, hi in wins:
        try:
            res[(lo, hi)] = run_window(lo, hi, key, a.seed, a.flags)
        except Exception as e:                      # noqa: BLE001
            print(f"CRASH {e}")
            res = None
            break
        r = res[(lo, hi)]
        print(f"  {lo}..{hi}: score {r['score']:.4f}  w0 {r['w0_uc']:.4f}  w1 {r['w1_uc']:.4f}  w2 {r['w2_uc']:.4f}"
              f"  w3 {r['w3_uc']:.4f}  style {r['style_uc']:.4f} (naive {r['naive_style_uc']:.4f})"
              f"  rss {r['peak_rss_gb']:.2f}  {r['wall_s']:.0f}s", flush=True)
    if res:
        mean = lambda k: sum(v[k] for v in res.values()) / len(res)  # noqa: E731
        row = [commit, f"{mean('score'):.6f}", f"{mean('w1_uc'):.4f}", f"{mean('w2_uc'):.4f}", f"{mean('w3_uc'):.4f}",
               f"{mean('w1_wc'):.4f}", f"{mean('w0_uc'):.4f}", f"{max(v['peak_rss_gb'] for v in res.values()):.2f}",
               f"{sum(v['wall_s'] for v in res.values()):.0f}"]
        print(f"{a.mode}_score: {mean('score'):.6f}  style_uc: {mean('style_uc'):.4f}")
        if a.vs:
            wp = os.path.join(HERE, "results_v2_windows.tsv")
            base = {}
            for l in open(wp).read().splitlines()[1:]:
                f = l.split("\t")
                if f[0] == a.vs and f[1] == label:
                    base[f[3]] = (float(f[4]), float(f[10]) if len(f) > 10 else float("nan"))
            d = [(f"{lo}..{hi}", v["score"] - base[f"{lo}..{hi}"][0], v["style_uc"] - base[f"{lo}..{hi}"][1])
                 for (lo, hi), v in res.items() if f"{lo}..{hi}" in base]
            if d:
                print("vs " + a.vs + ": " + "  ".join(f"{w[:7]} {x:+.4f}" for w, x, _ in d))
                print(f"vs {a.vs}: mean {sum(x for _, x, _ in d) / len(d):+.4f}, falls {sum(x < 0 for _, x, _ in d)}/{len(d)},"
                      f" style mean {sum(z for _, _, z in d) / len(d):+.4f}")
    else:
        row = [commit, "0.000000", "0", "0", "0", "0", "0", "0", "0"]
        a.status = a.status or "crash"
    if a.no_log:
        return
    rp = os.path.join(HERE, "results_v2.tsv")
    if not os.path.exists(rp):
        open(rp, "w").write("\t".join(HEADER) + "\n")
    sty = f"{mean('style_uc'):.4f}" if res else "0"
    open(rp, "a").write("\t".join(row + [a.status or "?", a.desc.replace("\t", " "), label, a.bet, sty]) + "\n")
    if res:
        wp = os.path.join(HERE, "results_v2_windows.tsv")
        if not os.path.exists(wp):
            open(wp, "w").write("\t".join(WHEADER) + "\n")
        with open(wp, "a") as f:
            for (lo, hi), v in res.items():
                f.write(f"{commit}\t{label}\t{a.bet}\t{lo}..{hi}\t{v['score']:.4f}\t{v['w0_uc']:.4f}\t{v['w1_uc']:.4f}"
                        f"\t{v['w2_uc']:.4f}\t{v['w3_uc']:.4f}\t{v['w1_wc']:.4f}\t{v['style_uc']:.4f}\t{v['style_wc']:.4f}"
                        f"\t{v['naive_style_uc']:.4f}\n")


if __name__ == "__main__":
    main()
