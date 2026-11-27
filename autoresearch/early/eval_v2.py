"""v2 evaluation driver for the early-winner agenda (outside the frozen harness).

Score = mean over test windows of the department-level units_captured averaged over W = 1..3 (seed 0).
  full   : the 7 rolling windows of rolling_eval.py (Jun 2019 .. Jul 2020)
  screen : the 2 most recent rolling windows + the original val window (2020-03-09 .. end)
Each window reruns the frozen split with only the window swapped (rolling_eval.make_window_loader) and runs the
current early_train.py unchanged. Per-window results are cached by (commit of early_train.py content, window), so a
run that hits the tool time limit can simply be started again and resumes.

Usage: .venv/bin/python eval_v2.py screen|full --bet E1 --desc "..." [--status keep|discard|base] [--no-log]
Logs one row to results_v2.tsv (results_dept.tsv columns + mode + bet) and per-window rows to results_v2_windows.tsv.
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
          "description", "mode", "bet"]

CHILD = r'''
import os, sys, json, runpy, time
sys.path.insert(0, HERE)
os.chdir(HERE)
import early_prepare as ep, rolling_eval as rv
ep.load_split = rv.make_window_loader(ep, LO, HI)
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
out["peak_rss_gb"] = max(ep._PEAK[0], ep._rss_gb())
out["wall_s"] = time.time() - t0
print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
'''


def run_window(lo, hi, key):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{key}_{lo}_{hi}.json")
    if os.path.exists(path):
        return json.load(open(path))
    code = f"HERE = {HERE!r}\nLO = {lo!r}\nHI = {hi!r}\n" + CHILD
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "EARLY_SEED": "0"}, timeout=420)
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
    a = ap.parse_args()
    src = open(os.path.join(HERE, "early_train.py"), "rb").read()
    key = hashlib.sha1(src).hexdigest()[:10]
    commit = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True,
                            cwd=HERE).stdout.strip()
    res = {}
    for lo, hi in MODES[a.mode]:
        try:
            res[(lo, hi)] = run_window(lo, hi, key)
        except Exception as e:                      # noqa: BLE001
            print(f"CRASH {e}")
            res = None
            break
        r = res[(lo, hi)]
        print(f"  {lo}..{hi}: score {r['score']:.4f}  w0 {r['w0_uc']:.4f}  w1 {r['w1_uc']:.4f}  w2 {r['w2_uc']:.4f}"
              f"  w3 {r['w3_uc']:.4f}  rss {r['peak_rss_gb']:.2f}  {r['wall_s']:.0f}s", flush=True)
    if res:
        mean = lambda k: sum(v[k] for v in res.values()) / len(res)  # noqa: E731
        row = [commit, f"{mean('score'):.6f}", f"{mean('w1_uc'):.4f}", f"{mean('w2_uc'):.4f}", f"{mean('w3_uc'):.4f}",
               f"{mean('w1_wc'):.4f}", f"{mean('w0_uc'):.4f}", f"{max(v['peak_rss_gb'] for v in res.values()):.2f}",
               f"{sum(v['wall_s'] for v in res.values()):.0f}"]
        print(f"{a.mode}_score: {mean('score'):.6f}")
    else:
        row = [commit, "0.000000", "0", "0", "0", "0", "0", "0", "0"]
        a.status = a.status or "crash"
    if a.no_log:
        return
    rp = os.path.join(HERE, "results_v2.tsv")
    if not os.path.exists(rp):
        open(rp, "w").write("\t".join(HEADER) + "\n")
    open(rp, "a").write("\t".join(row + [a.status or "?", a.desc.replace("\t", " "), a.mode, a.bet]) + "\n")
    if res:
        wp = os.path.join(HERE, "results_v2_windows.tsv")
        if not os.path.exists(wp):
            open(wp, "w").write("commit\tmode\tbet\twindow\tscore\tw0_uc\tw1_uc\tw2_uc\tw3_uc\tw1_wc\n")
        with open(wp, "a") as f:
            for (lo, hi), v in res.items():
                f.write(f"{commit}\t{a.mode}\t{a.bet}\t{lo}..{hi}\t{v['score']:.4f}\t{v['w0_uc']:.4f}\t{v['w1_uc']:.4f}"
                        f"\t{v['w2_uc']:.4f}\t{v['w3_uc']:.4f}\t{v['w1_wc']:.4f}\n")


if __name__ == "__main__":
    main()
