"""E33: the inner check of HOLDOUT.md, applied to this loop's kept photo components.

Rule (program.md):
  1. Design pick on windows 0-3 (Jun 2019 - Jan 2020): the two-seed mean gain must clear a bar that rises with the
     number of variants n tried in the family, bar(n) = 0.004 + 0.001 * log2(n), and both seeds must be positive.
  2. Confirm once on windows 4-6 (Feb - Jul 2020, the COVID windows, never used for the pick): the two-seed mean gain
     must be > 0 and both seeds positive. The confirmed gain (windows 4-6 mean) is the unbiased size estimate.
  Score = units captured averaged over W = 1..3 (as eval_v2); W=0 (pre-launch units captured) is reported alongside
  and judged by the same rule.

Ladder on the current code (all switches via _OVERRIDE; nothing else changes):
  noimg   no photo features
  ridge   + the ViT-L/14 ridge photo score (img_score) in the pre-launch and day 1-3 models
  nomlp   + 8 PCA dims of the photo  (= the E10 recipe on ViT-L/14)
  full    + the photo + text MLP probe  (= a30e8be)
  robust  + the brand-robust switches (PROBE_DROP_WHITE, PCA dims off)
Usage: python inner_check.py run [--configs ...] [--seeds 0,1] [--budget 450] | report [--log-file path]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, ".inner_check")
NOIMG = {"E10": {"pca": 0, "score": False}, "E10_W0": {"pca": 0, "score": False}, "MLP": {"on": False}}
CONFIGS = {
    "noimg": NOIMG,
    "ridge": {"E10": {"pca": 0, "score": True}, "E10_W0": {"pca": 0, "score": True}, "MLP": {"on": False}},
    "nomlp": {"MLP": {"on": False}},
    "full": None,
    "robust": {"PROBE_DROP_WHITE": True, "E10": {"pca": 0}, "E10_W0": {"pca": 0}},
}
# component = (label, config with, config without, family size n at the time of the keep, family)
LADDER = [
    ("E10 photos (ridge + PCA 8)", "nomlp", "noimg", 16, "E10a-E10d, 16 variants up to the d53a95a keep"),
    ("ridge probe alone", "ridge", "noimg", 16, "same family"),
    ("PCA 8 on top of the ridge", "nomlp", "ridge", 16, "same family"),
    ("photo + text network", "full", "nomlp", 11, "E10f-E10n, 11 variants up to the E10n keep"),
    ("brand-robust switches", "robust", "full", 2, "E15c, E22b"),
]
DESIGN, CONFIRM = (0, 1, 2, 3), (4, 5, 6)

CHILD = r'''
import os, sys, json, runpy
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np
import early_prepare as ep, rolling_eval as rv
ep.load_split = rv.make_window_loader(ep, LO, HI)
cap = {}
ep.report = lambda p: cap.update(p)
runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__",
               init_globals={"_OVERRIDE": OVR} if OVR else None)
st = ep._STATE
y, ids, grp, sc = st["y_test"], st["test_ids"], st["groups"], st["scored"]
out = {}
for W in (0, 1, 2, 3):
    r = ep._evaluate_wg(ep._as_pred(cap[W], ids)[sc], y[sc], grp[sc])
    out[f"w{W}_uc"], out[f"w{W}_wc"] = r["units_captured"], r["winners_caught"]
out["score"] = (out["w1_uc"] + out["w2_uc"] + out["w3_uc"]) / 3
print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
'''


def run(configs, seeds, budget):
    sys.path.insert(0, HERE)
    from rolling_eval import WINDOWS_
    os.makedirs(OUTD, exist_ok=True)
    t0 = time.time()
    todo = [(c, s, w) for c in configs for s in seeds for w in range(7)
            if not os.path.exists(os.path.join(OUTD, f"{c}_s{s}_w{w}.json"))]
    print(f"{len(todo)} window runs to do", flush=True)
    for c, s, w in todo:
        if time.time() - t0 > budget:
            print("BUDGET stop; run again to resume", flush=True)
            return
        lo, hi = WINDOWS_[w]
        code = f"HERE = {HERE!r}\nLO = {lo!r}\nHI = {hi!r}\nOVR = {CONFIGS[c]!r}\n" + CHILD
        ts = time.time()
        for attempt in (1, 2):          # one retry: a busy machine can push a window past the harness time budget
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=480,
                               env={**os.environ, "EARLY_SEED": str(s)})
            line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
            if line:
                break
            kill = [x for x in r.stdout.splitlines() if x.startswith("BUDGET_KILL")]
            print(f"FAILED {c} s{s} w{w} (attempt {attempt}, {time.time() - ts:.0f}s): {kill or r.stderr[-600:]}",
                  flush=True)
            if time.time() - t0 > budget:
                return
        if not line:
            return
        res = json.loads(line[0][7:])
        json.dump(res, open(os.path.join(OUTD, f"{c}_s{s}_w{w}.json"), "w"))
        print(f"{c} seed {s} window {w}: score {res['score']:.4f} W0 {res['w0_uc']:.4f}  ({time.time() - ts:.0f}s)",
              flush=True)


def get(c, s, key):
    return np.array([json.load(open(os.path.join(OUTD, f"{c}_s{s}_w{w}.json")))[key] for w in range(7)])


def report(say, seeds=(0, 1)):
    say("E33: the inner check on this loop's photo components. Design pick on windows 0-3, bar(n) = 0.004 + 0.001 "
        "log2(n), two-seed mean and both seeds > 0; confirmation once on windows 4-6 (> 0 on the two-seed mean and on "
        "both seeds). Gains = with minus without, per seed (seeds " + ", ".join(map(str, seeds)) + ").")
    say("\n| Config | 7-window score, seed 0 / seed 1 | W0 units captured, seed 0 / seed 1 |")
    say("|---|---|---|")
    for c in CONFIGS:
        if all(os.path.exists(os.path.join(OUTD, f"{c}_s{s}_w6.json")) for s in seeds):
            say(f"| {c} | " + " / ".join(f"{get(c, s, 'score').mean():.4f}" for s in seeds) + " | "
                + " / ".join(f"{get(c, s, 'w0_uc').mean():.4f}" for s in seeds) + " |")
    out = []
    for metric, lab in (("score", "score (W1-3)"), ("w0_uc", "pre-launch units captured (W0)")):
        say(f"\nOn the {lab}:\n")
        say("| Component | n tried | bar | design gain, seed 0 / 1 (mean) | design pass | confirmed gain, seed 0 / 1 "
            "(mean) | confirm pass | still kept |")
        say("|---|---|---|---|---|---|---|---|")
        for name, cw, cwo, n, fam in LADDER:
            if not all(os.path.exists(os.path.join(OUTD, f"{c}_s{s}_w6.json")) for c in (cw, cwo) for s in seeds):
                continue
            g = [get(cw, s, metric) - get(cwo, s, metric) for s in seeds]
            d = [x[list(DESIGN)].mean() for x in g]
            k = [x[list(CONFIRM)].mean() for x in g]
            bar = 0.004 + 0.001 * np.log2(n)
            dp = np.mean(d) >= bar and min(d) > 0
            kp = np.mean(k) > 0 and min(k) > 0
            say(f"| {name} | {n} | {bar:.4f} | {d[0]:+.4f} / {d[1]:+.4f} ({np.mean(d):+.4f}) | {'yes' if dp else 'no'} "
                f"| {k[0]:+.4f} / {k[1]:+.4f} ({np.mean(k):+.4f}) | {'yes' if kp else 'no'} | "
                f"{'**yes**' if dp and kp else 'no'} |")
            out.append((metric, name, n, bar, d, k, dp, kp))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "report"])
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--budget", type=float, default=450)
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
            out.flush()
    if a.what == "run":
        run(a.configs.split(","), [int(x) for x in a.seeds.split(",")], a.budget)
    else:
        report(say)
    os._exit(0)
