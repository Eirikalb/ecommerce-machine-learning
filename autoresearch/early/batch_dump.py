"""Run many window_dump.py jobs one after another (each in its own process), skipping outputs that exist, and stop
before a time budget so the call can simply be repeated to resume.

Usage: python batch_dump.py <out dir> --groups G1 G2 --weeks 0 2 4 --windows 0 1 2 [--budget 540]
Job = (group, weeks, window) -> <out dir>/<group>_k<weeks>_w<window>.npz, run with EARLY_DROP_GROUP=<group> and
EARLY_ONBOARD_WEEKS=<weeks> (0 = the brand was never sold, as E29).
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rolling_eval import WINDOWS_  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--groups", nargs="+", required=True)
ap.add_argument("--weeks", nargs="+", type=int, required=True)
ap.add_argument("--windows", nargs="+", type=int, required=True)
ap.add_argument("--budget", type=float, default=540)
ap.add_argument("--data", default="")          # E72: data folder (e.g. the Villoid replica)
ap.add_argument("--flags", default="")         # E72: EARLY_FLAGS switch overrides; then --groups is a name tag
ap.add_argument("--min-group", default="30")
ap.add_argument("--online-target", action="store_true")   # E87
ap.add_argument("--rollout", action="store_true")         # E89
a = ap.parse_args()
t0 = time.time()
jobs = [(g, k, w) for g in a.groups for k in a.weeks for w in a.windows]
extra = (["--data", a.data] if a.data else []) + ["--min-group", a.min_group] + \
    (["--online-target"] if a.online_target else []) + (["--rollout"] if a.rollout else [])
done = 0
for g, k, w in jobs:
    out = os.path.join(a.out, f"{g.lower()}_k{k}_w{w}.npz")
    if os.path.exists(out):
        done += 1
        continue
    if time.time() - t0 > a.budget - 130:      # a job takes up to ~2 minutes
        break
    lo, hi = WINDOWS_[w]
    env = [f"EARLY_FLAGS={a.flags}"] if a.flags else [f"EARLY_DROP_GROUP={g}", f"EARLY_ONBOARD_WEEKS={k}"]
    r = subprocess.run([sys.executable, os.path.join(HERE, "window_dump.py"), out, lo, hi] + extra + ["--env"] + env,
                       capture_output=True, text=True, timeout=400)
    print(r.stdout.strip() or f"FAILED {out}: {r.stderr[-300:]}", flush=True)
    done += os.path.exists(out)
print(f"{done}/{len(jobs)} jobs done, {time.time() - t0:.0f}s")
