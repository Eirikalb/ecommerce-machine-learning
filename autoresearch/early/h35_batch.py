"""E131b driver: window_dump.py with the holdout's design (--horizon 35 --min-group 10) for several models x windows.

Usage: python h35_batch.py <budget seconds> <job> [<job> ...]
job = <out dir>|<rev or ->|<EARLY_FLAGS or ->|<seed>|<windows, e.g. 0123456>
Runs the missing <out dir>/w<k>.npz one after another and stops starting new ones when fewer than 200 s of the budget
remain, so a call under `timeout` can simply be repeated to resume. Prints one line per dump.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = [("2019-06-01", "2019-08-01"), ("2019-08-01", "2019-10-01"), ("2019-10-01", "2019-12-01"),
       ("2019-12-01", "2020-02-01"), ("2020-02-01", "2020-04-01"), ("2020-04-01", "2020-06-01"),
       ("2020-06-01", "2020-08-01")]
budget = float(sys.argv[1])
t0 = time.time()
for job in sys.argv[2:]:
    out, rev, flags, seed, wins = job.split("|")
    for k in [int(c) for c in wins]:
        f = os.path.join(out, f"w{k}.npz")
        if os.path.exists(f):
            continue
        if time.time() - t0 > budget - 200:
            print(f"STOP budget, next {f}", flush=True)
            sys.exit(0)
        cmd = [sys.executable, os.path.join(HERE, "window_dump.py"), f, WIN[k][0], WIN[k][1], "--horizon", "35",
               "--min-group", "10"]
        if rev != "-":
            cmd += ["--rev", rev]
        env = [f"EARLY_SEED={seed}"] + ([f"EARLY_FLAGS={flags}"] if flags != "-" else [])
        cmd += ["--env"] + env
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or [""])[-1]
        print(f"{f} rc={r.returncode} {time.time() - t:.0f}s {last[:120]}", flush=True)
print("DONE", flush=True)
