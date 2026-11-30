"""Block until no process whose command line contains a marker (default `kaggle_sub`) is running, or max_secs passes.
Read-only (`ps`). Exit 0 when quiet, 1 when still busy.

usage: wait_quiet.py [marker=kaggle_sub] [max_secs=540]
"""
import subprocess
import sys
import time

marker = sys.argv[1] if len(sys.argv) > 1 else "kaggle_sub"
max_secs = float(sys.argv[2]) if len(sys.argv) > 2 else 540
t0 = time.monotonic()
while True:
    out = subprocess.run(["ps", "-axo", "pid,etime,command"], capture_output=True, text=True).stdout
    hits = [l for l in out.splitlines() if marker in l and "wait_quiet.py" not in l]
    if not hits:
        print(f"quiet: no '{marker}' process")
        sys.exit(0)
    if time.monotonic() - t0 > max_secs:
        print(f"busy: {len(hits)} '{marker}' process(es), e.g. {hits[0][:150]}")
        sys.exit(1)
    time.sleep(30)
