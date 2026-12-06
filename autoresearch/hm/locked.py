"""Run one heavy job under a machine-wide lock, so two loops never run heavy jobs (full runs, seq_warm, big
analyses) at the same time on this 16 GB laptop.

usage: locked.py <log file> <script.py> [args...]
Writes "waiting for the machine lock" to <log file>, waits for ~/.cache/hm/full_run.lock, then runs <script> with
this interpreter, stdout and stderr appended to <log file>, and ends with "[exited N]". Start it in the background
and wait on it with wait_run.py <log file>, which treats "[exited" as finished. The lock is released when it exits.
"""
import fcntl
import os
import subprocess
import sys
import time

log, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]
lock = open(os.path.expanduser("~/.cache/hm/full_run.lock"), "a+")
with open(log, "w") as f:
    f.write(f"waiting for the machine lock ({time.strftime('%H:%M:%S')})\n")
    f.flush()
    fcntl.flock(lock, fcntl.LOCK_EX)
    f.write(f"lock acquired ({time.strftime('%H:%M:%S')})\n")
    f.flush()
    r = subprocess.run([sys.executable, script] + args, stdout=f, stderr=subprocess.STDOUT)
    f.write(f"[exited {r.returncode}]\n")
sys.exit(r.returncode)
