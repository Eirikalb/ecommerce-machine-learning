"""Block until a run log shows a final result (or max_secs passes), then print the summary lines.

usage: wait_run.py <log file> [max_secs=570]
Exit 0 when the run finished (map12 / BUDGET_KILL / Traceback seen), 1 when still running at max_secs."""
import re
import sys
import time

path = sys.argv[1]
max_secs = float(sys.argv[2]) if len(sys.argv) > 2 else 570
pat = re.compile(r"^(map12|cand_recall|wall_seconds|peak_rss_gb|week_map12|BUDGET_KILL|Traceback|\w*Error)")
t0 = time.monotonic()
while True:
    try:
        with open(path, errors="replace") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        lines = []
    done = any(l.startswith(("map12:", "BUDGET_KILL", "Traceback", "warm done", "[exited")) for l in lines)
    if done or time.monotonic() - t0 > max_secs:
        hits = [l for l in lines if pat.match(l)]
        print("\n".join(hits[-40:]) if hits else "(no result lines yet)")
        print("last:", lines[-1][:200] if lines else "(empty)")
        print("DONE" if done else "RUNNING")
        sys.exit(0 if done else 1)
    time.sleep(10)
