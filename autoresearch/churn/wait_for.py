"""Wait until a text file contains a marker (or any of the failure markers), then print the file.
usage: wait_for.py <file> [marker] [max_seconds]"""
import sys
import time

path = sys.argv[1]
marker = sys.argv[2] if len(sys.argv) > 2 else "wall_seconds"
limit = float(sys.argv[3]) if len(sys.argv) > 3 else 570
t0 = time.time()
txt = ""
while time.time() - t0 < limit:
    try:
        txt = open(path).read()
    except OSError:
        txt = ""
    if marker in txt or "BUDGET_KILL" in txt or "CRASH" in txt or "Traceback" in txt:
        break
    time.sleep(5)
print(txt)
print(f"[wait_for: {time.time() - t0:.0f}s, found={marker in txt}]")
