"""Print W=0 (pre-launch) units captured and winners caught from the most recent full eval_v2 run (cache files).

Usage: python w0_stats.py [n newest cache files, default 7]
Winners caught at W=0 = the winner rate of the model's predicted top 10% (both sets have the same size).
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 7
files = sorted(glob.glob(os.path.join(HERE, ".eval_v2_cache", "*.json")), key=os.path.getmtime)[-n:]
rows = sorted((os.path.basename(f).split("_", 1)[1], json.load(open(f))) for f in files)
for name, r in rows:
    print(f"{name}: w0_uc {r['w0_uc']:.4f}  w0_wc {r['w0_wc']:.4f}  w1_wc {r['w1_wc']:.4f}")
print(f"mean: w0_uc {sum(r['w0_uc'] for _, r in rows) / len(rows):.4f}  "
      f"w0_wc {sum(r['w0_wc'] for _, r in rows) / len(rows):.4f}")
