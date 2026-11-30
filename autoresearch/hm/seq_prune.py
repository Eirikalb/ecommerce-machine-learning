"""Delete SASRec snapshot files (~150 MB each) whose config prefix is not in the keep list. They are a regenerable
cache written by this loop (hm_seq_model.DISK_DIR); nothing else lives in that folder.

usage: seq_prune.py <config prefix to keep> [more prefixes ...]
e.g.   seq_prune.py v1_L32_d96_e4_b365_bs1024_n2048
"""
import os
import sys

import hm_seq_model as M

if __name__ == "__main__":
    keep = sys.argv[1:]
    assert keep, "give at least one prefix to keep"
    freed = 0
    for f in sorted(os.listdir(M.DISK_DIR)):
        if f.endswith(".pt") and not any(f.startswith(k) for k in keep):
            p = os.path.join(M.DISK_DIR, f)
            freed += os.path.getsize(p)
            os.remove(p)
            print("removed", f)
    print(f"freed {freed / 1e9:.1f} GB; kept {len(os.listdir(M.DISK_DIR))} files")
