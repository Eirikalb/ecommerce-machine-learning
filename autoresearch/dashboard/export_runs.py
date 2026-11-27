"""Turn an autoresearch results.tsv into store documents for the live "Autoresearch Lab" dashboard.

Each run becomes one document in the dashboard's store collection `data/lab/<loop>`, with id r0001, r0002, ...
(the row number in results.tsv, so re-exporting is idempotent). Fields:

  run, commit, metric (the loop's primary score), status, description, peak_rss_gb, wall_s, at (optional),
  plus the loop's own extra columns (cand_recall for hm; w1_uc, w2_uc, ... for early).

Usage:
  python export_runs.py hm    path/to/results.tsv out_dir [--last N]
  python export_runs.py early path/to/results.tsv out_dir [--last N]

Writes out_dir/<loop>/r0001.json ... and prints one line per file. Pass the files to ArtifactData
(action "batch", op "set", collection "data/lab/<loop>", doc_id "r0001", file_path ...).
"""
import argparse
import csv
import json
import os
from datetime import datetime, timezone

METRIC = {"hm": "map12", "early": "mean_score", "early_wg": "mean_score", "early_dept": "mean_score", "hm_v2": "map12", "early_v2": "mean_score", "churn": "score", "images": "mean_score"}


TEXT = {"commit", "status", "description"}


def num(x, key=None):
    """Parse a TSV cell as a number when it is one; keep text columns (commit hashes like 9e5...) as text."""
    if key in TEXT:
        return x
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    if v != v or v in (float("inf"), float("-inf")):
        return x
    return int(v) if v.is_integer() and "." not in x else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loop", choices=sorted(METRIC))
    ap.add_argument("tsv")
    ap.add_argument("out_dir")
    ap.add_argument("--last", type=int, default=0, help="only export the last N rows")
    ap.add_argument("--stamp", action="store_true", help="add at=now to the exported rows")
    a = ap.parse_args()

    with open(a.tsv, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    start = max(0, len(rows) - a.last) if a.last else 0
    out = os.path.join(a.out_dir, a.loop)
    os.makedirs(out, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for i, r in enumerate(rows[start:], start + 1):
        doc = {k: num(v, k) for k, v in r.items() if k is not None}
        doc["run"] = i
        doc["metric"] = num(r[METRIC[a.loop]])
        doc["status"] = r["status"].strip()
        doc["description"] = r["description"].strip()
        if a.stamp:
            doc["at"] = now
        path = os.path.join(out, f"r{i:04d}.json")
        with open(path, "w") as f:
            json.dump(doc, f)
        print(path)


if __name__ == "__main__":
    main()
