"""Find autoresearch rows not yet on the dashboard and prepare them for one ArtifactData batch.

  python sync.py plan     -> exports unsynced rows to JSON files and prints the batch `writes` (max 50) as JSON
  python sync.py commit   -> records the last planned rows as synced (run only after the batch succeeded)

State lives in ~/.cache/hm/dashboard_sync.json: {collection: [doc ids already on the dashboard]}.
Doc ids are the row number in each results file (r0001...), so a row is never pushed twice.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_runs import METRIC, num  # noqa: E402

REPO = "/Users/eirikalb/git/ecommerce-machine-learning"
WT = f"{REPO}/.claude/worktrees"
SOURCES = [  # (loop, results file, store collection)
    ("images", f"{WT}/images-nov27-a4fde0/autoresearch/early/results_img.tsv", "data/lab/images"),
    ("churn", f"{WT}/churn-nov27-f4a396/autoresearch/churn/results.tsv", "data/lab/churn"),
    ("early_v2", f"{WT}/early-nov26-a211d2/autoresearch/early/results_v2.tsv", "data/lab/early_v2"),
    ("hm_v2", f"{WT}/hm-nov26-34a122/autoresearch/hm/results_v2.tsv", "data/lab/hm_v2"),
    ("hm", f"{WT}/hm-nov26-34a122/autoresearch/hm/results.tsv", "data/lab/hm"),
    ("early", f"{WT}/early-nov26-a211d2/autoresearch/early/results.tsv", "data/lab/early"),
    ("early_wg", f"{WT}/early-nov26-a211d2/autoresearch/early/results_wg.tsv", "data/lab/early_wg"),
    ("early_dept", f"{WT}/early-nov26-a211d2/autoresearch/early/results_dept.tsv", "data/lab/early_dept"),
]
STATE = os.path.expanduser("~/.cache/hm/dashboard_sync.json")
OUT = os.path.expanduser("~/.cache/hm/dashboard_sync")
PENDING = os.path.join(OUT, "pending.json")
MAX = 50


def load(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    head = lines[0].split("\t")
    return [dict(zip(head, l.split("\t"))) for l in lines[1:]]


def plan():
    state = load(STATE, {})
    writes = []
    for loop, path, coll in SOURCES:
        done = set(state.get(coll, []))
        for i, r in enumerate(rows(path), 1):
            doc_id = f"r{i:04d}"
            if doc_id in done or len(writes) >= MAX:
                continue
            doc = {k: num(v, k) for k, v in r.items()}
            doc.update(run=i, metric=num(r[METRIC[loop]]), status=r["status"].strip(), description=r["description"].strip())
            fp = os.path.join(OUT, loop, f"{doc_id}.json")
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, "w") as f:
                json.dump(doc, f)
            writes.append({"op": "set", "collection": coll, "doc_id": doc_id, "file_path": fp})
    os.makedirs(OUT, exist_ok=True)
    with open(PENDING, "w") as f:
        json.dump(writes, f)
    print(json.dumps(writes))
    print(f"# {len(writes)} new rows", file=sys.stderr)


def commit():
    state = load(STATE, {})
    for w in load(PENDING, []):
        state.setdefault(w["collection"], [])
        if w["doc_id"] not in state[w["collection"]]:
            state[w["collection"]].append(w["doc_id"])
    with open(STATE, "w") as f:
        json.dump(state, f)
    os.remove(PENDING)
    print({k: len(v) for k, v in state.items()})


if __name__ == "__main__":
    {"plan": plan, "commit": commit}[sys.argv[1]]()
