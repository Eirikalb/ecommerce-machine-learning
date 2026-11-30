"""E126b: photo / text embedding coverage of the test launches, the 7 windows against the Aug 2020 holdout.

Usage: python emb_coverage.py <out markdown> <holdout npz> <window dump pattern with {}> (e.g. diag_e18/win{}.npz)
Per set of launches: share with a row in each embedding file; among those, share with a near-zero norm (< 0.5; the
files are L2-normalised) and share whose vector is shared by 3+ articles in the file (a default or placeholder
image). Scored launches only (departments with 10+ articles for the holdout, the dump's own scored flag for windows).
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT, HO, PAT = sys.argv[1:4]
C = os.path.expanduser("~/.cache/hm")
FILES = {"photo ViT-L/14": "clip_vitl14.parquet", "photo ViT-B/32": "clip_vitb32.parquet",
         "text ViT-B/32": "clip_text_vitb32.parquet"}
RNG = np.random.default_rng(0)
emb = {}
for lab, fn in FILES.items():
    t = pq.read_table(os.path.join(C, fn))
    aid = t.column("article_id").to_numpy().astype(np.int64)
    cols = [c for c in t.column_names if c != "article_id"]
    v = RNG.normal(size=len(cols))
    dot = np.zeros(len(aid))
    nrm = np.zeros(len(aid))
    for j, c in enumerate(cols):
        x = t.column(c).to_numpy().astype(np.float64)
        dot += x * v[j]
        nrm += x * x
    del t
    key = pd.Series(np.round(dot, 6))
    dup = key.map(key.value_counts()).values >= 3
    emb[lab] = pd.DataFrame({"norm": np.sqrt(nrm), "dup": dup}, index=aid)
sets = []
for w in range(7):
    z = np.load(PAT.format(w), allow_pickle=True)
    sets.append((f"window {w}", z["ids"][z["scored"]]))
z = np.load(HO, allow_pickle=True)
vc = pd.Series(z["grp"]).value_counts()
keep = pd.Series(z["grp"]).map(vc).values >= 10
sets.append(("Aug 2020 holdout", z["ids"][keep]))
lines = ["# E126b: embedding coverage of scored test launches", "",
         "| launches | n | " + " | ".join(f"{k}: present / low norm / shared vector" for k in FILES) + " |",
         "|---|---|" + "---|" * len(FILES)]
for lab, ids in sets:
    cells = []
    for k in FILES:
        e = emb[k].reindex(ids)
        pres = e["norm"].notna()
        cells.append(f"{100 * pres.mean():.1f}% / {100 * (e.loc[pres, 'norm'] < 0.5).mean():.1f}% / "
                     f"{100 * e.loc[pres, 'dup'].mean():.1f}%")
    lines.append(f"| {lab} | {len(ids)} | " + " | ".join(cells) + " |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
