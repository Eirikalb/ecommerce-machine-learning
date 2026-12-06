"""Taste twins as a real (non-oracle) candidate source, on the week 2020-08-19..25.

For each customer who buys in the week, find their nearest "twins" among customers who bought something in the
28 days before the week, using only data from before the week, in two taste spaces:
  items: a truncated SVD (64 factors) of the customer x product matrix over the year before, purchases weighted by
         recency, so twins are people who bought the same specific products;
  style: shares of past purchases by product type, colour, department, index group, garment group and print, plus age.
Each twin's purchases in the 28 days before the week are pooled, weighted by similarity and recency, into a ranked
list. The list is scored on its own and against the current system's candidates (from ceiling_dump.py): how many
purchases does it find that the system's ~215 candidates miss? An oracle row uses the same twins' purchases during
the week itself, as a ceiling for the approach.

Aggregates only. Usage: .venv/bin/python -I autoresearch/hm/ceiling_twins.py [week] > ceiling_twins_<week>.txt
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds

D = os.path.expanduser("~/.cache/hm")
W = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2020-08-19")
WE = W + pd.Timedelta(days=7)
tag = W.strftime("%m%d")
K, NTWIN, NLIST, RECENT = 12, 200, 50, 28
T0 = time.time()
log = lambda s: print(f"{s}  ({time.time() - T0:.0f}s)", flush=True)   # noqa: E731

tx = pd.read_parquet(os.path.join(D, "transactions.parquet"), columns=["t_dat", "cid", "article_id"],
                     filters=[("t_dat", ">=", W - pd.Timedelta(days=365)), ("t_dat", "<", WE)])
art = pd.read_parquet(os.path.join(D, "articles.parquet")).set_index("article_id")
cus = pd.read_parquet(os.path.join(D, "customers.parquet"), columns=["cid", "age"]).set_index("cid")
truth = tx[tx["t_dat"] >= W][["cid", "article_id"]].drop_duplicates().reset_index(drop=True)
hist = tx[tx["t_dat"] < W].copy()
week = tx[tx["t_dat"] >= W]
del tx
targets = np.sort(truth["cid"].unique())
pool = np.sort(hist.loc[hist["t_dat"] >= W - pd.Timedelta(days=RECENT), "cid"].unique())
custs = pd.Index(np.union1d(hist["cid"].unique(), targets))
items = pd.Index(np.sort(np.union1d(hist["article_id"].unique(), week["article_id"].unique())))
log(f"week {W.date()}: {len(targets):,} buyers; twin pool: {len(pool):,} customers who bought in the {RECENT} days before")

# ---------------------------------------------------------------- taste spaces
hist["w"] = np.exp(-(W - hist["t_dat"]).dt.days.to_numpy() / 90.0).astype("float32")
g = hist.groupby(["cid", "article_id"])["w"].sum().reset_index()
M = sp.csr_matrix((np.log1p(g["w"].to_numpy()).astype("float32"), (custs.get_indexer(g["cid"]), items.get_indexer(g["article_id"]))),
                  shape=(len(custs), len(items)))
idf = np.log(len(custs) / (1 + np.asarray((M > 0).sum(axis=0)).ravel())).astype("float32")
M = M.multiply(idf).tocsr()
U, s, _ = svds(M, k=64)
Z_items = (U * s).astype("float32")
log("items space: SVD of the customer x product matrix done")

blocks = []
for col in ("product_type_name", "colour_group_name", "department_name", "index_group_name", "garment_group_name",
            "graphical_appearance_name"):
    codes, uniq = pd.factorize(art.loc[hist["article_id"], col].to_numpy())
    B = sp.csr_matrix((hist["w"].to_numpy(), (custs.get_indexer(hist["cid"]), codes)), shape=(len(custs), len(uniq)))
    B = B.multiply(1 / np.sqrt(np.asarray(B.multiply(B).sum(axis=1)).ravel() + 1e-9)[:, None])
    blocks.append(sp.csr_matrix(B))
age = cus["age"].reindex(custs).fillna(cus["age"].median()).to_numpy()
blocks.append(sp.csr_matrix(np.eye(8, dtype="float32")[np.clip(((age - 16) // 7).astype(int), 0, 7)]))
Z_style = sp.hstack(blocks).tocsr().astype("float32")
log("style space built")


def norm(Z):
    if sp.issparse(Z):
        return Z.multiply(1 / np.sqrt(np.asarray(Z.multiply(Z).sum(axis=1)).ravel() + 1e-9)[:, None]).tocsr()
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)


# pooled signals: the pool's purchases in the 28 days before the week (decayed), and during the week (oracle)
pidx = pd.Index(pool)
rec = hist[hist["t_dat"] >= W - pd.Timedelta(days=RECENT)]
rw = np.exp(-(W - rec["t_dat"]).dt.days.to_numpy() / 14.0).astype("float32")
R = sp.csr_matrix((rw, (pidx.get_indexer(rec["cid"]), items.get_indexer(rec["article_id"]))), shape=(len(pool), len(items)))
wk = week[week["cid"].isin(pidx)][["cid", "article_id"]].drop_duplicates()
R_or = sp.csr_matrix((np.ones(len(wk), dtype="float32"), (pidx.get_indexer(wk["cid"]), items.get_indexer(wk["article_id"]))),
                     shape=(len(pool), len(items)))
gpop = np.asarray(R.sum(axis=0)).ravel()

tset = truth.groupby("cid")["article_id"].apply(lambda s: set(items.get_indexer(s)))
m = truth.groupby("cid").size()
sys_c = pd.read_parquet(os.path.join(D, "ceiling", f"cands_{tag}.parquet"), columns=["cid", "article_id"])
sys_set = set(zip(sys_c["cid"].to_numpy().tolist(), items.get_indexer(sys_c["article_id"]).tolist()))
del sys_c


def evaluate(Z, name):
    Z = norm(Z)
    tz = Z[custs.get_indexer(targets)]
    pz = Z[custs.get_indexer(pool)]
    has_hist = np.asarray(abs(tz).sum(axis=1)).ravel() > 0
    stats = {"ap": [], "hits50": 0, "uniq50": 0, "ap_or": [], "lift": []}
    for st in range(0, len(targets), 500):
        blk = targets[st:st + 500]
        S = tz[st:st + 500] @ pz.T
        S = S.toarray() if sp.issparse(S) else S
        self_ix = pidx.get_indexer(blk)
        ok = self_ix >= 0
        S[np.arange(len(blk))[ok], self_ix[ok]] = -np.inf                       # never yourself
        top = np.argpartition(-S, NTWIN, axis=1)[:, :NTWIN]
        sim = np.maximum(np.take_along_axis(S, top, axis=1), 0)
        Nb = sp.csr_matrix((sim.ravel(), (np.repeat(np.arange(len(blk)), NTWIN), top.ravel())), shape=(len(blk), len(pool)))
        for Rm, key in ((R, "real"), (R_or, "oracle")):
            Cm = (Nb @ Rm).tocsr()
            for i, c in enumerate(blk):
                if not has_hist[st + i]:
                    if key == "real":
                        stats["ap"].append(0.0)
                    else:
                        stats["ap_or"].append(0.0)
                    continue
                s_, e_ = Cm.indptr[i], Cm.indptr[i + 1]
                idx = Cm.indices[s_:e_][np.argsort(-(Cm.data[s_:e_] + 1e-6 * gpop[Cm.indices[s_:e_]]))[:NLIST]]
                own = tset[c]
                hits = np.array([j in own for j in idx[:K]], dtype=float)
                ap = (np.cumsum(hits) / np.arange(1, len(hits) + 1) * hits).sum() / min(m[c], K) if len(hits) else 0.0
                if key == "real":
                    stats["ap"].append(ap)
                    h50 = [j for j in idx if j in own]
                    stats["hits50"] += len(h50)
                    stats["uniq50"] += sum((c, j) not in sys_set for j in h50)
                else:
                    stats["ap_or"].append(ap)
    n = len(truth)
    print(f"\n  {name}: twins = {NTWIN} nearest recent buyers; list = their pooled purchases from the {RECENT} days before")
    print(f"    MAP@12 of the twin list on its own:                         {np.mean(stats['ap']):.4f}")
    print(f"    purchases found in the twin list's top {NLIST}:                  {stats['hits50'] / n:.3f}")
    print(f"    ... of which the system's ~215 candidates missed:            {stats['uniq50'] / n:.3f}")
    print(f"    ORACLE, the same twins' purchases during the week: MAP@12    {np.mean(stats['ap_or']):.4f}")
    log("    done")


# the plain baseline every twin list must beat: the pool's most bought products of the last 28 days, same for all
top_pop = np.argsort(-gpop)[:NLIST]
pop_hits = sum(len(tset[c] & set(top_pop.tolist())) for c in targets)
pop_uniq = sum(sum((c, j) not in sys_set for j in tset[c] & set(top_pop.tolist())) for c in targets)
print(f"\n  baseline, the {NLIST} most bought products of the last {RECENT} days for everyone: found {pop_hits / len(truth):.3f}"
      f" of purchases, {pop_uniq / len(truth):.3f} missed by the system")
evaluate(Z_items, "items space")
evaluate(Z_style, "style space")
