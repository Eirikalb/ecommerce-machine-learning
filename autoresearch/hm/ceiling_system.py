"""Ceiling analysis, step 3: where the current system's misses are. Reads the files ceiling_dump.py saved.

  A. Every purchase of the week, split by what happened to it: never sold before, ranked in the 12, found but ranked
     lower, or not found, and for the last group how close the candidates came (same style, same type and colour).
  B. The sequence model's rank of each purchase among the whole recent catalogue: would more candidates help?
  C. Recall and top-12 rate sliced by customer and by product.
  D. The taste-twin oracle again, with the sequence model's own customer vectors as the taste space.

Outputs aggregates only. Usage: .venv/bin/python -I autoresearch/hm/ceiling_system.py [week] > ceiling_system_<week>.txt
"""
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

D = os.path.expanduser("~/.cache/hm")
C = os.path.join(D, "ceiling")
W = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2020-08-19")
tag = W.strftime("%m%d")
K = 12
pd.set_option("display.width", 200)
fmt = lambda v: f"{v:.3f}"   # noqa: E731

cands = pd.read_parquet(os.path.join(C, f"cands_{tag}.parquet"))
truth = pd.read_parquet(os.path.join(C, f"truth_{tag}.parquet"))
preds = pd.read_parquet(os.path.join(C, f"preds_{tag}.parquet"))
art = pd.read_parquet(os.path.join(D, "articles.parquet")).set_index("article_id")
cus = pd.read_parquet(os.path.join(D, "customers.parquet")).set_index("cid")
tx = pd.read_parquet(os.path.join(D, "transactions.parquet"), filters=[("t_dat", "<", W)])

cands["rank"] = cands.groupby("cid")["score"].rank(ascending=False, method="first")
t = truth.merge(cands[["cid", "article_id", "rank"]], on=["cid", "article_id"], how="left")
first = tx.groupby("article_id")["t_dat"].min()
t["never_sold"] = ~t["article_id"].isin(first.index)
t["in_cands"] = t["rank"].notna()
t["top12"] = t["rank"] <= K
print(f"week {W.date()}: {len(t):,} purchases by {t['cid'].nunique():,} buyers; "
      f"{len(cands):,} candidates ({len(cands) / cands['cid'].nunique():.0f} per buyer)")

# ---------------------------------------------------------------- A. waterfall
for col in ("product_code", "product_type_name", "colour_group_name", "department_name"):
    t[col] = art.loc[t["article_id"], col].to_numpy()
cc = cands[["cid", "article_id", "rank"]].copy()
for col in ("product_code", "product_type_name", "colour_group_name"):
    cc[col] = art.loc[cc["article_id"], col].to_numpy()
p12 = preds.copy()
for col in ("product_code", "product_type_name", "colour_group_name"):
    p12[col] = art.loc[p12["article_id"], col].to_numpy()


def has(frame, keys, name):
    k = frame[["cid"] + keys].drop_duplicates().assign(**{name: True})
    return t.merge(k, on=["cid"] + keys, how="left")[name].fillna(False).astype(bool).to_numpy()


t["style_in_cands"] = has(cc, ["product_code"], "a")
t["typecol_in_cands"] = has(cc, ["product_type_name", "colour_group_name"], "b")
t["style_in_12"] = has(p12, ["product_code"], "c")
t["type_in_12"] = has(p12, ["product_type_name"], "d")
past = tx[["cid", "article_id"]].drop_duplicates()
past["product_type_name"] = art.loc[past["article_id"], "product_type_name"].to_numpy()
t["type_bought_before"] = has(past, ["product_type_name"], "e")
t["any_history"] = t["cid"].isin(past["cid"].unique())


def share(mask):
    return mask.sum() / len(t)


print("\nA. Where every purchase of the week ended up (share of all purchases)")
rows = [("never sold before the week: no history-based system can find it", t["never_sold"]),
        ("in the 12 (a hit)", t["top12"]),
        ("found, ranked 13-50", t["in_cands"] & (t["rank"] > 12) & (t["rank"] <= 50)),
        ("found, ranked below 50", t["in_cands"] & (t["rank"] > 50))]
miss = ~t["in_cands"] & ~t["never_sold"]
rows += [("not found; another colour of the same style was a candidate", miss & t["style_in_cands"]),
         ("not found; a product of the same type and colour was a candidate", miss & ~t["style_in_cands"] & t["typecol_in_cands"]),
         ("not found; nothing as close, but a type the customer bought before", miss & ~t["style_in_cands"] & ~t["typecol_in_cands"] & t["type_bought_before"]),
         ("not found; a type the customer never bought before (or no history)", miss & ~t["style_in_cands"] & ~t["typecol_in_cands"] & ~t["type_bought_before"])]
for name, mk in rows:
    print(f"  {share(mk):6.3f}  {name}")
print(f"  hits where the 12 held the same style (any colour) : {share(t['style_in_12']):.3f} of purchases")
print(f"  purchases whose product type was somewhere in the 12: {share(t['type_in_12']):.3f}")

# ---------------------------------------------------------------- B. the sequence model over the whole catalogue
print("\nB. The sequence model's rank of each purchase among every product sold in the 28 days before the week "
      f"({int(t['n_active28'].iloc[0]):,} products)")
r = t.loc[~t["never_sold"], "seq_rank28"]
print("  share of purchases (excluding never-sold) within the model's top K:")
print("  " + "   ".join(f"K={k:,}: {(r <= k).mean():.3f}" for k in (12, 40, 100, 215, 500, 1000, 2000, 5000)))
print(f"  median rank of a purchase: {r.median():,.0f} of {int(t['n_active28'].iloc[0]):,}; "
      f"for purchases the system missed: {t.loc[miss, 'seq_rank28'].median():,.0f}")
nf = t["in_cands"]
print(f"  found purchases: median sequence rank {t.loc[nf, 'seq_rank28'].median():,.0f}")

# ---------------------------------------------------------------- C. slices
print("\nC. Slices: share of purchases, share found by the candidates, share in the 12")
last = tx.groupby("cid")["t_dat"].max()
n365 = tx[tx["t_dat"] >= W - pd.Timedelta(days=365)].groupby("cid").size()
onl = tx.assign(o=tx["sales_channel_id"] == 2).groupby("cid")["o"].mean()
t["days_since"] = pd.cut((W - t["cid"].map(last)).dt.days.fillna(9999), [0, 8, 29, 91, 366, 1e9],
                         labels=["<=7 days", "8-28", "29-90", "91-365", "over a year or new"], right=False)
t["n365"] = pd.cut(t["cid"].map(n365).fillna(0), [0, 1, 6, 21, 51, 1e9], labels=["0", "1-5", "6-20", "21-50", "51+"], right=False)
t["age"] = pd.cut(t["cid"].map(cus["age"]), [0, 25, 35, 50, 200], labels=["<25", "25-34", "35-49", "50+"], right=False)
t["club"] = t["cid"].map(cus["club_member_status"]).fillna("unknown")
t["online"] = pd.cut(t["cid"].map(onl).fillna(-1), [-2, 0, 0.5, 1.01], labels=["no history", "mostly store", "mostly online"], right=False)
nb = t.groupby("cid").size()
t["basket"] = pd.cut(t["cid"].map(nb), [1, 2, 4, 9, 1e9], labels=["1 item", "2-3", "4-8", "9+"], right=False)
t["index_group"] = art.loc[t["article_id"], "index_group_name"].to_numpy()
t["product_group"] = art.loc[t["article_id"], "product_group_name"].to_numpy()
t["a_age"] = pd.cut((W - t["article_id"].map(first)).dt.days.fillna(-1), [-2, 0, 8, 29, 91, 1e9],
                    labels=["never sold", "<=7 days", "8-28", "29-90", "91+"], right=False)
t["new_type"] = np.where(~t["any_history"], "no history", np.where(t["type_bought_before"], "type bought before", "new type"))
wk = tx[tx["t_dat"] >= W - pd.Timedelta(days=7)].groupby("article_id")["cid"].nunique()
t["item_pop"] = pd.cut(t["article_id"].map(wk).fillna(0), [0, 1, 10, 100, 1000, 1e9],
                       labels=["0 buyers last week", "1-9", "10-99", "100-999", "1000+"], right=False)
for col in ("days_since", "n365", "basket", "online", "age", "club", "new_type", "a_age", "item_pop", "index_group",
            "product_group"):
    g = t.groupby(col, observed=True).agg(share=("cid", "size"), found=("in_cands", "mean"), top12=("top12", "mean"))
    g["share"] = g["share"] / len(t)
    g = g[g["share"] >= 0.005].sort_values("share", ascending=False)
    print(f"\n  by {col}:\n" + g.to_string(float_format=fmt))

# ---------------------------------------------------------------- D. taste twins in the sequence model's space
print("\nD. ORACLE: the 1,000 nearest taste twins' purchases this week, with twins found by the sequence model's own "
      "customer vectors")
H = np.load(os.path.join(C, f"hvec_{tag}.npy"))
hc = np.load(os.path.join(C, f"hcid_{tag}.npy"))
H = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-9)
buyers = hc
bidx = pd.Index(buyers)
tt = truth[truth["cid"].isin(bidx)]
items = pd.Index(np.sort(tt["article_id"].unique()))
P = sp.csr_matrix((np.ones(len(tt), dtype="float32"), (bidx.get_indexer(tt["cid"]), items.get_indexer(tt["article_id"]))),
                  shape=(len(buyers), len(items)))
gpop = np.asarray(P.sum(axis=0)).ravel()
m = tt.groupby("cid").size().reindex(buyers).to_numpy()
aps = {n: [] for n in (10, 100, 1000)}
for st in range(0, len(buyers), 2000):
    S = H[st:st + 2000] @ H.T
    S[np.arange(S.shape[0]), np.arange(st, st + S.shape[0])] = -np.inf
    top = np.argpartition(-S, 1000, axis=1)[:, :1000]
    top = np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, axis=1), axis=1), axis=1)
    for n in aps:
        rows = np.repeat(np.arange(S.shape[0]), n)
        Cm = (sp.csr_matrix((np.ones(len(rows), dtype="float32"), (rows, top[:, :n].ravel())), shape=(S.shape[0], len(buyers))) @ P).tocsr()
        for i in range(Cm.shape[0]):
            s, e = Cm.indptr[i], Cm.indptr[i + 1]
            idx = Cm.indices[s:e][np.argsort(-(Cm.data[s:e] + 1e-6 * gpop[Cm.indices[s:e]]))[:K]]
            own = set(P.indices[P.indptr[st + i]:P.indptr[st + i + 1]])
            hits = np.array([j in own for j in idx], dtype=float)
            aps[n].append((np.cumsum(hits) / np.arange(1, len(hits) + 1) * hits).sum() / min(m[st + i], K) if len(hits) else 0.0)
for n, v in aps.items():
    print(f"  {n:>5,} twins: MAP@12 {np.mean(v):.4f}")
print(f"\n  for comparison, the system on this week: MAP@12 "
      f"{(lambda l: l)(np.nan) if False else ''}", end="")
pp = preds.merge(truth.assign(hit=1), on=["cid", "article_id"], how="left").fillna({"hit": 0}).sort_values(["cid", "pos"])
pp["cum"] = pp.groupby("cid")["hit"].cumsum()
pp["p"] = np.where(pp["hit"] > 0, pp["cum"] / (pp["pos"] + 1), 0)
mm = truth.groupby("cid").size()
print(f"{(pp.groupby('cid')['p'].sum() / np.minimum(mm, K).reindex(pp.groupby('cid')['p'].sum().index)).reindex(mm.index).fillna(0).mean():.4f}")
