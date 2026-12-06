"""Ceiling analysis, step 2: upper bounds that need only the purchase log.

For the week 2020-08-19..25 it asks how well a list of 12 could do if we knew things no real system knows:
  - the week's own best sellers (one list for everyone, or one per age band);
  - which kinds of product each customer buys that week (product type, type and colour, department, style);
  - what each customer's closest "taste twins" buy that week, for twins found from a style profile of past purchases.
Each oracle is an upper bound for a family of real methods: a persona model cannot beat the persona oracle.
It also measures how far each purchase is from the customer's own history.

Outputs aggregates only. Usage: .venv/bin/python -I autoresearch/hm/ceiling_oracles.py [week] > ceiling_oracles.txt
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

D = os.path.expanduser("~/.cache/hm")
W = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2020-08-19")
WE = W + pd.Timedelta(days=7)
K = 12
T0 = time.time()

tx = pd.read_parquet(os.path.join(D, "transactions.parquet"), columns=["t_dat", "cid", "article_id"],
                     filters=[("t_dat", "<", WE)])
art = pd.read_parquet(os.path.join(D, "articles.parquet")).set_index("article_id")
cus = pd.read_parquet(os.path.join(D, "customers.parquet"), columns=["cid", "age"]).set_index("cid")
truth = tx[tx["t_dat"] >= W][["cid", "article_id"]].drop_duplicates().reset_index(drop=True)
hist = tx[tx["t_dat"] < W]
del tx
buyers = np.sort(truth["cid"].unique())
m = truth.groupby("cid").size()
print(f"week {W.date()}: {len(buyers):,} buyers, {len(truth):,} (customer, product) purchases, "
      f"{truth['article_id'].nunique():,} distinct products")


def score(lists, name):
    """lists: DataFrame cid, pos (0-based), article_id. MAP@12 over all buyers and recall of the week's purchases."""
    l = lists[lists["pos"] < K].merge(truth.assign(hit=1), on=["cid", "article_id"], how="left")
    l["hit"] = l["hit"].fillna(0)
    l = l.sort_values(["cid", "pos"])
    l["cum"] = l.groupby("cid")["hit"].cumsum()
    l["p"] = np.where(l["hit"] > 0, l["cum"] / (l["pos"] + 1), 0.0)
    ap = l.groupby("cid")["p"].sum() / np.minimum(m, K).reindex(l["cid"].unique()).to_numpy()
    mapk = ap.reindex(buyers).fillna(0).mean()
    rec = l["hit"].sum() / len(truth)
    print(f"  {name:<62s} MAP@12 {mapk:.4f}   share of purchases in the 12: {rec:.3f}")
    return mapk


def same_for_all(items):
    return pd.DataFrame({"cid": np.repeat(buyers, K), "pos": np.tile(np.arange(K), len(buyers)),
                         "article_id": np.tile(np.asarray(items[:K]), len(buyers))})


# ---------------------------------------------------------------- 1. how concentrated are the week's purchases?
print("\n1. One list for everyone")
wk_pop = truth.groupby("article_id")["cid"].nunique().sort_values(ascending=False)
lw = hist[hist["t_dat"] >= W - pd.Timedelta(days=7)]
lw_pop = lw.groupby("article_id")["cid"].nunique().sort_values(ascending=False)
score(same_for_all(lw_pop.index), "last week's 12 best sellers (a real baseline)")
score(same_for_all(wk_pop.index), "ORACLE: this week's own 12 best sellers")
for n in (12, 100, 1000, 10000):
    print(f"  share of purchases among this week's top {n:>6,} products (oracle): "
          f"{wk_pop.iloc[:n].sum() / len(truth):.3f}; among last week's top {n:,}: "
          f"{truth['article_id'].isin(lw_pop.index[:n]).mean():.3f}")

# ---------------------------------------------------------------- 2. knowing the kind of product
print("\n2. ORACLE: knowing which kinds of product each customer buys this week, then picking the week's best sellers "
      "of those kinds")
pop_rank = wk_pop.rank(ascending=False, method="first")


def kind_oracle(key_cols, name, ranking=wk_pop):
    a = art[key_cols].copy()
    t = truth.join(a, on="article_id")
    want = t.groupby(["cid"] + key_cols).size().rename("n").reset_index()    # the kinds this customer buys, and how many
    items = a.join(ranking.rename("pop"), how="inner").reset_index()
    items = items.sort_values("pop", ascending=False)
    items["r"] = items.groupby(key_cols).cumcount()
    items = items[items["r"] < K]
    l = want.merge(items, on=key_cols)
    l = l.sort_values(["cid", "r", "n"], ascending=[True, True, False])      # round-robin across the customer's kinds
    l["pos"] = l.groupby("cid").cumcount()
    return score(l[["cid", "pos", "article_id"]], name)


kind_oracle(["index_group_name"], "index group (ladies, men, children, sport, divided)")
kind_oracle(["department_name"], "department")
kind_oracle(["product_type_name"], "product type (trousers, bra, dress ...)")
kind_oracle(["product_type_name", "colour_group_name"], "product type and colour")
kind_oracle(["product_code"], "style (the exact garment, colour unknown)")
kind_oracle(["product_type_name"], "product type, ranked by LAST week's sales (no week oracle)", ranking=lw_pop)

# ---------------------------------------------------------------- 3. taste twins
print("\n3. ORACLE: what each customer's closest taste twins buy this week")
h365 = hist[(hist["t_dat"] >= W - pd.Timedelta(days=365)) & hist["cid"].isin(buyers)]
print(f"  history: {h365['cid'].nunique():,} of {len(buyers):,} buyers bought in the year before; purchases per buyer "
      f"in that year: median {h365.groupby('cid').size().median():.0f}, mean {h365.groupby('cid').size().mean():.1f}")
blocks = []
bidx = pd.Index(buyers)
for col in ("product_type_name", "colour_group_name", "department_name", "index_group_name", "garment_group_name",
            "graphical_appearance_name"):
    codes, uniq = pd.factorize(art.loc[h365["article_id"], col].to_numpy())
    M = sp.csr_matrix((np.ones(len(h365), dtype="float32"), (bidx.get_indexer(h365["cid"]), codes)),
                      shape=(len(buyers), len(uniq)))
    M = M.multiply(1 / np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel() + 1e-9)[:, None])   # L2 per block
    blocks.append(sp.csr_matrix(M))
age = cus["age"].reindex(buyers).fillna(cus["age"].median()).to_numpy()
age_b = sp.csr_matrix(np.eye(8, dtype="float32")[np.clip(((age - 16) // 7).astype(int), 0, 7)])
X = sp.hstack(blocks + [age_b]).tocsr().astype("float32")
X = X.multiply(1 / np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel() + 1e-9)[:, None]).tocsr()
has_hist = np.asarray(h365.groupby("cid").size().reindex(buyers).fillna(0) > 0)
print(f"  style profile: shares of past purchases by product type, colour, department, index group, garment group and "
      f"print, plus age band ({X.shape[1]} dimensions)")

items_idx = pd.Index(np.sort(truth["article_id"].unique()))
P = sp.csr_matrix((np.ones(len(truth), dtype="float32"),
                   (bidx.get_indexer(truth["cid"]), items_idx.get_indexer(truth["article_id"]))),
                  shape=(len(buyers), len(items_idx)))
gpop = wk_pop.reindex(items_idx).to_numpy().astype("float32")
NS = (1, 10, 100, 1000)
out = {n: [] for n in NS}
Xd = X.toarray()
for st in range(0, len(buyers), 2000):
    S = Xd[st:st + 2000] @ Xd.T
    S[np.arange(S.shape[0]), np.arange(st, st + S.shape[0])] = -np.inf        # never your own purchases
    S[:, ~has_hist] = -np.inf
    top = np.argpartition(-S, max(NS), axis=1)[:, :max(NS)]
    order = np.argsort(-np.take_along_axis(S, top, axis=1), axis=1)
    top = np.take_along_axis(top, order, axis=1)
    for n in NS:
        rows = np.repeat(np.arange(S.shape[0]), n)
        Nb = sp.csr_matrix((np.ones(len(rows), dtype="float32"), (rows, top[:, :n].ravel())), shape=(S.shape[0], len(buyers)))
        C = (Nb @ P).tocsr()
        for i in range(C.shape[0]):
            s, e = C.indptr[i], C.indptr[i + 1]
            idx, val = C.indices[s:e], C.data[s:e] + 1e-6 * gpop[C.indices[s:e]]
            pick = idx[np.argsort(-val)[:K]]
            if len(pick) < K:                                                  # fill with the week's best sellers
                pick = np.concatenate([pick, [j for j in np.argsort(-gpop)[:2 * K] if j not in set(pick)]])[:K]
            out[n].append((st + i, pick))
    print(f"    {min(st + 2000, len(buyers)):,} customers ({time.time() - T0:.0f}s)", flush=True) if st % 20000 == 0 else None
for n in NS:
    cid = np.repeat(buyers[[i for i, _ in out[n]]], K)
    l = pd.DataFrame({"cid": cid, "pos": np.tile(np.arange(K), len(out[n])),
                      "article_id": items_idx[np.concatenate([p for _, p in out[n]])]})
    score(l, f"the {n:,} nearest taste twins' purchases this week")
score(l[l["cid"].isin(buyers[has_hist])], "  (1,000 twins, customers with history only)")

# ---------------------------------------------------------------- 4. how far is each purchase from the customer's past?
print("\n4. How far each purchase is from the customer's own past (all history before the week)")
hp_ = hist[hist["cid"].isin(buyers)][["cid", "article_id"]].drop_duplicates()
t = truth.copy()
t["has_hist"] = t["cid"].isin(hp_["cid"].unique())
for col, label in (("article_id", "the same product"), ("product_code", "the same style, any colour"),
                   ("product_type_name", "the same product type"), ("department_name", "the same department"),
                   ("index_group_name", "the same index group")):
    past = hp_.assign(k=art.loc[hp_["article_id"], col].to_numpy() if col != "article_id" else hp_["article_id"])
    past = past[["cid", "k"]].drop_duplicates()
    tt = t.assign(k=art.loc[t["article_id"], col].to_numpy() if col != "article_id" else t["article_id"])
    seen = tt.merge(past.assign(seen=True), on=["cid", "k"], how="left")["seen"].fillna(False).astype(bool).to_numpy()
    print(f"  bought {label} before: {seen[t['has_hist'].to_numpy()].mean():.3f} of purchases by customers with history")
print(f"  purchases by customers with no history at all: {1 - t['has_hist'].mean():.3f}")
print(f"\n({time.time() - T0:.0f}s)")
