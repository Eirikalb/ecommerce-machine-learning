"""Ceiling analysis, step 4: read examples. Prints anonymised customers (no ids): their recent history, what they
bought in the week, and the system's 12, so a person can judge whether the misses were guessable.

The output describes individual customers, so write it outside the repository:
  .venv/bin/python -I autoresearch/hm/ceiling_examples.py [week] [n per group] > <scratch>/examples.txt
"""
import os
import sys

import numpy as np
import pandas as pd

D = os.path.expanduser("~/.cache/hm")
C = os.path.join(D, "ceiling")
W = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2020-08-19")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
tag = W.strftime("%m%d")
rng = np.random.default_rng(7)

cands = pd.read_parquet(os.path.join(C, f"cands_{tag}.parquet"), columns=["cid", "article_id", "score"])
cands["rank"] = cands.groupby("cid")["score"].rank(ascending=False, method="first")
truth = pd.read_parquet(os.path.join(C, f"truth_{tag}.parquet"))
preds = pd.read_parquet(os.path.join(C, f"preds_{tag}.parquet"))
art = pd.read_parquet(os.path.join(D, "articles.parquet")).set_index("article_id")
cus = pd.read_parquet(os.path.join(D, "customers.parquet")).set_index("cid")
tx = pd.read_parquet(os.path.join(D, "transactions.parquet"), filters=[("t_dat", "<", W)])
t = truth.merge(cands[["cid", "article_id", "rank"]], on=["cid", "article_id"], how="left")
last = tx.groupby("cid")["t_dat"].max()
n365 = tx[tx["t_dat"] >= W - pd.Timedelta(days=365)].groupby("cid").size()
med_price = tx.groupby("article_id")["price"].median()


def desc(a):
    r = art.loc[a]
    return f"{r['prod_name'][:28]:<28} | {r['product_type_name'][:16]:<16} | {r['colour_group_name'][:14]:<14} | {r['department_name'][:22]:<22}"


groups = {
    "bought in the last 7 days": lambda c: (W - last.reindex(c)).dt.days <= 7,
    "last bought 29-365 days ago": lambda c: (W - last.reindex(c)).dt.days.between(29, 365),
    "51+ purchases in the year": lambda c: n365.reindex(c).fillna(0) >= 51,
    "1-5 purchases in the year": lambda c: n365.reindex(c).fillna(0).between(1, 5),
}
buyers = t["cid"].unique()
k = 0
for gname, f in groups.items():
    pool = buyers[f(pd.Index(buyers)).to_numpy()]
    for c in rng.choice(pool, size=min(N, len(pool)), replace=False):
        k += 1
        age = cus.loc[c, "age"]
        h = tx[tx["cid"] == c].sort_values("t_dat")
        print(f"\n{'=' * 118}\nCustomer {k} ({gname}); age {age:.0f}; {len(h)} purchases in all, {int(n365.get(c, 0))} in the "
              f"year before the week")
        print("  last 20 purchases (days before the week | product | type | colour | department | price vs product's median):")
        for _, r in h.tail(20).iterrows():
            pr = r["price"] / med_price.get(r["article_id"], r["price"])
            print(f"    {(W - r['t_dat']).days:>4}d  {desc(r['article_id'])} | {pr:.2f}")
        print("  bought in the week (system's rank of it, or 'missed'; sequence model's catalogue rank):")
        for _, r in t[t["cid"] == c].iterrows():
            rk = f"rank {int(r['rank'])}" if not np.isnan(r["rank"]) else "missed"
            sr = f"{int(r['seq_rank28']):,}" if not np.isnan(r["seq_rank28"]) else "-"
            print(f"    {rk:>9} | seq {sr:>6}  {desc(r['article_id'])}")
        print("  the system's 12:")
        for _, r in preds[preds["cid"] == c].sort_values("pos").iterrows():
            hit = "HIT" if ((t["cid"] == c) & (t["article_id"] == r["article_id"])).any() else "   "
            print(f"    {int(r['pos']) + 1:>2} {hit}  {desc(r['article_id'])}")
