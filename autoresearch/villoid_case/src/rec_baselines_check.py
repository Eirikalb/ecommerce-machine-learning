"""Naive MAP@12 baselines on the H&M loop's three val weeks, scored with the loop's own scorer."""
import sys, os
sys.path.insert(0, "/Users/eirikalb/git/ecommerce-machine-learning/.claude/worktrees/hm-v3-558fb6/autoresearch/hm")
import numpy as np
import pandas as pd
from hm_prepare import _map12, DATA_DIR
VAL_WEEKS = ["2020-08-26"]

tx_all = pd.read_parquet(os.path.join(DATA_DIR, "transactions.parquet"), columns=["t_dat", "cid", "article_id"])
cust = pd.read_parquet(os.path.join(DATA_DIR, "customers.parquet"))
age = cust.set_index("cid")["age"] if "age" in cust.columns else None
rng = np.random.default_rng(0)
res = {}
for w in VAL_WEEKS:
    hs = pd.Timestamp(w); he = hs + pd.Timedelta(days=7)
    truth = tx_all[(tx_all.t_dat >= hs) & (tx_all.t_dat < he)][["cid", "article_id"]].drop_duplicates()
    targets = truth.cid.unique()
    train = tx_all[tx_all.t_dat < hs]
    last7 = train[train.t_dat >= hs - pd.Timedelta(days=7)]
    pop = last7.article_id.value_counts().index[:12].tolist()
    pool = last7.article_id.unique()
    out = {}
    # random 12 among items sold last week
    out["random"] = {int(c): rng.choice(pool, 12, replace=False).tolist() for c in targets}
    # same top-12 for everyone
    out["popular"] = {int(c): pop for c in targets}
    # popular per age band
    if age is not None:
        a = last7.merge(age.rename("age").reset_index(), on="cid", how="left")
        a["band"] = pd.cut(a.age, [0, 24, 34, 44, 54, 120], labels=False)
        band_pop = a.groupby("band").article_id.apply(lambda s: s.value_counts().index[:12].tolist()).to_dict()
        cb = pd.cut(age.reindex(targets), [0, 24, 34, 44, 54, 120], labels=False)
        out["popular_by_age"] = {int(c): band_pop.get(b, pop) if b == b else pop for c, b in zip(targets, cb)}
    # own recent purchases, newest first, then popular
    hist = train[(train.t_dat >= hs - pd.Timedelta(days=42)) & train.cid.isin(targets)]
    h = (hist.groupby(["cid", "article_id"]).agg(last=("t_dat", "max"), n=("t_dat", "size")).reset_index()
         .sort_values(["cid", "last", "n"], ascending=[True, False, False]))
    own = h.groupby("cid").article_id.apply(list).to_dict()
    def fill(lst):
        o, s = [], set()
        for x in lst + pop:
            if x not in s:
                o.append(x); s.add(x)
            if len(o) == 12: break
        return o
    out["repurchase_then_popular"] = {int(c): fill(own.get(c, [])) for c in targets}
    for k, p in out.items():
        res.setdefault(k, []).append(_map12(p, truth))
    print(w, {k: round(v[-1], 6) for k, v in res.items()}, flush=True)
print("MEAN", {k: round(float(np.mean(v)), 6) for k, v in res.items()})
