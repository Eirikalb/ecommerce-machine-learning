"""Scorer validation: a plain port of the notebook baseline (repurchase + bought-together + popular, no ranker).

Week 2020-09-16 must score 0.02705, the same as hm_fashion_exploration.ipynb.
"""
import pandas as pd

from hm_prepare import run


def fit_predict(split):
    hs = split.holdout_start
    train = split.tx[["t_dat", "cid", "article_id"]]
    targets = pd.Index(split.target_customers)

    popular = train[train["t_dat"] >= hs - pd.Timedelta(days=7)]["article_id"].value_counts().index[:12].tolist()

    hist = train[(train["t_dat"] >= hs - pd.Timedelta(days=42)) & train["cid"].isin(targets)]
    h = (hist.groupby(["cid", "article_id"]).agg(last=("t_dat", "max"), n=("t_dat", "size")).reset_index()
             .sort_values(["cid", "last", "n"], ascending=[True, False, False]))
    own = h.groupby("cid")["article_id"].apply(list)

    r = train[train["t_dat"] >= hs - pd.Timedelta(days=56)][["cid", "article_id"]].drop_duplicates()
    sizes = r.groupby("cid")["article_id"].transform("size")
    r = r[(sizes > 1) & (sizes <= 30)]
    pairs = r.merge(r, on="cid", suffixes=("", "_other"))
    pairs = pairs[pairs["article_id"] != pairs["article_id_other"]]
    pc = pairs.groupby(["article_id", "article_id_other"]).size().rename("n").reset_index()
    pc = pc[pc["n"] >= 3].sort_values(["article_id", "n"], ascending=[True, False])
    partner = pc.drop_duplicates("article_id").set_index("article_id")["article_id_other"].to_dict()
    del pairs, pc


    def fill(lst, k=12):
        out, seen = [], set()
        for a in lst + popular:
            if a not in seen:
                out.append(a); seen.add(a)
            if len(out) == k:
                break
        return out


    preds, cands = {}, {}
    for c in split.target_customers:
        mine = own.get(c, [])
        extra = [partner[a] for a in mine if a in partner]
        preds[int(c)] = fill(mine + extra)
        cands[int(c)] = set(mine + extra + popular)

    return preds, cands


run(fit_predict)
