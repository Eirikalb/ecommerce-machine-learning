"""Agent-edited file for the early-winner loop. Starts as a port of the notebook's section-4 model."""
import warnings

import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
import numpy as np
import pandas as pd

from early_prepare import NUM_THREADS, SEED, WINDOWS, load_split, product_groups, report

warnings.filterwarnings("ignore")
split = load_split()

ATTRS = ["product_type_no", "graphical_appearance_no", "colour_group_code", "perceived_colour_value_id",
         "department_no", "index_group_no", "section_no", "garment_group_no"]
tr, te = split.train, split.test
ids = tr.index.append(te.index)
first_day = pd.concat([tr["first_day"], te["first_day"]])

# train articles' early rows (age < max W) from the pre-test transactions
tx = split.tx
m = tx["article_id"].isin(tr.index)
early_tr = tx[m].copy()
early_tr["age"] = (early_tr["day"] - early_tr["article_id"].map(first_day)).astype("int16")
early_tr = early_tr[early_tr["age"] < max(WINDOWS)]
# earlier colours of the same product_code: their first-28-day units, as of a point-in-time cutoff
# (cutoff = own launch day for train; for test the data stops at test_start, so cutoff = test_start)
cut_day = int(np.ceil(split.test_start_day))
fd_all = split.launches.set_index("article_id")["first_day"]
age_all = tx["day"].values - tx["article_id"].map(fd_all).values
u28 = pd.Series(tx["article_id"].values[age_all < 28]).value_counts()
del age_all
pc_all = split.articles["product_code"]
sib = pd.DataFrame({"sib": fd_all.index, "sib_fd": fd_all.values, "pcode": pc_all.reindex(fd_all.index).values})
sib["sib_u28"] = sib["sib"].map(u28).fillna(0).values
# stock-out proxy per article (first 56 days): a 7-day stretch with >= 2 units/day followed by 7 zero days
apos = pd.Index(fd_all.index).get_indexer(tx["article_id"].values)
aage = tx["day"].values - fd_all.values[apos]
mk = (apos >= 0) & (aage >= 0) & (aage < 56)
dly = np.bincount(apos[mk].astype(np.int64) * 56 + aage[mk], minlength=len(fd_all) * 56).reshape(len(fd_all), 56)
del apos, aage, mk
cs = np.concatenate([np.zeros((len(fd_all), 1), dtype=np.int64), dly.cumsum(axis=1)], axis=1)
w7 = cs[:, 7:] - cs[:, :-7]
so_all = pd.Series(((w7[:, :-7] >= 14) & (w7[:, 7:] == 0)).any(axis=1).astype("float32"), index=fd_all.index)
del dly, cs, w7
sib["sib_so"] = sib["sib"].map(so_all).values
me = pd.DataFrame({"article_id": ids, "pcode": pc_all.loc[ids].values, "fday": first_day.loc[ids].values})
me["cut"] = np.where(me["article_id"].isin(te.index), cut_day, me["fday"])
mm = me.merge(sib, on="pcode")
mm = mm[(mm["sib"] != mm["article_id"]) & (mm["sib_fd"] < mm["fday"])]
done = mm[mm["sib_fd"] + 28 <= mm["cut"]]
g = done.groupby("article_id")
SIB = pd.DataFrame({"psib_n": g.size(), "psib_u28_mean": g["sib_u28"].mean(), "psib_u28_max": g["sib_u28"].max(),
                    "psib_u28_last": done.sort_values("sib_fd").groupby("article_id")["sib_u28"].last()})
SIB["psib_any"] = mm.groupby("article_id").size()
done56 = mm[mm["sib_fd"] + 56 <= mm["cut"]]
SIB["psib_stockout"] = done56.groupby("article_id")["sib_so"].mean()
SIB = SIB.reindex(ids)
SIB[["psib_n", "psib_any"]] = SIB[["psib_n", "psib_any"]].fillna(0)
del mm, done, me, sib
# median price per department, from pre-test transactions of articles that are not train articles
med_price = tx[~tx["article_id"].isin(tr.index)].groupby("article_id")["price"].median()
dep_all = split.articles["department_no"]
dept_price = med_price.groupby(dep_all.reindex(med_price.index).values).median()
art_dep = dep_all.loc[ids]
wgrp = product_groups(split.articles).reindex(ids)
launch = split.data_start + pd.to_timedelta(first_day.astype("int64"), unit="D")
art_attr = split.articles.loc[ids, ATTRS]


def build_features(W):
    e = pd.concat([early_tr[early_tr["age"] < W], split.test_early(W)], ignore_index=True)
    e["online"] = (e["sales_channel_id"] == 2).astype("float32")
    g = e.groupby("article_id")
    f = pd.DataFrame(index=ids)
    f["units"] = g.size()
    f["revenue"] = g["price"].sum()
    f["buyers"] = g["cid"].nunique()
    f["online_share"] = g["online"].mean()
    f["active_days"] = g["age"].nunique()
    f["avg_price"] = g["price"].mean()
    f["units_day0"] = e[e["age"] == 0].groupby("article_id").size()
    f["units_last_day"] = e[e["age"] == W - 1].groupby("article_id").size()
    fill0 = ["units", "revenue", "buyers", "active_days", "units_day0", "units_last_day"]
    f[fill0] = f[fill0].fillna(0)
    f["units_per_buyer"] = f["units"] / f["buyers"].replace(0, np.nan)
    f["last_vs_first"] = f["units_last_day"] / f["units_day0"].replace(0, np.nan)
    f["price_vs_dept"] = f["avg_price"] / art_dep.map(dept_price).values
    # standing in the winner group: log units minus the mean of same-group, same-split launches in [d-6, d]
    lu = np.log1p(f["units"])
    dfx = pd.DataFrame({"g": wgrp.loc[f.index].values, "d": first_day.loc[f.index].values,
                        "te": f.index.isin(te.index), "lu": lu.values}, index=f.index)
    agg = dfx.groupby(["te", "g", "d"])["lu"].agg(["sum", "count"]).reset_index()
    roll = pd.concat([agg.assign(d=agg["d"] + k) for k in range(7)]).groupby(["te", "g", "d"])[["sum", "count"]].sum()
    r = roll.reindex(pd.MultiIndex.from_arrays([dfx["te"], dfx["g"], dfx["d"]]))
    f["grp7_n"] = r["count"].values
    f["units_vs_grp7"] = lu.values - (r["sum"] / r["count"]).values
    f["launch_month"] = launch.dt.month
    f["launch_dow"] = launch.dt.dayofweek
    return f.join(art_attr)


ytr = np.log1p(tr["y"])

# seasonal department prior: smoothed OOF mean log1p(target) per (department, launch month)
key = (art_attr["department_no"].astype(str) + "_" + launch.dt.month.astype(str)).loc[ids]
fold = pd.Series(np.random.RandomState(SEED).randint(0, 5, len(tr)), index=tr.index)
gm, KS = ytr.mean(), 10.0
dep_prior = art_attr["department_no"].loc[tr.index]
dm = ytr.groupby(dep_prior.values).mean()
te_dm = pd.Series(np.nan, index=ids)
for fo in list(range(5)) + [-1]:
    fit_idx = fold.index[fold != fo] if fo >= 0 else tr.index
    app = fold.index[fold == fo] if fo >= 0 else te.index
    st = ytr.loc[fit_idx].groupby(key.loc[fit_idx].values).agg(["sum", "count"])
    base = art_attr["department_no"].loc[app].map(dm).fillna(gm).values
    sm = key.loc[app].map(st["sum"]).fillna(0).values
    ct = key.loc[app].map(st["count"]).fillna(0).values
    te_dm.loc[app] = (sm + KS * base) / (ct + KS)
SEAS = pd.DataFrame({"te_dep_month": te_dm})
# department offset: the model starts from log(smoothed department mean target) and learns deviations from it
dep_tr = art_attr["department_no"].loc[tr.index]
st = tr["y"].groupby(dep_tr.values).agg(["sum", "count"])
dep_mean = (st["sum"] + 20 * tr["y"].mean()) / (st["count"] + 20)
off_tr = np.log(dep_tr.map(dep_mean).values)
# text score: TF-IDF of product name + description -> ridge on log1p(target) minus the department mean.
# Out-of-fold (5 folds) for train articles, fit on all train for test. Pre-launch information only.
docs = (split.articles.loc[ids, "prod_name"].fillna("") + " " + split.articles.loc[ids, "detail_desc"].fillna("")).str.lower()
Xt = TfidfVectorizer(min_df=5, max_features=20000, ngram_range=(1, 2), sublinear_tf=True).fit_transform(docs.values)
pos_tr = np.arange(len(tr)); pos_te = np.arange(len(tr), len(ids))
ly_tr = np.log1p(tr["y"].values)
dm = pd.Series(ly_tr).groupby(art_attr["department_no"].loc[tr.index].values).mean()
resid = ly_tr - art_attr["department_no"].loc[tr.index].map(dm).values
txt = np.zeros(len(ids))
fold_t = np.random.RandomState(SEED).randint(0, 5, len(tr))
for fo in range(5):
    r = Ridge(alpha=3.0).fit(Xt[pos_tr[fold_t != fo]], resid[fold_t != fo])
    txt[pos_tr[fold_t == fo]] = r.predict(Xt[pos_tr[fold_t == fo]])
txt[pos_te] = Ridge(alpha=3.0).fit(Xt[pos_tr], resid).predict(Xt[pos_te])
# text winner classifier: P(top 10% of its department) from the description, OOF like the ridge
dep_tr_v = art_attr["department_no"].loc[tr.index].values
win = (pd.Series(tr["y"].values).groupby(dep_tr_v).rank(pct=True, ascending=False) <= 0.10).astype(int).values
txw = np.zeros(len(ids))
for fo in range(5):
    c = LogisticRegression(C=1.0, max_iter=300).fit(Xt[pos_tr[fold_t != fo]], win[fold_t != fo])
    txw[pos_tr[fold_t == fo]] = c.decision_function(Xt[pos_tr[fold_t == fo]])
txw[pos_te] = LogisticRegression(C=1.0, max_iter=300).fit(Xt[pos_tr], win).decision_function(Xt[pos_te])
TXT = pd.DataFrame({"text_score": txt, "text_win": txw}, index=ids)
del Xt
preds = {}
for W in WINDOWS:
    F = build_features(W).join(SIB).join(SEAS).join(TXT)
    p = 0
    for b in range(3):   # small bag: average log-predictions of 3 subsampled models
        mdl = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                objective="tweedie", tweedie_variance_power=1.3, random_state=SEED * 100 + b,
                                num_threads=NUM_THREADS, extra_trees=True)
        mdl.fit(F.loc[tr.index], tr["y"], init_score=off_tr, categorical_feature=ATTRS)
        p = p + np.log(mdl.predict(F.loc[te.index])) / 3
    preds[W] = p

F = build_features(1)
pre_cols = ATTRS + ["launch_month", "launch_dow"]
m0 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1,
                       random_state=SEED, num_threads=NUM_THREADS)
m0.fit(F.loc[tr.index, pre_cols], ytr, categorical_feature=ATTRS)
preds[0] = m0.predict(F.loc[te.index, pre_cols])

report(preds)
