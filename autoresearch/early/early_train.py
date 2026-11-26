"""Agent-edited file for the early-winner loop. Starts as a port of the notebook's section-4 model."""
import warnings

import lightgbm as lgb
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
me = pd.DataFrame({"article_id": ids, "pcode": pc_all.loc[ids].values, "fday": first_day.loc[ids].values})
me["cut"] = np.where(me["article_id"].isin(te.index), cut_day, me["fday"])
mm = me.merge(sib, on="pcode")
mm = mm[(mm["sib"] != mm["article_id"]) & (mm["sib_fd"] < mm["fday"])]
done = mm[mm["sib_fd"] + 28 <= mm["cut"]]
g = done.groupby("article_id")
SIB = pd.DataFrame({"psib_n": g.size(), "psib_u28_mean": g["sib_u28"].mean(), "psib_u28_max": g["sib_u28"].max(),
                    "psib_u28_last": done.sort_values("sib_fd").groupby("article_id")["sib_u28"].last()})
SIB["psib_any"] = mm.groupby("article_id").size()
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
# colour trend in the department: share of the department's units in the article's colour group over the
# 2 x 28-day buckets before the cutoff (train: own launch day; test: test_start), and vs the same share a year earlier
art_all = split.articles
dep_codes, dep_lv = pd.factorize(art_all["department_no"])
col_codes, col_lv = pd.factorize(art_all["colour_group_code"])
pos = art_all.index.get_indexer(tx["article_id"].values).astype(np.int32)
NB = int(tx["day"].max()) // 28 + 1
dbk = dep_codes[pos].astype(np.int32) * NB + (tx["day"].values // 28).astype(np.int32)
cnt_d = np.bincount(dbk, minlength=len(dep_lv) * NB)
dcbk = (dep_codes[pos].astype(np.int32) * len(col_lv) + col_codes[pos].astype(np.int32)) * NB + (tx["day"].values // 28).astype(np.int32)
cnt_dc = np.bincount(dcbk, minlength=len(dep_lv) * len(col_lv) * NB)
del pos, dbk, dcbk
cut_bk = np.where(np.isin(ids, te.index), cut_day, first_day.loc[ids].values) // 28
ai = art_all.index.get_indexer(ids)
dep_i, col_i = dep_codes[ai].astype(np.int64), col_codes[ai].astype(np.int64)


def share(lag):
    num = np.zeros(len(ids)); den = np.zeros(len(ids))
    for k in (1, 2):
        b = cut_bk - k - lag
        ok = (b >= 0) & (b < NB)
        bb = np.clip(b, 0, NB - 1)
        num += np.where(ok, cnt_dc[(dep_i * len(col_lv) + col_i) * NB + bb], 0)
        den += np.where(ok, cnt_d[dep_i * NB + bb], 0)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


COL = pd.DataFrame({"col_share_recent": share(0)}, index=ids)
COL["col_share_trend"] = COL["col_share_recent"] - share(13)
preds = {}
for W in WINDOWS:
    F = build_features(W).join(SIB).join(SEAS).join(COL)
    mdl = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                            objective="tweedie", tweedie_variance_power=1.3, random_state=SEED, num_threads=NUM_THREADS,
                            extra_trees=True)
    mdl.fit(F.loc[tr.index], tr["y"], categorical_feature=ATTRS)
    preds[W] = mdl.predict(F.loc[te.index])

F = build_features(1)
pre_cols = ATTRS + ["launch_month", "launch_dow"]
m0 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1,
                       random_state=SEED, num_threads=NUM_THREADS)
m0.fit(F.loc[tr.index, pre_cols], ytr, categorical_feature=ATTRS)
preds[0] = m0.predict(F.loc[te.index, pre_cols])

report(preds)
