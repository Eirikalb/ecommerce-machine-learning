"""Agent-edited file for the early-winner loop. Starts as a port of the notebook's section-4 model."""
import warnings

import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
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


PRICE_CN_W = False    # E10w: + channel-normalised early price in the W>=1 models: -0.0023, falls 4/7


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
    if PRICE_CN_W:   # E10w: channel-normalised price over the first W days (as the pre-launch price0_cn)
        pc = e.groupby(["article_id", "sales_channel_id"])["price"].mean().rename("p").reset_index()
        pc["dept"] = art_dep.reindex(pc["article_id"].values).values
        ref = pc[pc["article_id"].isin(tr.index)].groupby(["dept", "sales_channel_id"])["p"].median()
        pc["r"] = pc["p"].values / ref.reindex(pd.MultiIndex.from_arrays([pc["dept"], pc["sales_channel_id"]])).values
        f["price_cn"] = pc.groupby("article_id")["r"].mean()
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
TXT = pd.DataFrame({"text_score": txt}, index=ids)
del Xt
# E25: brand alignment of the text score. Given the article ids of a new brand (an .npy path, set through _OVERRIDE),
# its test launches' text scores are moved to the mean / sd of the house's test launches (rank within the brand kept).
_bta = globals().get("_OVERRIDE", {}).get("BRAND_TXT_ALIGN", "")
_btl = [_bta] if isinstance(_bta, str) and _bta else list(_bta or [])   # E34 ship.py: a list = one id file per brand
if _btl:
    _te = np.zeros(len(ids), bool)
    _te[pos_te] = True
    _bm = [np.isin(np.asarray(ids), np.load(_p)) for _p in _btl]
    _hh = ~np.logical_or.reduce(_bm) & _te
    _s = TXT["text_score"].values.copy()
    for _b in _bm:
        _bb = _b & _te
        if _bb.sum() < 2:
            continue
        _s[_bb] = (_s[_bb] - _s[_bb].mean()) / (_s[_bb].std() + 1e-9) * _s[_hh].std() + _s[_hh].mean()
        print(f"E25: text score of {int(_bb.sum())} brand launches aligned to {int(_hh.sum())} house launches", flush=True)
    TXT["text_score"] = _s

# ---- E10: CLIP ViT-B-32 image (and text) embeddings, all pre-launch information --------------------------------
# config: which image features go into the W>=1 models (E) and the W=0 model (E0). Empty = the c6493d5 model.
E10 = dict(pca=8, score=True, knn=0, trend=False, ctxt=False)   # E11a: k=20 analogs in the W>=1 models +0.0007, 3/7
E10_W0 = dict(pca=8, score=True, knn=0, trend=False, ctxt=False, text=True)   # E11a W=0: k 5/20/50 all lose units
KNN_SAME_PC = False          # E10b: let analogs include other colours of the same product_code
IMG_FOLD = "random"           # OOF folds of the image ridge: "random" (as text_score) or grouped by product_code
IMG_ALPHA = 10.0
IMG_RESID = False                # E10k: second image ridge on the outcome beyond day-1 sales (W>=1 models only)
IMG_BY_GROUP = False              # E10j: one image ridge per index group (Ladies / Divided / Mens / Kids / Sport)
IMG_FILE2 = ""                     # E10h2: a second image file -> extra ridge score img2_score ("" = off)
IMG_FILE = "clip_vitl14.parquet"   # E10h: "resnet50_in1k.parquet" = ImageNet-1k ResNet-50 (pre-2018 data); E10l: L-14
IMG_JOINT = False          # E10d: img_score from one ridge on [image, CLIP text] embeddings (1024 dims)
TREND_DAYS = 91           # E10c: pool = same-dept launches whose outcome finished in the last TREND_DAYS days
# E10m trained probe: a small MLP (PyTorch) from the embedding (+ a learned department embedding) to the dept-relative
# outcome, OOF like img_score, as feature img_mlp (W>=1 and W=0). inp: img | img+txt (E10n, + CLIP text) | txt.
# target: resid (log outcome - dept mean, as the ridge) | pct (percentile within department, centred and scaled).
MLP = dict(on=True, inp="img+txt", target="resid", demb=16, hidden=256, drop=0.3, wd=1e-4, lr=1e-3, epochs=60,
           patience=4, bags=3, dev="mps", w0=True)   # cpu segfaults (torch + LightGBM OpenMP runtimes)
TXT_FILE = "clip_text_vitb32.parquet"
RANK_PROBE = dict(on=False, w0=True, w1=False, replace=False)  # E11c: + rank probe W0 uc +0.000 / wc +0.006;
                                                               # replace: uc -0.009. Not kept: + ranking-loss probe (img+txt) as img_rank, within-dept z-score
TRAIT_SCORE = False   # E26: add "trait_score" (ridge on the 13 readable photo traits, E21) to the W=0 and W>=1 models
TRAIT_SCORE_ALPHA = 10.0
MLP_FOLD = "random"  # E10p: "pc" = OOF folds grouped by product_code: -0.0059, falls 5/7 (random folds stay)
PROBE_DROP_WHITE = False  # E15c: fit the image ridge + MLP probe without the old-stock pure-white-background photos
                          # (they teach "other background = dead stock"; E15); those launches still get scores.
                          # On H&M: 0.6186 (-0.0006, 3/7 falls), W0 uc 0.5595 / wc 0.2554: neutral. Use it for
                          # multi-brand scoring (E15), not needed for H&M's single photo style.
                          # E22: in the full model it is only half a fix (the trees also learn the 8 PCA dims of the
                          # old-stock photos); with E10 / E10_W0 pca=0 as well a re-photographed brand keeps 37-54%
                          # of the picks (fair 46.5%) instead of 1-4%; on H&M 0.6180 (-0.0012), W0 0.559 / 0.253.
ENS_TAB = False      # E10z4: W>=1 = average of two bags, one with img_mlp, one with tab_mlp: +0.0039, 3/7 falls
MLP_TAB = False      # E10z5 "noprice": tabular probe without price: +0.0006, falls 3/7. E10z (True: 2 seeds +0.0121 / +0.0024, 3/7 falls each); "both" = E10z2 (+0.0032, 3/7) /
                     # E10z3 (tab probe in W=0 only: uc +0.008 but 4/7 falls). All not merged. the probe also reads the pre-launch tabular facts (price, earlier colours, season, text
                     # score, product type / colour / pattern one-hot), so it can learn look x price / history interactions


def _mlp_tab():
    """pre-launch tabular inputs for the probe, aligned to ids (all known before launch, as in the W=0 model)."""
    T = pd.DataFrame(index=ids)
    T["seas"] = SEAS["te_dep_month"].reindex(ids).values
    T["txt"] = TXT["text_score"].reindex(ids).values
    S_ = SIB.reindex(ids)
    for c in ("psib_n", "psib_any"):
        T[c] = np.log1p(S_[c].fillna(0).values)
    for c in ("psib_u28_mean", "psib_u28_max", "psib_u28_last"):
        T[c] = np.log1p(np.nan_to_num(S_[c].values.astype(float)))
    T["psib_has"] = S_["psib_u28_mean"].notna().astype(float).values
    mo = launch.loc[ids].dt.month.values
    T["msin"], T["mcos"] = np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)
    e0 = pd.concat([early_tr[early_tr["age"] == 0], split.test_early(1)], ignore_index=True)
    e0 = e0[e0["age"] == 0]
    pc = e0.groupby(["article_id", "sales_channel_id"])["price"].mean().rename("p").reset_index()
    pc["dept"] = art_dep.reindex(pc["article_id"].values).values
    ref = pc[pc["article_id"].isin(tr.index)].groupby(["dept", "sales_channel_id"])["p"].median()
    pc["r"] = pc["p"].values / ref.reindex(pd.MultiIndex.from_arrays([pc["dept"], pc["sales_channel_id"]])).values
    if MLP_TAB != "noprice":
        T["price"] = np.log(np.nan_to_num(pc.groupby("article_id")["r"].mean().reindex(ids).values, nan=1.0))
    oh = [pd.get_dummies(art_attr[c].loc[ids].astype(str)).values.astype(np.float32)
          for c in ("product_type_no", "colour_group_code", "graphical_appearance_no")]
    return np.hstack([np.nan_to_num(T.values.astype(np.float32))] + oh)
# E10o visual novelty: similarity of the photo to the same department's earlier launches (images only, no outcomes)
MOM = dict(on=False, k=0, colour=False, w0=True, w1=True)  # E13b k=100 -0.0044, k=300 -0.0023; E13c colour -0.0024   # E13b / E13c trend momentum (see the MOM block)
NOV = dict(on=False, days=365, recent=28, w0=True, w1=False, cols=("nov_max", "nov_top5", "nov_recent", "nov_lastyear", "nov_n"))
# E13a: "imgtext" = image + text + price-vs-product-type only (no brand / department history, no department embedding
# in the probe), for scoring a held-out index group with transfer_eval.py. "full" = the normal model.
FEATURE_MODE = "full"
EARLY_BASIC = ["units", "revenue", "buyers", "online_share", "active_days", "avg_price", "units_day0", "units_last_day",
               "units_per_buyer", "last_vs_first"]
for _k, _v in globals().get("_OVERRIDE", {}).items():   # diag scripts: runpy.run_path(init_globals={"_OVERRIDE": ..})
    if isinstance(globals().get(_k), dict):
        globals()[_k].update(_v)
    else:
        globals()[_k] = _v
# "imgattr" = imgtext + generic catalogue attributes any new brand can supply (product type, pattern, colour, garment group)
GENERIC_ATTRS = ["product_type_no", "graphical_appearance_no", "colour_group_code", "perceived_colour_value_id",
                 "garment_group_no"]
if FEATURE_MODE in ("imgtext", "imgattr"):
    MLP["demb"] = 0          # held-out departments would get an untrained embedding
IMGF = pd.DataFrame(index=ids)
use = {k: E10[k] or E10_W0[k] for k in ("pca", "score", "knn", "trend", "ctxt")}
if any(use.values()) or MLP["on"] or NOV["on"] or TRAIT_SCORE:
    import os
    import pyarrow.parquet as pq
    _c = os.path.expanduser("~/.cache/hm")

    _E16 = {}

    def _load16(path):
        """article ids + the whole embedding file as float16, straight from arrow (no pandas copies)."""
        tab = pq.read_table(path)
        aid = tab.column("article_id").to_numpy().astype(np.int64)
        names = [c for c in tab.column_names if c != "article_id"]
        E16 = np.empty((len(aid), len(names)), np.float16)
        for j, nm in enumerate(names):
            E16[:, j] = tab.column(nm).to_numpy()
        del tab
        return aid, E16

    def _emb(path, keep=False):
        """float32 embedding rows for ids (zeros where an article has none) and the has-embedding mask."""
        aid, E16 = _E16[path] if path in _E16 else _load16(path)
        if keep:
            _E16[path] = (aid, E16)
        pos = pd.Index(aid).get_indexer(ids)
        has = pos >= 0
        E = np.zeros((len(ids), E16.shape[1]), np.float32)
        E[has] = E16[pos[has]]
        return E, has
    dep_ids = art_attr["department_no"].values
    is_tr = np.zeros(len(ids), bool); is_tr[pos_tr] = True
    fdv = first_day.loc[ids].values.astype(np.int64)
    cutv = np.where(is_tr, fdv, cut_day)

    # grouped folds keep every colour of a product in one fold, so a train article's OOF score never learns from
    # its own later colours (a test article can only have earlier colours in train)
    fold_i = (fold_t if IMG_FOLD == "random" else
              (pd.util.hash_array(pc_all.reindex(tr.index).values.astype(np.int64)) % 5).astype(int))

    _white = np.zeros(len(ids), bool)
    if PROBE_DROP_WHITE:
        _px = pd.read_parquet(os.path.join(_c, "photo_pix.parquet"), columns=["article_id", "px_bg_r", "px_bg_g", "px_bg_b"])
        _px = _px.set_index("article_id").reindex(ids)
        _white = (_px.min(axis=1) >= 0.97).values
        print(f"E15c: {int(_white[pos_tr].sum())} train / {int(_white[pos_te].sum())} test launches with a pure-white "
              f"photo background; left out of fitting the image probes", flush=True)
        del _px

    def _ridge_score(E, has, name, alpha=IMG_ALPHA, by_group=False, target=None):
        resid_ = resid if target is None else target
        out = np.full(len(ids), np.nan)
        grp_all = art_attr["index_group_no"].values if by_group else np.zeros(len(ids), int)
        for gv in np.unique(grp_all):
            gm_ = grp_all == gv
            ok_tr = has[pos_tr] & gm_[pos_tr]
            okf = ok_tr & ~_white[pos_tr]                # E15c: rows used for fitting
            if ok_tr.sum() < 200:
                continue
            for fo in range(5):
                fit = pos_tr[(fold_i != fo) & okf]
                app = pos_tr[(fold_i == fo) & ok_tr]
                r = Ridge(alpha=alpha).fit(E[fit], resid_[fit])
                out[app] = r.predict(E[app])
            app = pos_te[has[pos_te] & gm_[pos_te]]
            if len(app):
                out[app] = Ridge(alpha=alpha).fit(E[pos_tr[okf]], resid_[okf]).predict(E[app])
        IMGF[name] = out
    if use["ctxt"]:
        Et, ht = _emb(os.path.join(_c, "clip_text_vitb32.parquet"))
        _ridge_score(Et, ht, "ctxt_score")
        del Et
    if TRAIT_SCORE:
        # E26: the 13 readable photo traits of photo_traits.py (zero-shot prompt pairs on the ViT-L/14 photo), standardised
        # on train, -> one out-of-fold ridge score like img_score: the "photo checklist" model
        _tr = pd.read_parquet(os.path.join(_c, "photo_traits.parquet")).set_index("article_id").reindex(ids)
        _ht = _tr.notna().all(axis=1).values
        _T = _tr.fillna(0).values.astype(np.float64)
        _T = (_T - _T[pos_tr].mean(0)) / (_T[pos_tr].std(0) + 1e-9)
        _ridge_score(_T, _ht, "trait_score", alpha=TRAIT_SCORE_ALPHA)
        del _tr, _T
    img_on = use["pca"] or use["score"] or use["knn"] or use["trend"] or NOV["on"] or (MLP["on"] and "img" in MLP["inp"])
    _img_path = os.environ.get("E10_IMG_PATH", os.path.join(_c, IMG_FILE))     # env override: smoke tests only
    Ei, hi = _emb(_img_path, keep=NOV["on"]) if img_on else (None, None)
    if img_on:
        IMGF["has_img"] = hi.astype("float32")
    if use["score"] and IMG_JOINT:
        Et, ht = _emb(os.path.join(_c, "clip_text_vitb32.parquet"))
        _ridge_score(np.hstack([Ei, Et]), hi, "img_score")
        del Et
    elif use["score"]:
        _ridge_score(Ei, hi, "img_score", by_group=IMG_BY_GROUP)
    if use["score"] and IMG_RESID:
        # E10k: what the image says beyond day-1 sales: log outcome minus log1p(day-1 units), minus its dept mean
        _u1 = early_tr[early_tr["age"] < 1].groupby("article_id").size().reindex(tr.index).fillna(0).values
        _r1 = ly_tr - np.log1p(_u1)
        _r1 = _r1 - pd.Series(_r1).groupby(art_attr["department_no"].loc[tr.index].values).transform("mean").values
        _ridge_score(Ei, hi, "img_rscore", target=_r1)
    if use["score"] and IMG_FILE2:
        E2, h2 = _emb(os.path.join(_c, IMG_FILE2))
        _ridge_score(E2, h2, "img2_score")
        del E2
    # MLP outputs are cached on disk per (window, config): MPS training leaves low-bit differences between runs that
    # LightGBM amplifies (W=1 units 0.572 vs 0.560 on the same window), so variants built on top of the probe reuse
    # one realisation of it and compare cleanly.
    import hashlib
    import json
    _tab_main = MLP_TAB is True or MLP_TAB == "noprice"   # "both": main probe img+txt, the tabular one from cache

    def _mlp_key(tab):
        return hashlib.sha1(json.dumps([MLP, IMG_FILE, TXT_FILE, IMG_FOLD, SEED, float(split.test_start_day), len(tr),
                                        len(te), int(ids.values.astype(np.int64).sum() % 1000003)]
                                       + ([MLP_FOLD] if MLP_FOLD != "random" else []) + (["tab"] if tab else [])
                                       + (["noprice"] if tab and MLP_TAB == "noprice" else [])
                                       + (["dropwhite"] if PROBE_DROP_WHITE else []),
                                       sort_keys=True, default=str).encode()).hexdigest()[:12]
    _mdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mlp_cache")
    _mkey = _mlp_key(_tab_main)
    _mpath = os.path.join(_mdir, f"{_mkey}.npy")
    if MLP["on"] and MLP_TAB == "both":   # E10z2: the tabular probe's cached output as a second feature
        IMGF["tab_mlp"] = np.load(os.path.join(_mdir, f"{_mlp_key(True)}.npy"))
    def _probe(tab, loss="mse"):
        """OOF probe output for all ids (train: 5 random folds; test: fit on all train), cached per (window, config).
        loss "rank" (E11c): pairwise logistic loss within department, as probe_embed.py --loss rank."""
        key = _mlp_key(tab) + ("" if loss == "mse" else f"_{loss}")
        path = os.path.join(_mdir, f"{key}.npy")
        if os.path.exists(path):
            print(f"E10m: cached probe {key}", flush=True)
            return np.load(path)
        import torch
        torch.set_num_threads(NUM_THREADS)
        _dev = "mps" if MLP["dev"] == "mps" and torch.backends.mps.is_available() else "cpu"
        _blocks = [Ei] if "img" in MLP["inp"] else []
        if "txt" in MLP["inp"]:
            _blocks.append(_emb(os.path.join(_c, TXT_FILE))[0])
        if tab:
            _blocks.append(_mlp_tab())
        X = np.hstack(_blocks) if len(_blocks) > 1 else _blocks[0].copy()
        del _blocks
        okm = hi if "img" in MLP["inp"] else np.ones(len(ids), bool)
        _rm = np.zeros((len(ids), 1), bool)
        _rm[pos_tr[okm[pos_tr]]] = True
        _mu = X.mean(0, where=_rm)                       # no copy of the train rows (memory: seed-3 run hit 3.14 GB)
        _sd = X.std(0, where=_rm) + 1e-6
        _sd[_sd < 1e-3] = 1.0                            # constant on train (e.g. a one-hot seen only in test)
        del _rm
        X -= _mu
        X /= _sd
        # with the wider tabular input the inputs are stored in fp16 on the device (cast per batch in forward); the
        # fp32 copy plus training pushed the largest window over the 3 GB watchdog
        Xd = torch.from_numpy(X.astype(np.float16) if tab else X).to(_dev)
        del X
        dcode = pd.factorize(dep_ids)[0]
        Dd = torch.tensor(dcode, dtype=torch.long, device=_dev)
        if MLP["target"] == "pct":
            _t = pd.Series(ly_tr).groupby(art_attr["department_no"].loc[tr.index].values).rank(pct=True).values
            _t = (_t - 0.5) * np.sqrt(12)
        else:
            _t = resid
        Yf = np.zeros(len(ids), np.float32); Yf[pos_tr] = _t
        Yd = torch.tensor(Yf, device=_dev)

        class _Probe(torch.nn.Module):
            def __init__(s, din, nd):
                super().__init__()
                h, p, de = MLP["hidden"], MLP["drop"], MLP["demb"]
                s.emb = torch.nn.Embedding(nd, de) if de else None
                s.net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(din + de, h), torch.nn.GELU(),
                                            torch.nn.Dropout(p), torch.nn.Linear(h, h // 2), torch.nn.GELU(),
                                            torch.nn.Dropout(p), torch.nn.Linear(h // 2, 1))

            def forward(s, x, d):
                x = x.float()
                if s.emb is not None:
                    x = torch.cat([x, s.emb(d)], 1)
                return s.net(x).squeeze(1)

        def _fit_pred(fit, app, seed):
            """fit on `fit` (10% of it held out for early stopping), predict `app`."""
            torch.manual_seed(seed)
            rs = np.random.RandomState(seed)
            fit = rs.permutation(fit)
            nv = len(fit) // 10
            va, ft = torch.tensor(fit[:nv], device=_dev), fit[nv:]
            net = _Probe(Xd.shape[1], int(dcode.max()) + 1).to(_dev)
            opt = torch.optim.AdamW(net.parameters(), lr=MLP["lr"], weight_decay=MLP["wd"])
            best, state, bad = np.inf, None, 0
            if loss == "rank":
                dft = dcode[ft]
                by_d = [ft[dft == d] for d in np.unique(dft) if (dft == d).sum() >= 2]
                pdd = np.array([len(g) for g in by_d], float)
                pdd /= pdd.sum()
                dva, yva = dcode[fit[:nv]], Yf[fit[:nv]]
            for _ep in range(MLP["epochs"]):
                net.train()
                if loss == "rank":     # 16 departments x 32 launches per batch; pairs weighted by the outcome gap
                    for _ in range(max(1, len(ft) // 512)):
                        ds = rs.choice(len(by_d), size=min(16, len(by_d)), replace=False, p=pdd)
                        b = torch.tensor(np.concatenate([rs.choice(by_d[j], size=min(32, len(by_d[j])), replace=False)
                                                         for j in ds]), device=_dev)
                        s_, yb, db = net(Xd[b], Dd[b]), Yd[b], Dd[b]
                        w_ = (yb[:, None] - yb[None, :]).clamp(min=0) * (db[:, None] == db[None, :])
                        lo = (torch.nn.functional.softplus(-(s_[:, None] - s_[None, :])) * w_).sum() / \
                            w_.sum().clamp(min=1e-6)
                        opt.zero_grad()
                        lo.backward()
                        opt.step()
                else:
                    perm = torch.tensor(rs.permutation(ft), device=_dev)
                    for i in range(0, len(perm), 512):
                        b = perm[i:i + 512]
                        lo = torch.nn.functional.mse_loss(net(Xd[b], Dd[b]), Yd[b])
                        opt.zero_grad()
                        lo.backward()
                        opt.step()
                net.eval()
                with torch.no_grad():
                    if loss == "rank":   # minus the size-weighted within-department correlation on the held-out 10%
                        sv = net(Xd[va], Dd[va]).float().cpu().numpy()
                        cs = ws = 0.0
                        for d in np.unique(dva):
                            mm = dva == d
                            if mm.sum() >= 5 and np.std(yva[mm]) > 0 and np.std(sv[mm]) > 0:
                                cs += mm.sum() * np.corrcoef(sv[mm], yva[mm])[0, 1]
                                ws += mm.sum()
                        vl = -cs / max(ws, 1.0)
                    else:
                        vl = torch.nn.functional.mse_loss(net(Xd[va], Dd[va]), Yd[va]).item()
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= MLP["patience"]:
                        break
            net.load_state_dict(state)
            net.eval()
            at = torch.tensor(app, device=_dev)
            with torch.no_grad():
                return net(Xd[at], Dd[at]).float().cpu().numpy(), _ep + 1, best

        out = np.full(len(ids), np.nan)
        okt = okm[pos_tr]
        _mf = fold_i if MLP_FOLD == "random" else \
            (pd.util.hash_array(pc_all.reindex(tr.index).values.astype(np.int64)) % 5).astype(int)
        okf = okt & ~_white[pos_tr]                      # E15c: rows used for fitting (all okt rows get predictions)
        jobs = [(pos_tr[(_mf != fo) & okf], pos_tr[(_mf == fo) & okt]) for fo in range(5)]
        jobs.append((pos_tr[okf], pos_te[okm[pos_te]]))
        for j, (fit, app) in enumerate(jobs):
            acc = 0
            for b in range(MLP["bags"]):
                pr, ne, bl = _fit_pred(fit, app, SEED * 1000 + j * 10 + b)
                acc = acc + pr / MLP["bags"]
            out[app] = acc
            print(f"E10m fit {j}: {ne} epochs, inner val mse {bl:.4f}", flush=True)
        os.makedirs(_mdir, exist_ok=True)
        np.save(path, out)
        _o = out[pos_tr]; _m = np.isfinite(_o)
        _msg = f"E10m OOF corr with target: mlp {np.corrcoef(_o[_m], _t[_m])[0, 1]:.4f}"
        if "img_score" in IMGF:
            _r = IMGF["img_score"].values[pos_tr]; _m2 = _m & np.isfinite(_r)
            _msg += (f", ridge {np.corrcoef(_r[_m2], _t[_m2])[0, 1]:.4f}, mlp vs ridge "
                     f"{np.corrcoef(_r[_m2], _o[_m2])[0, 1]:.4f}")
        print(_msg, flush=True)
        del Xd, Dd, Yd
        return out

    if MLP["on"]:
        IMGF["img_mlp"] = _probe(_tab_main)
    if MLP["on"] and RANK_PROBE["on"]:
        # E11c: ranking head; a within-department loss leaves department offsets arbitrary, so the feature is the
        # within-department z-score (mean / sd over the department's train rows)
        _rk = pd.Series(_probe(False, "rank"), index=ids)
        _dg = pd.Series(dep_ids, index=ids)
        _st = _rk.iloc[pos_tr].groupby(_dg.iloc[pos_tr].values).agg(["mean", "std"])
        IMGF["img_rank"] = ((_rk - _dg.map(_st["mean"])) / _dg.map(_st["std"]).replace(0, np.nan)).values
    if NOV["on"]:
        # E10o: pool = every launch of the same department (train, gap and earlier test launches) with an image,
        # launched 0..days days before the article, other colours of its product_code excluded. Images only, so all
        # pre-launch information. nov_max / nov_top5: highest / mean top-5 cosine similarity over the last `days` days;
        # nov_recent: highest over the last `recent` days; nov_lastyear: highest over launches 335..395 days earlier.
        _aid16, _P16 = _E16[_img_path]
        _fdu = pd.concat([fd_all, te["first_day"]]).astype("int64")
        _fdu = _fdu[~_fdu.index.duplicated()]
        _pid = _fdu.index[_fdu.index.isin(_aid16)]
        prow = pd.Index(_aid16).get_indexer(_pid)           # pool rows in the float16 file matrix
        pdp = dep_all.reindex(_pid).values
        pfd = _fdu.reindex(_pid).values
        ppc = pc_all.reindex(_pid).values
        pidv = _pid.values.astype(np.int64)
        pcq = pc_all.reindex(ids).values
        aidv = ids.values.astype(np.int64)
        nc = {n: np.full(len(ids), np.nan) for n in NOV["cols"]}
        for d in np.unique(dep_ids):
            q = np.where((dep_ids == d) & hi)[0]
            p = np.where(pdp == d)[0]
            if len(q) == 0 or len(p) < 10:
                continue
            Epd = _P16[prow[p]].astype(np.float32)
            for s0 in range(0, len(q), 1000):
                qq = q[s0:s0 + 1000]
                S = Ei[qq] @ Epd.T
                dd = fdv[qq][:, None] - pfd[p][None, :]
                base = (pcq[qq][:, None] != ppc[p][None, :]) & (aidv[qq][:, None] != pidv[p][None, :])
                m = base & (dd >= 0) & (dd <= NOV["days"])
                n_ = m.sum(1)
                Sm = np.where(m, S, -np.inf)
                kk = min(5, len(p))
                top = -np.partition(-Sm, kk - 1, axis=1)[:, :kk]
                ok = n_ >= 5
                nc["nov_n"][qq] = n_
                nc["nov_max"][qq[ok]] = top.max(1)[ok]
                nc["nov_top5"][qq[ok]] = top.mean(1)[ok]
                for name, lo_, hi_ in (("nov_recent", 0, NOV["recent"]), ("nov_lastyear", 335, 395)):
                    mr = base & (dd >= lo_) & (dd <= hi_)
                    v = np.where(mr, S, -np.inf).max(1)
                    okr = mr.any(1)
                    nc[name][qq[okr]] = v[okr]
                del S, dd, base, m, Sm
        for n in NOV["cols"]:
            IMGF[n] = nc[n]
        del _P16, Epd
        _E16.clear()
    if MOM["on"]:
        # E13b visual trend momentum / E13c colour trend: per-day sales of each cluster (or colour bin) from the
        # pre-test transactions; momentum = log share of total sales over [r - w, r) vs [r - w - lag, r - lag), with
        # r = own launch day (train) or the test start (test). All time-respecting (sales before r only).
        _ndays = int(tx["day"].max()) + 1
        _refd = np.where(is_tr, fdv, cut_day).astype(np.int64)

        def _momentum(lab_all, aid_all, K, prefix, top=None):
            pos = pd.Index(aid_all).get_indexer(tx["article_id"].values)
            lab = np.where(pos >= 0, lab_all[np.maximum(pos, 0)], -1)
            ok = lab >= 0
            C = np.bincount(lab[ok].astype(np.int64) * _ndays + tx["day"].values[ok].astype(np.int64),
                            minlength=K * _ndays).reshape(K, _ndays).astype(float)
            Cc = np.concatenate([np.zeros((K, 1)), C.cumsum(1)], 1)
            Tc = Cc.sum(0)
            del pos, lab, ok, C

            def mom(l_, w, lag):
                b1, a1 = np.clip(_refd, 0, _ndays), np.clip(_refd - w, 0, _ndays)
                a0 = _refd - lag - w
                b0c, a0c = np.clip(_refd - lag, 0, _ndays), np.clip(a0, 0, _ndays)
                lc = np.maximum(l_, 0)
                c1, t1 = Cc[lc, b1] - Cc[lc, a1], Tc[b1] - Tc[a1]
                c0, t0 = Cc[lc, b0c] - Cc[lc, a0c], Tc[b0c] - Tc[a0c]
                r = np.log((c1 + 5) / (t1 + 5 * K)) - np.log((c0 + 5) / (t0 + 5 * K))
                return np.where((a0 >= 0) & (l_ >= 0), r, np.nan)
            spec = {"yoy4": (28, 364), "yoy8": (56, 364), "prev8": (56, 56)}
            gi = pd.Index(aid_all).get_indexer(ids)
            lid = np.where(gi >= 0, lab_all[np.maximum(gi, 0)], -1)
            for nm, (w, lag) in spec.items():
                IMGF[f"{prefix}_{nm}"] = mom(lid, w, lag)
                if top is not None:     # similarity-weighted over the article's 3 nearest clusters
                    idx3, w3 = top
                    acc = sum(w3[:, j] * np.nan_to_num(mom(idx3[:, j], w, lag)) for j in range(idx3.shape[1]))
                    valid = ~np.isnan(mom(idx3[:, 0], w, lag))
                    IMGF[f"{prefix}3_{nm}"] = np.where(valid, acc, np.nan)
        _aidm, _E16m = _E16[_img_path] if _img_path in _E16 else _load16(_img_path)
        if MOM["k"]:
            from sklearn.cluster import MiniBatchKMeans
            _fit = np.isin(_aidm, fd_all.index[fd_all.values < cut_day].values)
            km = MiniBatchKMeans(n_clusters=MOM["k"], random_state=SEED, batch_size=4096, n_init=3)
            km.fit(_E16m[_fit].astype(np.float32))
            _lab = np.concatenate([km.predict(_E16m[s:s + 20000].astype(np.float32))
                                   for s in range(0, len(_E16m), 20000)])
            _cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
            _S = Ei @ _cen.T.astype(np.float32)                 # ids x K cosine similarity
            _i3 = np.argsort(-_S, axis=1)[:, :3]
            _s3 = np.take_along_axis(_S, _i3, 1)
            _w3 = np.exp((_s3 - _s3[:, :1]) / 0.05)
            _w3 /= _w3.sum(1, keepdims=True)
            _i3 = np.where(hi[:, None], _i3, -1)
            _momentum(_lab, _aidm, MOM["k"], f"mom{MOM['k']}", top=(_i3, _w3))
            del _S, _lab
        if MOM["colour"]:
            # dominant garment colour bin from photo_pix.parquet: 4 achromatic bins by value (sat < 0.15), else 12 hue
            # bins x dark / light
            _pp = pd.read_parquet(os.path.join(_c, "photo_pix.parquet")).set_index("article_id")
            _h, _s, _v = _pp["px_dom_h"].values, _pp["px_dom_s"].values, _pp["px_dom_v"].values
            _ach = np.digitize(_v, [0.25, 0.6, 0.85])
            _chr = 4 + (np.floor(_h * 12).clip(0, 11) * 2 + (_v >= 0.5)).astype(int)
            _bin = np.where(_s < 0.15, _ach, _chr).astype(np.int64)
            _momentum(_bin, _pp.index.values.astype(np.int64), 28, "colmom")
        del _E16m
    if use["pca"]:
        from sklearn.decomposition import PCA
        k = max(E10["pca"], E10_W0["pca"])
        pca = PCA(k, random_state=SEED).fit(Ei[pos_tr[hi[pos_tr]]])
        Z = pca.transform(Ei).astype("float32"); Z[~hi] = np.nan
        for j in range(k):
            IMGF[f"img_pc{j}"] = Z[:, j]
    if use["knn"] or use["trend"]:
        # point-in-time pools: train articles j of the same department whose 7-week outcome finished before the
        # query's cutoff (own launch day for train, test start for test): first_day_j + 56 <= cut_i, j != i.
        K = max(E10["knn"], E10_W0["knn"]) or 20
        pcv = pc_all.reindex(ids).values
        cols = {n: np.full(len(ids), np.nan) for n in
                ["knn_rel_mean", "knn_rel_q90", "knn_rel_wmean", "knn_sim_mean", "knn_pool_n",
                 "trend_win_minus_lose", "trend_win_sim"]}
        for d in np.unique(dep_ids):
            q = np.where((dep_ids == d) & hi)[0]
            p = q[is_tr[q]]
            if len(p) < 5:
                continue
            S = Ei[q] @ Ei[p].T                                     # cosine similarity, |q| x |p|
            fin = (fdv[p][None, :] + 56 <= cutv[q][:, None]) & (q[:, None] != p[None, :])
            if not KNN_SAME_PC:
                fin &= pcv[q][:, None] != pcv[p][None, :]
            lyp = ly_tr[p]
            npool = fin.sum(1)
            cols["knn_pool_n"][q] = npool
            pool_mean = (fin * lyp[None, :]).sum(1) / np.maximum(npool, 1)
            Sm = np.where(fin, S, -np.inf)
            kk = min(K, len(p))
            top = np.argpartition(-Sm, kk - 1, axis=1)[:, :kk]
            ts = np.take_along_axis(Sm, top, 1)
            valid = np.isfinite(ts)
            nv = valid.sum(1)
            rel = lyp[top] - pool_mean[:, None]
            okq = nv >= 5
            relm = np.where(valid, rel, np.nan)
            w = np.where(valid, np.exp((np.where(valid, ts, 0) - 1) / 0.05), 0)
            cols["knn_rel_mean"][q[okq]] = np.nanmean(relm[okq], 1)
            cols["knn_rel_q90"][q[okq]] = np.nanquantile(relm[okq], 0.9, axis=1)
            cols["knn_rel_wmean"][q[okq]] = ((w * np.nan_to_num(rel)).sum(1) / np.maximum(w.sum(1), 1e-12))[okq]
            cols["knn_sim_mean"][q[okq]] = np.nanmean(np.where(valid, ts, np.nan)[okq], 1)
            # E10c visual trend: recent finished launches (launched in the 91 days before cut - 56): similarity to
            # the pool's winners (top 10% by units) minus similarity to its losers (bottom 50%), per weekly cutoff
            cw = (cutv[q] // 7) * 7
            for c in np.unique(cw):
                qi = np.where(cw == c)[0]
                rp = (fdv[p] + 56 <= c) & (fdv[p] + 56 + TREND_DAYS > c)
                if rp.sum() < 20:
                    continue
                yy = lyp[rp]
                hiq, loq = np.quantile(yy, 0.9), np.quantile(yy, 0.5)
                Er = Ei[p[rp]]
                cwin = Er[yy >= hiq].mean(0); clos = Er[yy <= loq].mean(0)
                sw, sl = Ei[q[qi]] @ cwin, Ei[q[qi]] @ clos
                cols["trend_win_minus_lose"][q[qi]] = sw - sl
                cols["trend_win_sim"][q[qi]] = sw
            del S, fin, Sm
        for n, v in cols.items():
            IMGF[n] = v
    del Ei


def e10_cols(cfg, w0=False):
    c = ["trait_score"] if TRAIT_SCORE else []
    if cfg["pca"]:
        c += [f"img_pc{j}" for j in range(cfg["pca"])]
    if cfg["score"]:
        c += ["img_score"] + (["img2_score"] if IMG_FILE2 else []) + (["img_rscore"] if IMG_RESID and not w0 else [])
    if cfg["knn"]:
        c += ["knn_rel_mean", "knn_rel_q90", "knn_rel_wmean", "knn_sim_mean", "knn_pool_n"]
    if cfg["trend"]:
        c += ["trend_win_minus_lose", "trend_win_sim"]
    if cfg["ctxt"]:
        c += ["ctxt_score"]
    if MLP["on"] and (MLP["w0"] or not w0):
        c += ["img_mlp"] + (["tab_mlp"] if MLP_TAB == "both" and ENS_TAB and not w0 else [])
    if MLP["on"] and RANK_PROBE["on"] and (RANK_PROBE["w0"] if w0 else RANK_PROBE["w1"]):
        c += ["img_rank"]
        if RANK_PROBE.get("replace"):
            c.remove("img_mlp")
    if MOM["on"] and (MOM["w0"] if w0 else MOM["w1"]):
        sp = ["yoy4", "yoy8", "prev8"]
        if MOM["k"]:
            c += [f"mom{MOM['k']}_{s}" for s in sp] + [f"mom{MOM['k']}3_{s}" for s in sp]
        if MOM["colour"]:
            c += [f"colmom_{s}" for s in sp]
    if NOV["on"] and (NOV["w0"] if w0 else NOV["w1"]):
        c += list(NOV["cols"])
    return c


# E11b: photo-type (zero-shot ViT-L-14 prompts) and pixel features (brightness, contrast, saturation, background share,
# dominant garment colour) from photo_stats.py; pre-launch information, W=0 model (w1: also the W>=1 models)
PHOTO = dict(on=False, w1=False, cols=[], src="all")   # E11b: W0 uc +0.008 seed 0 (4/7), -0.002 seed 1: not kept
# E27 (src="pix", 16 garment-pixel colour stats): W0+W>=1 -0.0035 (5/7 falls), W0 uc 0.5729; W0 only: uc +0.0070
# (6/7) seed 0 / +0.0024 seed 1, wc +0.0014 / -0.0054: mixed, not kept
PHOTO.update(globals().get("_OVERRIDE", {}).get("PHOTO", {}))   # defined after the override loop, so apply it here
# E27: src="pix" = garment-pixel colour statistics only (no CLIP, no zero-shot labels, no background colour)
if PHOTO["on"]:
    import os as _os
    _pp = pd.read_parquet(_os.path.expanduser("~/.cache/hm/photo_pix.parquet")).set_index("article_id")
    if PHOTO.get("src") == "pix":
        _ph = _pp.drop(columns=["px_bg_r", "px_bg_g", "px_bg_b", "px_dom_h"])
    else:
        _ph = pd.read_parquet(_os.path.expanduser("~/.cache/hm/photo_type.parquet")).set_index("article_id").join(
            _pp, how="outer")
    _ph = _ph.reindex(ids)
    for _col in _ph.columns:
        IMGF[_col] = _ph[_col].values.astype("float32")
    PHOTO["cols"] = list(_ph.columns)
    del _ph
IMG_E, IMG_E0 = e10_cols(E10), e10_cols(E10_W0, w0=True)
IMG_E0 = IMG_E0 + PHOTO["cols"]
IMG_E = IMG_E + (PHOTO["cols"] if PHOTO["w1"] else [])

# ---- E10f: style (launch-wave) pooling. A wave = the colours of one product_code launched within 7 days of the
# wave's first colour (as eval_v2's style metric). For article i, pool over the wave's colours j launched on or before
# i (first_day_j <= first_day_i, i included): their first-W-day units are all known by day first_day_i + W.
WAVE = dict(units=False, img=False)
_pcw = pc_all.reindex(ids).values
_fdw = first_day.loc[ids].values.astype(np.int64)
wave_id = np.empty(len(ids), dtype=np.int64); _k = -1; _prev = None; _start = 0
for _i in np.lexsort((_fdw, _pcw)):
    if _pcw[_i] != _prev or _fdw[_i] > _start + 7:
        _k += 1; _prev = _pcw[_i]; _start = _fdw[_i]
    wave_id[_i] = _k


def wave_pool(v, how="sum"):
    """per article: aggregate of v over same-wave colours launched on or before it (v aligned to ids)."""
    d = pd.DataFrame({"w": wave_id, "fd": _fdw, "v": v})
    g = d.groupby(["w", "fd"])["v"].agg(["sum", "count", "max"]).reset_index().sort_values(["w", "fd"])
    g["csum"] = g.groupby("w")["sum"].cumsum(); g["ccnt"] = g.groupby("w")["count"].cumsum()
    g["cmax"] = g.groupby("w")["max"].cummax()
    m = d.merge(g, on=["w", "fd"], how="left")
    return {"sum": m["csum"].values, "count": m["ccnt"].values, "mean": (m["csum"] / m["ccnt"]).values,
            "max": m["cmax"].values}[how]


def wave_features(f):
    out = pd.DataFrame(index=f.index)
    if WAVE["units"]:
        u = f["units"].reindex(ids).values
        out["wave_units"] = pd.Series(wave_pool(u), index=ids).reindex(f.index).values
        out["wave_n"] = pd.Series(wave_pool(u, "count"), index=ids).reindex(f.index).values
        out["wave_share"] = f["units"].values / np.maximum(out["wave_units"].values, 1)
        out["wave_units_per_colour"] = out["wave_units"] / out["wave_n"]
    if WAVE["img"] and "img_score" in IMGF:
        sc = IMGF["img_score"].reindex(ids).fillna(0).values
        out["wave_img_mean"] = pd.Series(wave_pool(sc, "mean"), index=ids).reindex(f.index).values
        out["wave_img_max"] = pd.Series(wave_pool(sc, "max"), index=ids).reindex(f.index).values
    return out


# ---- C2: E7c from claude/early-v3-ca58e3 (32857a7), ported onto the image model. Launch wave = other colours of the
# same product_code launched within 7 days before .. W-1 days after this one. Point-in-time: a sibling's rows count
# only at its age < max(WINDOWS) and before day d + W. The style model sees all article features, images included.
E7 = False   # C2 (0bd1bb4): +0.0020 vs d53a95a, falls 4/7, style_uc +0.0064; not merged
if E7:
    fd_u = pd.concat([fd_all, te["first_day"]]).astype("int64")
    fd_u = fd_u[~fd_u.index.duplicated()]
    U = fd_u.index
    pc_u = pc_all.reindex(U).values
    MW = max(WINDOWS)
    C = np.zeros(len(U) * MW, dtype=np.int64)
    pos = U.get_indexer(tx["article_id"].values)
    ag = tx["day"].values - fd_u.values[pos]
    mk = (pos >= 0) & (ag >= 0) & (ag < MW)
    C += np.bincount(pos[mk].astype(np.int64) * MW + ag[mk], minlength=len(U) * MW)
    ter = split.test_early(MW)
    pos = U.get_indexer(ter["article_id"].values)
    C += np.bincount(pos.astype(np.int64) * MW + ter["age"].values.astype(np.int64), minlength=len(U) * MW)
    C = C.reshape(len(U), MW)
    del pos, ag, mk, ter
    A = pd.DataFrame({"a": np.arange(len(U)), "pc": pc_u, "d": fd_u.values})
    pairs = A[A["a"].isin(U.get_indexer(ids))].merge(A, on="pc", suffixes=("", "_s"))
    pairs = pairs[(pairs["a"] != pairs["a_s"]) & (pairs["d_s"] >= pairs["d"] - 7) & (pairs["d_s"] <= pairs["d"] + MW - 1)]
    P_off = (pairs["d_s"] - pairs["d"]).values
    P_a = U[pairs["a"].values]
    P_cs = np.concatenate([np.zeros((len(pairs), 1), dtype=np.int64), C[pairs["a_s"].values].cumsum(axis=1)], axis=1)
    P_s = U[pairs["a_s"].values]
    del pairs, A, C
    # two-level pairs: siblings in the same set (train with train, test with test), so the style target is known on train
    P_same = (np.isin(P_a, tr.index) & np.isin(P_s, tr.index)) | (np.isin(P_a, te.index) & np.isin(P_s, te.index))
    P_y = tr["y"].reindex(P_s).fillna(0).values


def two_level(W, F):
    """Style level: Tweedie on the visible wave's pooled future units. Colour level: empirical-Bayes early share,
    (own + a * pi) / (pooled + a), pi = own share of the wave's visible selling days, a fitted on train."""
    vis = np.clip(W - P_off, 0, MW)
    m = P_same & (vis > 0)
    d = pd.DataFrame({"a": P_a[m], "u": P_cs[np.where(m)[0], vis[m]], "days": vis[m], "y": P_y[m], "n": 1})
    g = d.groupby("a")[["u", "days", "y", "n"]].sum().reindex(ids).fillna(0)
    own = F["units"].values
    pool = own + g["u"].values
    pi = W / (W + g["days"].values)
    multi = g["days"].values > 0
    itr = np.arange(len(tr))
    T_tr = tr["y"].values + g["y"].values[itr]
    mt = multi[itr] & (T_tr > 0)
    sh_true = tr["y"].values[mt] / T_tr[mt]
    errs = {}
    for a in (0.5, 1, 2, 4, 8, 16, 32):
        sh = (own[itr][mt] + a * pi[itr][mt]) / (pool[itr][mt] + a)
        errs[a] = float((T_tr[mt] * (sh - sh_true) ** 2).sum())
    a = min(errs, key=errs.get)
    share = np.where(multi, (own + a * pi) / (pool + a), 1.0)
    S = F.copy()
    S["st_n"] = 1 + g["n"].values
    S["st_pool_u"] = pool
    S["st_pool_rate"] = pool / (W + g["days"].values)
    S["st_share"] = np.where(multi, share, np.nan)
    print(f"E7 W={W}: alpha {a}, multi-colour share train {multi[itr].mean():.3f} test {multi[len(tr):].mean():.3f}")
    prm = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.8, verbose=-1, objective="tweedie", tweedie_variance_power=1.3,
               random_state=SEED, num_threads=NUM_THREADS, extra_trees=True)
    Str, Ste = S.loc[tr.index], S.loc[te.index]
    fo = pd.util.hash_array(pc_all.loc[tr.index].values.astype(np.int64)) % 5
    oof = np.zeros(len(tr))
    for k in range(5):
        mdl = lgb.LGBMRegressor(**prm).fit(Str[fo != k], T_tr[fo != k], categorical_feature=ATTRS)
        oof[fo == k] = np.log(mdl.predict(Str[fo == k]))
    pte = np.log(lgb.LGBMRegressor(**prm).fit(Str, T_tr, categorical_feature=ATTRS).predict(Ste))
    lsh = np.log(np.maximum(share, 1e-6))
    return pd.DataFrame({"st_logT": np.concatenate([oof, pte]), "st_logshare": lsh,
                         "st_two_level": np.concatenate([oof, pte]) + lsh}, index=ids)


preds = {}

# The pre-launch (W=0) model runs first, so the W>=1 models can use its forecast (E10y).
# E10s: the pre-launch model may also use what is known before launch but was left out: the earlier colours' first-28-day
# sales (SIB, point-in-time) and the seasonal department prior (SEAS); tweedie + bag of 3 as the W>=1 models.
# E10u price: the launch price vs the department median. A retailer sets it before launch; here it is only visible as
# the mean price of the launch-day transactions (every article sells on its day 0), so it carries a faint trace of the
# day-0 channel mix.
# price="cn": channel-normalised, so the day-0 online/store mix (itself predictive, -0.20) can't leak through the
# price: each channel's day-0 mean price / that channel's department median over train launches, averaged over the
# channels the article sold in on day 0 (diag_price0.py, price0_check.txt).
W0_PLUS = dict(sib=True, seas=True, tweedie=True, price="cn")
W0_TREE = (31, 20)    # E10x: (num_leaves, min_child_samples) of the pre-launch bag; (15, 50): W0 uc 0.547 vs 0.566;
                      # (63, 20): 0.568 / wc 0.255 (noise)
F = build_features(1).join(TXT).join(IMGF[IMG_E0]).join(SIB).join(SEAS)
if W0_PLUS["price"] == "cn":
    _e0 = pd.concat([early_tr[early_tr["age"] == 0], split.test_early(1)], ignore_index=True)
    _e0 = _e0[_e0["age"] == 0]
    _pc = _e0.groupby(["article_id", "sales_channel_id"])["price"].mean().rename("p").reset_index()
    _pc["dept"] = art_dep.reindex(_pc["article_id"].values).values
    _ref = _pc[_pc["article_id"].isin(tr.index)].groupby(["dept", "sales_channel_id"])["p"].median()
    _pc["r"] = _pc["p"].values / _ref.reindex(pd.MultiIndex.from_arrays([_pc["dept"], _pc["sales_channel_id"]])).values
    F["price0_cn"] = _pc.groupby("article_id")["r"].mean().reindex(F.index).values
    _pp = globals().get("_OVERRIDE", {}).get("PRICE0_PLAN", "")
    if _pp:   # E34 ship.py: planned launch prices, read only for test launches with no launch-day sales yet
        _pl = pd.read_parquet(_pp)
        _need = F.index[F["price0_cn"].isna()].intersection(te.index)
        _pl = _pl[_pl["article_id"].isin(_need)].copy()
        _pl["dept"] = art_dep.reindex(_pl["article_id"].values).values
        _pl["r"] = _pl["price"].values / _ref.reindex(pd.MultiIndex.from_arrays(
            [_pl["dept"], _pl["sales_channel_id"].astype(_pc["sales_channel_id"].dtype)])).values
        _fill = _pl.groupby("article_id")["r"].mean()
        F.loc[_fill.index, "price0_cn"] = _fill.values
        print(f"E34: planned launch price used for {len(_fill)} of {len(te)} launches without launch-day sales",
              flush=True)
        del _pl, _need, _fill
    del _e0, _pc, _ref
# E12a launch plan (known to the buyer before launch): colours of the same product launched within +-3 days, launches
# of the same department within +-3 days, and same-product colours launched the same day. Counts over all launches
# (train, gap and test), from per-(key, day) counts shifted by -3..+3 days.
W0_PLUS["plan"] = False   # E12a: W0 uc 0.5609 vs 0.5659, wc 0.2581: not kept
if W0_PLUS["plan"]:
    _fdu = pd.concat([fd_all, te["first_day"]]).astype("int64")
    _fdu = _fdu[~_fdu.index.duplicated()]
    _L = pd.DataFrame({"pc": pc_all.reindex(_fdu.index).values, "dep": dep_all.reindex(_fdu.index).values,
                       "d": _fdu.values})
    _q = pd.DataFrame({"pc": pc_all.reindex(F.index).values, "dep": art_dep.reindex(F.index).values,
                       "d": first_day.reindex(F.index).values.astype("int64")}, index=F.index)
    for _key, _name in (("pc", "plan_ncol"), ("dep", "plan_dept")):
        _cnt = _L.groupby([_key, "d"]).size()
        _acc = np.zeros(len(_q))
        for _k in range(-3, 4):
            _acc += _cnt.reindex(pd.MultiIndex.from_arrays([_q[_key].values, _q["d"].values + _k])).fillna(0).values
        F[_name] = _acc
    F["plan_ncol_day"] = _L.groupby(["pc", "d"]).size().reindex(
        pd.MultiIndex.from_arrays([_q["pc"].values, _q["d"].values])).fillna(0).values
    del _L, _q
pre_cols = (ATTRS + ["launch_month", "launch_dow"] + (["text_score"] if E10_W0["text"] else []) + IMG_E0
            + (["plan_ncol", "plan_dept", "plan_ncol_day"] if W0_PLUS["plan"] else [])
            + (list(SIB.columns) if W0_PLUS["sib"] else []) + (["te_dep_month"] if W0_PLUS["seas"] else [])
            + {False: [], True: ["price_vs_dept"], "cn": ["price0_cn"]}[W0_PLUS["price"]])
PT_PRICE = pd.Series(np.nan, index=ids, name="price0_ptype")
if FEATURE_MODE in ("imgtext", "imgattr"):
    # launch-day price per channel / the product type x channel median over train launches, averaged over channels
    _e0 = pd.concat([early_tr[early_tr["age"] == 0], split.test_early(1)], ignore_index=True)
    _e0 = _e0[_e0["age"] == 0]
    _pc = _e0.groupby(["article_id", "sales_channel_id"])["price"].mean().rename("p").reset_index()
    _pc["k"] = split.articles["product_type_no"].reindex(_pc["article_id"].values).values
    _ref = _pc[_pc["article_id"].isin(tr.index)].groupby(["k", "sales_channel_id"])["p"].median()
    _pc["r"] = _pc["p"].values / _ref.reindex(pd.MultiIndex.from_arrays([_pc["k"], _pc["sales_channel_id"]])).values
    PT_PRICE = _pc.groupby("article_id")["r"].mean().reindex(ids).rename("price0_ptype")
    F["price0_ptype"] = PT_PRICE.reindex(F.index).values
    pre_cols = (["launch_month", "launch_dow", "text_score"] + IMG_E0 + ["price0_ptype"]
                + (GENERIC_ATTRS if FEATURE_MODE == "imgattr" else []))
    del _e0, _pc, _ref
_cat0 = [c for c in ATTRS if c in pre_cols]
if W0_PLUS["tweedie"]:
    p = 0
    W0_BAG = 3     # E12b: bag size of the pre-launch model; 10: uc 0.5655 vs 0.5659 (no gain)
    W0_RECENCY = 0     # E12d: sample weight exp(-(test start - launch day) / tau) in the W=0 fit (0 = off);
                       # tau 180: uc +0.005 (4/7), tau 365: +0.003 (4/7). Not kept
    _w0w = (np.exp(-(cut_day - first_day.loc[tr.index].values.astype(float)) / W0_RECENCY) if W0_RECENCY else None)
    for b in range(W0_BAG):
        m0 = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=W0_TREE[0], min_child_samples=W0_TREE[1],
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                               objective="tweedie", tweedie_variance_power=1.3, random_state=SEED * 100 + b,
                               num_threads=NUM_THREADS, extra_trees=True)
        m0.fit(F.loc[tr.index, pre_cols], tr["y"], sample_weight=_w0w, categorical_feature=_cat0)
        p = p + np.log1p(m0.predict(F.loc[te.index, pre_cols])) / W0_BAG   # log1p scale, as the L2 model
    preds[0] = p
else:
    m0 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1,
                           random_state=SEED, num_threads=NUM_THREADS)
    m0.fit(F.loc[tr.index, pre_cols], ytr, categorical_feature=ATTRS)
    preds[0] = m0.predict(F.loc[te.index, pre_cols])

# E10y: stacked pre-launch prior for the W>=1 models: the pre-launch model's forecast (log1p units; out-of-fold on the
# 5 random folds for train articles, the full pre-launch model for test) and the early-sales surprise against it.
STACK_W0 = False   # E10y: +0.0011, falls 3/7 (not merged)
PRE = pd.DataFrame(index=ids)
if STACK_W0:
    oof0 = np.zeros(len(tr))
    for fo in range(5):
        fi, ap_ = tr.index[fold_t != fo], tr.index[fold_t == fo]
        mo = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=W0_TREE[0], min_child_samples=W0_TREE[1],
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                               objective="tweedie", tweedie_variance_power=1.3, random_state=SEED * 100 + 10 + fo,
                               num_threads=NUM_THREADS, extra_trees=True)
        mo.fit(F.loc[fi, pre_cols], tr["y"].loc[fi], categorical_feature=ATTRS)
        oof0[fold_t == fo] = np.log1p(mo.predict(F.loc[ap_, pre_cols]))
    PRE["pre_pred"] = np.concatenate([oof0, np.asarray(preds[0], dtype=float)])

for W in WINDOWS:
    F = build_features(W).join(SIB).join(SEAS).join(TXT).join(IMGF[IMG_E]).join(PRE)
    if STACK_W0:
        F["units_vs_pre"] = np.log1p(F["units"]) - F["pre_pred"]
    F = F.join(wave_features(F))
    if E7:
        F = F.join(two_level(W, F))
    _sets = ([[c for c in F.columns if c != "tab_mlp"], [c for c in F.columns if c != "img_mlp"]]
             if ENS_TAB and "tab_mlp" in F.columns else [list(F.columns)])
    if FEATURE_MODE in ("imgtext", "imgattr"):
        F = F.join(PT_PRICE)
        _sets = [EARLY_BASIC + ["launch_month", "launch_dow", "text_score"] + IMG_E + ["price0_ptype"]
                 + (GENERIC_ATTRS if FEATURE_MODE == "imgattr" else [])]
    p = 0
    for cs in _sets:
        for b in range(3):   # small bag: average log-predictions of 3 subsampled models
            mdl = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                    objective="tweedie", tweedie_variance_power=1.3, random_state=SEED * 100 + b,
                                    num_threads=NUM_THREADS, extra_trees=True)
            mdl.fit(F.loc[tr.index, cs], tr["y"], categorical_feature=[c for c in ATTRS if c in cs])
            p = p + np.log(mdl.predict(F.loc[te.index, cs])) / (3 * len(_sets))
    preds[W] = p

report(preds)
