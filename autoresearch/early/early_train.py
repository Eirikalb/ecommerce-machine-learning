"""Agent-edited file for the early-winner loop. Starts as a port of the notebook's section-4 model."""
import os
import warnings

import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
import numpy as np
import pandas as pd

from early_prepare import NUM_THREADS, SEED, WINDOWS, load_split, product_groups, report

warnings.filterwarnings("ignore")
split = load_split()

USE_E7 = True    # ablation switch: launch-wave two-level features (E7c/E7d)
USE_WX = True   # ablation switch: E11 weather features
USE_TXT = False  # E31 ablation switches: TF-IDF text score, CLIP image features, E18 customer signals
USE_IMG = True
USE_CUST = True
USE_BREL = False  # E33 (discarded)
WEIGHT_HL = 0    # E42: training-weight half-life in weeks of launch age (0 = off)
LOCK_W = 0.25     # E42/E43: weight of Mar-Jun 2020 lockdown launches (W=0 model only)
W0_PRICE_SEASON = True   # E49: W=0 also uses the launch price; same-calendar-months training launches x2
RANK_BLEND = False  # E71: percentile-target LightGBM blend (discarded: -0.022..-0.037 full H&M, -0.009 replica)
MLP_BLEND = False   # E70: MLP blend (discarded: +0.001 full H&M, -0.007 replica)
USE_PTPOOL = False  # E74: product-type prior pooled across depts (discarded: replica +0.001, W0 -0.010)
USE_REACH = False   # E62b: point-in-time audience reach (reach_build.py); discarded (-0.010 on windows 0-3)
USE_COPUR = False   # E64b (discarded: -0.004..-0.006 on windows 0-2)
USE_LADDER = False  # E67: price ladder position within product type, last 8 weeks (discarded: +0.000, 4/7 falls)
#: co-purchase pull from raw baskets (point-in-time)
USE_BUYERQ = False  # E63 (discarded: -0.004..-0.018 on windows 0-3): quality of early buyers (point-in-time purchase history)
PRICE_W = False   # E103: price-weighted training (opt-in via EARLY_FLAGS=PRICE_W=1)
USE_HMDEC = True  # E90: keep the features that encode H&M's decisions (earlier colours, online share, launch count)
STALE_MONTHS = 0  # E84: simulate a model retrained this many months ago (0 = retrained for every window)
W0_BAG = 1       # E53: bag of subsampled W=0 models (3 tried: +0.0004, falls 4/7; discarded)
W0_FULL = True    # E43: the W=0 model uses all pre-launch features (text, photo, earlier colours, seasonal prior)
# E117 (both on) won the 7 windows (+0.0108 over 4 seeds) but lost the untouched Aug 2020 holdout in 4/4 seeds
# (0.621 vs 0.658; the MLP probe vs photos-only -0.046 [-0.087, -0.001], E126). Default back to the pre-E117 model.
# E129: photos-only (IMG_L14 on, IMG_MLP off) on the 7 windows over 4 seeds: 0.6184 vs 0.6194 (-0.0010 [-0.0124,
# +0.0104], ahead 4/7). Not at least as good, so it is not the default either.
IMG_L14 = False   # E117: images loop's photo embedding (OpenCLIP ViT-L/14) for img_score + img_pc0..7, not ViT-B/32
IMG_MLP = False   # E117: images loop's photo + text network (E10n, a30e8be) as img_mlp, in the W>=1 and W=0 models
INSET = 0         # E140: nested input sets (0 = all features). 2 = early sales + department and season; 3 = + price and
                  # product attributes (type, colour, pattern, garment group); 4 = + photos. Applies to W>=1 and W=0.
for _kv in [x for x in os.environ.get("EARLY_FLAGS", "").split(",") if x]:   # E72: switch overrides, e.g. USE_IMG=0
    _k, _v = _kv.split("=")
    globals()[_k] = int(_v) if _k in ("W0_BAG", "STALE_MONTHS", "INSET") else bool(int(_v))
_SALES = ["units", "buyers", "active_days", "units_day0", "units_last_day", "units_per_buyer", "last_vs_first",
          "units_vs_grp7", "online_share", "grp7_n"]
_DEPT = ["department_no", "index_group_no", "section_no", "launch_month", "launch_dow", "te_dep_month"]
_PRICE_ATTR = ["avg_price", "price_vs_dept", "revenue", "product_type_no", "graphical_appearance_no",
               "colour_group_code", "perceived_colour_value_id", "garment_group_no"]


def inset_cols(cols):
    """E140: the columns an input set keeps (photo columns start with img_)"""
    keep = set(_SALES + _DEPT)
    if INSET >= 3:
        keep |= set(_PRICE_ATTR)
    return [c for c in cols if c in keep or (INSET >= 4 and c.startswith("img_"))]
ATTRS = ["product_type_no", "graphical_appearance_no", "colour_group_code", "perceived_colour_value_id",
         "department_no", "index_group_no", "section_no", "garment_group_no"]
tr, te = split.train, split.test
tx = split.tx
# E29 new-brand cold start (off unless EARLY_DROP_GROUP is set, via window_dump.py --env): treat an index group as a
# brand the retailer has never sold. Its train launches, its pre-test transactions and its launch history are removed,
# so its test launches have only their own early sales, attributes, text and photo.
DROP_GROUP = os.environ.get("EARLY_DROP_GROUP", "")
ONBOARD_WEEKS = int(os.environ.get("EARLY_ONBOARD_WEEKS", "0"))   # E32: the brand joined this many weeks before test start
if DROP_GROUP:
    _gart = split.articles.index[split.articles["index_group_name"] == DROP_GROUP]
    if ONBOARD_WEEKS:   # keep the brand's launches (and their sales) from its joining day on
        _fd = split.launches.set_index("article_id")["first_day"]
        _join = split.test_start_day - 7 * ONBOARD_WEEKS
        _gart = _gart[_fd.reindex(_gart).fillna(-1).values < _join]
    tr = tr[~tr.index.isin(_gart)]
    tx = tx[~tx["article_id"].isin(_gart)]
    split.launches = split.launches[~(split.launches["article_id"].isin(_gart)
                                      & ~split.launches["article_id"].isin(te.index))]
    print(f"E29: dropped {DROP_GROUP}: train {len(tr)}, tx {len(tx)}")
if STALE_MONTHS:   # E84: a model last retrained STALE_MONTHS ago (its training launches end that much earlier)
    tr = tr[tr["first_day"].values < split.test_start_day - 56 - 30.4 * STALE_MONTHS]
DROP_PERIOD = os.environ.get("EARLY_DROP_TRAIN_PERIOD", "")   # E40: "YYYY-MM-DD,YYYY-MM-DD", off by default
if DROP_PERIOD:
    _lo, _hi = (pd.Timestamp(x) for x in DROP_PERIOD.split(","))
    _ld = split.data_start + pd.to_timedelta(tr["first_day"].astype("int64"), unit="D")
    tr = tr[~((_ld >= _lo) & (_ld <= _hi)).values]
    print(f"E40: dropped train launches {_lo.date()}..{_hi.date()}: train {len(tr)}")
ids = tr.index.append(te.index)
first_day = pd.concat([tr["first_day"], te["first_day"]])

# train articles' early rows (age < max W) from the pre-test transactions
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
# E11 weather: daily Stockholm weather (Open-Meteo archive, fetch_weather.py); climatology = day-of-year mean, +-15 days
WX = pd.read_parquet(os.path.expanduser("~/.cache/hm/weather_stockholm.parquet")).set_index("date")
_doy = WX.index.dayofyear.values
_clim = pd.Series(WX["temperature_2m_mean"].values).groupby(np.minimum(_doy, 365)).mean()
_clim = pd.Series(np.convolve(np.concatenate([_clim.values[-15:], _clim.values, _clim.values[:15]]), np.ones(31) / 31,
                              mode="valid"), index=_clim.index)
WX["tanom"] = WX["temperature_2m_mean"].values - _clim.reindex(np.minimum(_doy, 365)).values
launch_d = launch.dt.normalize()


def weather_feats(W):
    fw = WX[["temperature_2m_mean", "tanom", "precipitation_sum", "sunshine_duration"]].rolling(W).mean().shift(-(W - 1))
    out = fw.reindex(launch_d.loc[ids].values)
    out.index = ids
    out.columns = ["wx_temp", "wx_tanom", "wx_rain", "wx_sun"]
    return out


# E63 quality of early buyers, point-in-time: each early buyer's purchases and spend in [d-240, d-61) before the
# launch day d (the 61-day gap keeps the history inside the pre-test data for test launches too)
if USE_BUYERQ:
    _er = pd.concat([early_tr[["article_id", "cid", "age"]], split.test_early(max(WINDOWS))[["article_id", "cid", "age"]]],
                    ignore_index=True)
    _d = first_day.reindex(_er["article_id"].values).values.astype(np.int64)
    _o = np.lexsort((tx["day"].values, tx["cid"].values))
    _key = tx["cid"].values[_o].astype(np.int64) * 4096 + tx["day"].values[_o].astype(np.int64)
    _cs = np.concatenate([[0.0], np.cumsum(tx["price"].values[_o].astype(np.float64))])
    _c = _er["cid"].values.astype(np.int64) * 4096
    _hi = np.searchsorted(_key, _c + _d - 61); _lo = np.searchsorted(_key, _c + _d - 240)
    _er["bq_n"] = (_hi - _lo).astype("float32")
    _er["bq_spend"] = (_cs[_hi] - _cs[_lo]).astype("float32")
    del _o, _key, _cs, _c, _hi, _lo, _d
    _thr = np.quantile(_er.loc[_er["article_id"].isin(tr.index), "bq_spend"], 0.8)
    _er["bq_high"] = (_er["bq_spend"] > _thr).astype("float32")
    _er["bq_new"] = (_er["bq_n"] == 0).astype("float32")
    _er["bq_lspend"] = np.log1p(_er["bq_spend"])


# E64b co-purchase pull, point-in-time from the raw log (a retailer sees every basket up to today): a basket = one
# customer on one day. For each early purchase of a new launch (age < max W), the other items in that basket; and
# each department's top-20 sellers over the 4 weeks before the launch week (weekly units from the raw log).
if USE_COPUR:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    _er = pd.concat([early_tr[["article_id", "cid", "day", "age"]],
                     split.test_early(max(WINDOWS))[["article_id", "cid", "day", "age"]]], ignore_index=True)
    _bk = np.unique(_er["cid"].values.astype(np.int64) * 4096 + _er["day"].values.astype(np.int64))
    _pf = pq.ParquetFile(os.path.join(os.path.expanduser(os.environ.get("HM_CACHE", "~/.cache/hm")), "transactions.parquet"))
    _st = int(pd.Timestamp(pc.min(_pf.read_row_group(0, columns=["t_dat"])["t_dat"]).as_py()).normalize().value // 1000)
    _aid = np.sort(split.articles.index.values)
    _NW = 120
    _wk = np.zeros(len(_aid) * _NW, dtype=np.int32)
    _co = []
    for _i in range(_pf.num_row_groups):
        _rg = _pf.read_row_group(_i, columns=["t_dat", "cid", "article_id"])
        _dy = pc.divide(pc.subtract(pc.cast(_rg["t_dat"], pa.int64()), _st), 86_400_000_000).to_numpy().astype(np.int64)
        _a = _rg["article_id"].to_numpy()
        _c = _rg["cid"].to_numpy().astype(np.int64)
        _pos = np.searchsorted(_aid, _a)
        _wk += np.bincount(_pos * _NW + np.minimum(_dy // 7, _NW - 1), minlength=len(_aid) * _NW).astype(np.int32)
        _m = np.isin(_c * 4096 + _dy, _bk)
        _co.append(pd.DataFrame({"cid": _c[_m], "day": _dy[_m], "item": _a[_m]}))
        del _rg, _dy, _a, _c, _pos, _m
    _co = pd.concat(_co, ignore_index=True)
    _wk = _wk.reshape(len(_aid), _NW)
    _cw = np.concatenate([np.zeros((len(_aid), 1), dtype=np.int64), np.cumsum(_wk, axis=1)], axis=1)
    _dep_a = split.articles["department_no"].reindex(_aid).values
    # per early purchase row: the launch week's cutoff, its other basket items, their units in the 4 weeks before
    _er["dept"] = art_dep.reindex(_er["article_id"].values).values
    _er["cw"] = (first_day.reindex(_er["article_id"].values).values.astype(np.int64)) // 7
    _x = _er.merge(_co, on=["cid", "day"])
    _x = _x[_x["item"] != _x["article_id"]]
    _ip = np.searchsorted(_aid, _x["item"].values)
    _cwv = np.clip(_x["cw"].values, 4, _NW)
    _x["u28"] = _cw[_ip, _cwv] - _cw[_ip, _cwv - 4]
    _x["same_dep"] = _dep_a[_ip] == _x["dept"].values
    # department top-20 threshold per (department, cutoff week): 20th-highest 4-week units in the department
    _thr = {}
    _dix = {k: np.asarray(v) for k, v in pd.Series(np.arange(len(_aid))).groupby(_dep_a).groups.items()}
    for (_g, _w), _ in _x.groupby(["dept", "cw"]).groups.items():
        _mm = _dix.get(_g, np.array([], dtype=int))
        _u = _cw[_mm, min(max(_w, 4), _NW)] - _cw[_mm, min(max(_w, 4), _NW) - 4]
        _thr[(_g, _w)] = np.sort(_u)[-20] if len(_u) >= 20 else 1
    _x["top20"] = _x["same_dep"] & (_x["u28"] >= np.array([_thr[k] for k in zip(_x["dept"].values, _x["cw"].values)]))
    _x["lu28"] = np.log1p(_x["u28"])
    _bas = _x.groupby(["article_id", "cid", "day", "age"]).agg(top=("top20", "max"), lu=("lu28", "mean")).reset_index()
    _nb = _er.groupby(["article_id", "age"]).size()   # all early purchases (baskets), incl. single-item ones
    del _co, _wk, _cw, _x


# E62b audience reach (reach_build.py: point-in-time monthly customer x item snapshots, launch = mean of its 20
# CLIP-nearest existing same-department items): log reach, mean score margin, margin percentile within (split, dept)
if USE_REACH:
    _R = pd.read_parquet(os.path.expanduser("~/.cache/hm/seq_pit/reach.parquet")).set_index("article_id").reindex(ids)
    REACH = pd.DataFrame({"reach_log": np.log1p(_R["reach"].values), "reach_margin": _R["reach_margin"].values}, index=ids)
    REACH["reach_margin_pct"] = REACH.groupby([ids.isin(te.index), art_dep.loc[ids].values])["reach_margin"].rank(pct=True)


# E78 SIMULATION ONLY (off unless EARLY_VIEWS_CORR is set): a synthetic "first-day product views" signal = log1p(true
# weeks 2-8 units) + noise, the noise sized so its correlation with log1p(units) is r. It uses the test outcome by
# design, to price what a views feed of that quality would be worth; never use it as a real feature.
VIEWS_R = float(os.environ.get("EARLY_VIEWS_CORR", "0"))
if VIEWS_R > 0:
    import early_prepare as _ep
    _ly = pd.concat([np.log1p(tr["y"]), np.log1p(_ep._STATE["y_test"].reindex(te.index))]).reindex(ids)
    _sd = float(np.log1p(tr["y"]).std()) * np.sqrt(1 / VIEWS_R ** 2 - 1)
    VIEWS = pd.DataFrame({"views_sim": _ly.values + np.random.default_rng(SEED + 7).normal(0, _sd, len(ids))}, index=ids)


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
    # E18: customer-level early signals: buyers who came back on another day, buyers who took 2+ units
    bd = e.groupby(["article_id", "cid"])["age"].agg(["size", "nunique"])
    f["rep_day_buyers"] = (bd["nunique"] > 1).groupby(level=0).sum()
    f["multi_unit_buyers"] = (bd["size"] > 1).groupby(level=0).sum()
    f[["rep_day_buyers", "multi_unit_buyers"]] = f[["rep_day_buyers", "multi_unit_buyers"]].fillna(0)
    f["units_per_buyer"] = f["units"] / f["buyers"].replace(0, np.nan)
    if USE_LADDER:   # E67: price vs same-split, same product type launches of the last 8 weeks (d-56 .. d)
        pt = art_attr["product_type_no"].loc[f.index].values
        dd = first_day.loc[f.index].values.astype(np.int64)
        pr = f["avg_price"].values
        tef = f.index.isin(te.index)
        pct, rel = np.full(len(f), np.nan), np.full(len(f), np.nan)
        for _, ix in pd.Series(np.arange(len(f))).groupby([tef, pt]).groups.items():
            ix = np.asarray(ix)
            ix = ix[np.argsort(dd[ix], kind="stable")]
            d_, p_ = dd[ix], pr[ix]
            lo_ = np.searchsorted(d_, d_ - 56)
            for j in range(len(ix)):
                win = p_[lo_[j]:j + 1]
                win = win[np.isfinite(win)]
                if len(win) >= 5 and np.isfinite(p_[j]):
                    pct[ix[j]] = (win < p_[j]).mean()
                    rel[ix[j]] = np.log(p_[j] / np.median(win))
        f["ladder_pct"], f["ladder_rel"] = pct, rel
    if USE_COPUR:
        bw = _bas[_bas["age"] < W]
        nb = _nb[_nb.index.get_level_values("age") < W].groupby(level=0).sum()
        f["cp_share_top20"] = bw.groupby("article_id")["top"].sum().reindex(f.index).fillna(0) / nb.reindex(f.index)
        f["cp_share_multi"] = bw.groupby("article_id").size().reindex(f.index).fillna(0) / nb.reindex(f.index)
        f["cp_mean_lu28"] = bw.groupby("article_id")["lu"].mean()
    if USE_BUYERQ:
        bq = _er[_er["age"] < W].groupby("article_id")[["bq_lspend", "bq_high", "bq_new"]].mean()
        f["bq_mean_lspend"], f["bq_share_high"], f["bq_share_new"] = bq["bq_lspend"], bq["bq_high"], bq["bq_new"]
        f["bq_n_high"] = f["bq_share_high"] * f["units"]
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
if USE_PTPOOL:   # E74: how this product type sells relative to its department, pooled over all departments (OOF, k=20)
    _res = ytr - art_attr["department_no"].loc[tr.index].map(dm).fillna(gm).values
    _pt = art_attr["product_type_no"]
    _pp = pd.Series(np.nan, index=ids)
    for fo in list(range(5)) + [-1]:
        fit_idx = fold.index[fold != fo] if fo >= 0 else tr.index
        app = fold.index[fold == fo] if fo >= 0 else te.index
        _s = _res.loc[fit_idx].groupby(_pt.loc[fit_idx].values).agg(["sum", "count"])
        _pp.loc[app] = (_pt.loc[app].map(_s["sum"]).fillna(0) / (_pt.loc[app].map(_s["count"]).fillna(0) + 20)).values
    SEAS["pt_pool_prior"] = _pp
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
# E10 (ported from claude/images-nov27-a4fde0, d53a95a): CLIP ViT-B-32 image embedding -> OOF ridge (alpha 10) on the
# same department-relative log target as the text score, + 8 PCA dims (fit on train images) + has_img. Pre-launch.
import pyarrow.parquet as pq   # noqa: E402
from sklearn.decomposition import PCA   # noqa: E402
_t = pq.read_table(os.path.expanduser("~/.cache/hm/" + ("clip_vitl14.parquet" if IMG_L14 else "clip_vitb32.parquet"))
                   ).to_pandas().set_index("article_id")
hi = ids.isin(_t.index)
Ei = np.nan_to_num(_t.reindex(ids).to_numpy(np.float32))
del _t
img = np.full(len(ids), np.nan)
ok_tr = hi[pos_tr]
for fo in range(5):
    fit, app = pos_tr[(fold_t != fo) & ok_tr], pos_tr[(fold_t == fo) & ok_tr]
    img[app] = Ridge(alpha=10.0).fit(Ei[fit], resid[fit]).predict(Ei[app])
app = pos_te[hi[pos_te]]
img[app] = Ridge(alpha=10.0).fit(Ei[pos_tr[ok_tr]], resid[ok_tr]).predict(Ei[app])
IMGF = pd.DataFrame({"img_score": img}, index=ids)
Z = PCA(8, random_state=SEED).fit(Ei[pos_tr[ok_tr]]).transform(Ei).astype("float32")
Z[~hi] = np.nan
for j in range(8):
    IMGF[f"img_pc{j}"] = Z[:, j]
del Z


def _photo_text_probe():
    """E117, ported from claude/images-v3-f88f7c (early_train.py _probe, a30e8be; MODEL_CARD img_mlp): MLP on the
    standardised [photo embedding, ViT-B/32 text embedding of name + description] + a learned 16-d department code ->
    the department-relative log outcome (resid). Linear 256 -> GELU -> Linear 128 -> GELU -> Linear 1, dropout 0.1
    in / 0.3 hidden, AdamW lr 1e-3 wd 1e-4, batch 512, <= 60 epochs, early stopping on a random 10% (patience 4), bag
    of 3. Out of fold over the text-score folds for train launches, fit on all train launches for test. Trained on
    MPS (CPU torch segfaults next to LightGBM); output cached per window in .mlp_cache (MPS is not bit-reproducible)."""
    import hashlib
    import json
    mdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mlp_cache")
    key = hashlib.sha1(json.dumps(["e117", IMG_L14, SEED, float(split.test_start_day), len(tr), len(te),
                                   int(ids.values.astype(np.int64).sum() % 1000003)]).encode()).hexdigest()[:12]
    path = os.path.join(mdir, f"{key}.npy")
    if os.path.exists(path):
        return np.load(path)
    import torch
    torch.set_num_threads(NUM_THREADS)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    _tt = pq.read_table(os.path.expanduser("~/.cache/hm/clip_text_vitb32.parquet")).to_pandas().set_index("article_id")
    X = np.hstack([Ei, np.nan_to_num(_tt.reindex(ids).to_numpy(np.float32))])
    del _tt
    rm = np.zeros(len(ids), bool)
    rm[pos_tr[hi[pos_tr]]] = True
    mu, sd = X[rm].mean(0), X[rm].std(0) + 1e-6
    sd[sd < 1e-3] = 1.0
    X -= mu
    X /= sd
    Xd = torch.from_numpy(X.astype(np.float32)).to(dev)
    del X
    dcode = pd.factorize(art_attr["department_no"].reindex(ids).values)[0]
    Dd = torch.tensor(dcode, dtype=torch.long, device=dev)
    Yf = np.zeros(len(ids), np.float32)
    Yf[pos_tr] = resid
    Yd = torch.tensor(Yf, device=dev)

    class _Probe(torch.nn.Module):
        def __init__(s, din, nd):
            super().__init__()
            s.emb = torch.nn.Embedding(nd, 16)
            s.net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(din + 16, 256), torch.nn.GELU(),
                                        torch.nn.Dropout(0.3), torch.nn.Linear(256, 128), torch.nn.GELU(),
                                        torch.nn.Dropout(0.3), torch.nn.Linear(128, 1))

        def forward(s, x, d):
            return s.net(torch.cat([x, s.emb(d)], 1)).squeeze(1)

    def _fit_pred(fit, app, seed):
        torch.manual_seed(seed)
        rs = np.random.RandomState(seed)
        fit = rs.permutation(fit)
        nv = len(fit) // 10
        va, ft = torch.tensor(fit[:nv], device=dev), fit[nv:]
        net = _Probe(Xd.shape[1], int(dcode.max()) + 1).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        best, state, bad = np.inf, None, 0
        for _ep in range(60):
            net.train()
            perm = torch.tensor(rs.permutation(ft), device=dev)
            for i in range(0, len(perm), 512):
                b = perm[i:i + 512]
                lo = torch.nn.functional.mse_loss(net(Xd[b], Dd[b]), Yd[b])
                opt.zero_grad()
                lo.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = torch.nn.functional.mse_loss(net(Xd[va], Dd[va]), Yd[va]).item()
            if vl < best - 1e-4:
                best, bad = vl, 0
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 4:
                    break
        net.load_state_dict(state)
        net.eval()
        at = torch.tensor(app, device=dev)
        with torch.no_grad():
            return net(Xd[at], Dd[at]).float().cpu().numpy()

    out = np.full(len(ids), np.nan)
    okt = hi[pos_tr]
    jobs = [(pos_tr[(fold_t != fo) & okt], pos_tr[(fold_t == fo) & okt]) for fo in range(5)]
    jobs.append((pos_tr[okt], pos_te[hi[pos_te]]))
    for j, (fit, app) in enumerate(jobs):
        out[app] = sum(_fit_pred(fit, app, SEED * 1000 + j * 10 + b) for b in range(3)) / 3
    os.makedirs(mdir, exist_ok=True)
    np.save(path, out)
    del Xd, Dd, Yd
    return out


if IMG_MLP:
    IMGF["img_mlp"] = _photo_text_probe()
del Ei
# E7: launch wave = other colours of the same product_code launched within 7 days before .. W-1 days after this one.
# Point-in-time: a sibling's rows count only at its age < max(WINDOWS) (the harness view) and before day d + W.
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
del pairs, A
# two-level pairs: siblings in the same set (train with train, test with test), so the style target is known on train
P_same = (np.isin(P_a, tr.index) & np.isin(P_s, tr.index)) | (np.isin(P_a, te.index) & np.isin(P_s, te.index))
P_y = tr["y"].reindex(P_s).fillna(0).values


def lgb_bag(X, y, Xp, cats, w=None):
    p = 0
    for b in range(3):   # small bag: average log-predictions of 3 subsampled models
        mdl = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                objective="tweedie", tweedie_variance_power=1.3, random_state=SEED * 100 + b,
                                num_threads=NUM_THREADS, extra_trees=True)
        mdl.fit(X, y, sample_weight=w, categorical_feature=cats)
        p = p + np.log(mdl.predict(Xp)) / 3
    return p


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
    for a in (0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 1e6):   # E7d: multinomial log-likelihood of the future units
        sh = (own[itr][mt] + a * pi[itr][mt]) / (pool[itr][mt] + a)
        errs[a] = -float((tr["y"].values[mt] * np.log(sh)).sum())
    a = min(errs, key=errs.get)
    share = np.where(multi, (own + a * pi) / (pool + a), 1.0)
    S = F.copy()
    S["st_n"] = 1 + g["n"].values
    S["st_pool_u"] = pool
    S["st_pool_rate"] = pool / (W + g["days"].values)
    S["st_share"] = np.where(multi, share, np.nan)
    print(f"E7 W={W}: alpha {a}, multi-colour share train {multi[itr].mean():.3f} test {multi[len(tr):].mean():.3f}")
    # out-of-fold style prediction for train (folds grouped by product_code), full fit for test; single model each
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


# E42 training weights: halve every WEIGHT_HL weeks of launch age (0 = off), and x LOCK_W for launches in the
# Mar-Jun 2020 lockdown
_age_w = (split.test_start_day - tr["first_day"].values.astype(float)) / 7
TRW = 0.5 ** (_age_w / WEIGHT_HL) if WEIGHT_HL else np.ones(len(tr))
_lt = launch.loc[tr.index]
TRW0 = TRW * np.where(((_lt >= "2020-03-01") & (_lt <= "2020-06-30")).values, LOCK_W, 1.0)   # W=0 model only (E43)
if PRICE_W:   # E103: weight training launches by first-3-day price vs department median (0.5..3), final bag only
    _p3 = early_tr[early_tr["age"] < 3].groupby("article_id")["price"].mean().reindex(tr.index)
    _rel = (_p3 / art_dep.loc[tr.index].map(dept_price).values).clip(0.5, 3).fillna(1.0).values
    TRW = TRW * _rel
TRW, TRW0 = TRW / TRW.mean(), TRW0 / TRW0.mean()

preds = {}
for W in WINDOWS:
    F = build_features(W).join(SIB).join(SEAS)
    if USE_TXT:
        F = F.join(TXT)
    if USE_WX:
        F = F.join(weather_feats(W))
    if USE_IMG:
        F = F.join(IMGF)
    if not USE_CUST:
        F = F.drop(columns=["rep_day_buyers", "multi_unit_buyers"])
    if USE_REACH:
        F = F.join(REACH)
    if not USE_HMDEC:   # E90: drop the features that mainly encode H&M's own decisions
        F = F.drop(columns=[c for c in F.columns if c.startswith("psib_") or c in ("online_share", "grp7_n")])
    if VIEWS_R > 0:   # E78 simulation; E80: views x placement exposure (log-normal), optionally on the buyers' picks
        if "views_sim_x" not in VIEWS:
            _sx = float(os.environ.get("EARLY_VIEWS_EXPO", "0"))
            _rng = np.random.default_rng(SEED + 11)
            if os.environ.get("EARLY_VIEWS_FEEDBACK", "0") == "1":   # exposure goes to the pre-launch favourites
                _pr = (TXT["text_score"] + IMGF["img_score"].fillna(0)).reindex(ids)
                _lx = _sx * ((_pr - _pr.mean()) / _pr.std()).values
            else:
                _lx = _rng.normal(0, _sx, len(ids)) if _sx > 0 else np.zeros(len(ids))
            VIEWS["views_sim_x"] = VIEWS["views_sim"].values + _lx
            VIEWS.drop(columns=["views_sim"], inplace=True)
        F = F.join(VIEWS)
    if USE_BREL:   # E33: brand-relative pre-launch features, within (train / test) x index group
        key2 = [F.index.isin(te.index), art_attr["index_group_no"].loc[F.index].values]
        for c in [c for c in ("img_score", "text_score") if c in F]:
            gg = F.groupby(key2)[c]
            F[c + "_zg"] = (F[c] - gg.transform("mean")) / gg.transform("std")
        F["price_pct_g"] = F.groupby(key2)["avg_price"].rank(pct=True)
    if USE_E7:
        F = F.join(two_level(W, F))
    if INSET:   # E140: keep only the input set's columns
        F = F[inset_cols(F.columns)]
    preds[W] = lgb_bag(F.loc[tr.index], tr["y"], F.loc[te.index], [a for a in ATTRS if a in F.columns], TRW)
    if RANK_BLEND or MLP_BLEND:   # E71 / E70: second learners, blended on the log scale (standardised, a = 0.5)
        pl = preds[W]
        z_ = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
        if RANK_BLEND:   # E71: target = within-department percentile of weeks 2-8 units (train launches)
            rk = tr["y"].groupby(art_dep.loc[tr.index].values).rank(pct=True).values
            mr = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                                   random_state=SEED, num_threads=NUM_THREADS)
            mr.fit(F.loc[tr.index], rk, categorical_feature=ATTRS)
            pl = 0.5 * pl + 0.5 * (pl.mean() + pl.std() * z_(mr.predict(F.loc[te.index])))
        if MLP_BLEND:    # E70: MLP on standardised numeric features (median-filled + missing flags), 3 seeds
            from sklearn.neural_network import MLPRegressor
            num = [c for c in F.columns if c not in ATTRS]
            Xa = F[num].astype(float)
            Xa = pd.concat([Xa.fillna(Xa.loc[tr.index].median()), Xa.isna().astype(float).add_suffix("_na")], axis=1)
            mu_, sd_ = Xa.loc[tr.index].mean(), Xa.loc[tr.index].std().replace(0, 1)
            Xa = ((Xa - mu_) / sd_).clip(-6, 6).fillna(0)
            pm = 0
            for sd in range(3):
                mm = MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3, learning_rate_init=1e-3, max_iter=60,
                                  early_stopping=True, validation_fraction=0.1, n_iter_no_change=6, random_state=SEED * 10 + sd)
                mm.fit(Xa.loc[tr.index].values, np.log1p(tr["y"].values))
                pm = pm + mm.predict(Xa.loc[te.index].values) / 3
            pl = 0.5 * pl + 0.5 * (pl.mean() + pl.std() * z_(pm))
        preds[W] = pl

# W=0 (before any sale), E43: all pre-launch information (attributes, season, text, photo, earlier colours of the
# style, the department x month prior), lockdown launches down-weighted (TRW0)
F = build_features(1).join(SIB).join(SEAS).join(TXT).join(IMGF)
pre_cols = ATTRS + ["launch_month", "launch_dow"]
if USE_REACH:
    F = F.join(REACH)
    pre_cols = pre_cols + list(REACH.columns)
if W0_FULL:
    pre_cols = pre_cols + (list(SIB.columns) if USE_HMDEC else []) + list(SEAS.columns) + list(TXT.columns) + (list(IMGF.columns) if USE_IMG else [])
if W0_PRICE_SEASON:   # E49: launch price (set before launch; proxied by the first day's paid price) + season weights
    pre_cols = pre_cols + ["avg_price", "price_vs_dept"]
    _tm = set(launch.loc[te.index].dt.month.unique())
    TRW0 = TRW0 * np.where(launch.loc[tr.index].dt.month.isin(_tm).values, 2.0, 1.0)
    TRW0 = TRW0 / TRW0.mean()
if INSET:   # E140: the W=0 model gets the same input set (minus the early-sales columns it never had)
    pre_cols = inset_cols(pre_cols)
preds[0] = 0
for b in range(W0_BAG):   # E53: bag of W0_BAG subsampled W=0 models (1 = the single E43/E49 model)
    m0 = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1,
                           random_state=SEED * 100 + b if W0_BAG > 1 else SEED, num_threads=NUM_THREADS,
                           **(dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8) if W0_BAG > 1 else {}))
    m0.fit(F.loc[tr.index, pre_cols], ytr, sample_weight=TRW0, categorical_feature=[a for a in ATTRS if a in pre_cols])
    preds[0] = preds[0] + m0.predict(F.loc[te.index, pre_cols]) / W0_BAG

report(preds)
