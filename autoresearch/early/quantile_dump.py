"""E30: forecast ranges. Run early_train.py (E18a) on one rolling window, rebuild its W=1 and W=2 feature tables, and
fit LightGBM quantile models (alpha 0.1 / 0.5 / 0.9) of the weeks 2-8 units. Quantiles are fitted on log1p(units),
which maps back exactly (quantiles commute with monotone transforms).

Usage: python quantile_dump.py <window index 0..6> <out dir>
Saves <out>/q<i>.npz: y, grp, scored, dept, q10_W, q50_W, q90_W (units) for W = 1, 2, and the baseline range
(per-department quantiles of the train outcomes: what a buyer knows with no model) bq10, bq50, bq90.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WI, OUT = int(sys.argv[1]), sys.argv[2]
os.makedirs(OUT, exist_ok=True)
_keep = os.dup(1)
_log = os.open(os.path.join(OUT, f"q{WI}.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
os.dup2(_log, 1)
os.dup2(_log, 2)
sys.path.insert(0, HERE)
os.chdir(HERE)
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import early_prepare as ep  # noqa: E402
import rolling_eval as rv  # noqa: E402

lo, hi = rv.WINDOWS_[WI]
ep.load_split = rv.make_window_loader(ep, lo, hi)
ep.report = lambda p: None
g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__")
st = ep._STATE
tr, te, ATTRS = g["tr"], g["te"], g["ATTRS"]
ids = st["test_ids"]
out = dict(y=st["y_test"].values.astype(float), grp=st["groups"].values.astype(str), scored=np.asarray(st["scored"]),
           dept=st["articles"].reindex(ids)["department_no"].values)
for W in (1, 2):
    F = g["build_features"](W).join(g["SIB"]).join(g["SEAS"]).join(g["TXT"])
    if g["USE_WX"]:
        F = F.join(g["weather_feats"](W))
    F = F.join(g["IMGF"])
    if g["USE_E7"]:
        F = F.join(g["two_level"](W, F))
    Xtr, Xte = F.loc[tr.index], F.loc[ids]
    for a in (0.1, 0.5, 0.9):
        m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=400, learning_rate=0.05, num_leaves=31,
                              min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              verbose=-1, random_state=g["SEED"], num_threads=g["NUM_THREADS"])
        m.fit(Xtr, np.log1p(tr["y"].values), categorical_feature=ATTRS)
        out[f"q{int(a * 100)}_{W}"] = np.expm1(m.predict(Xte))
dtr = st["articles"].reindex(tr.index)["department_no"].values
for a in (0.1, 0.5, 0.9):
    qd = pd.Series(tr["y"].values).groupby(dtr).quantile(a)
    out[f"bq{int(a * 100)}"] = pd.Series(out["dept"]).map(qd).fillna(float(np.quantile(tr["y"].values, a))).values
np.savez(os.path.join(OUT, f"q{WI}.npz"), **out)
os.write(_keep, f"SAVED q{WI} n={len(ids)}\n".encode())
os._exit(0)
