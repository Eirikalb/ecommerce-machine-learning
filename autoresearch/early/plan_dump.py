"""E47-E50 inputs: run the current early_train.py on rolling windows and save, per test article: outcome, department,
early units, the W=0 (E43) and W=2 point forecasts, W=0 and W=2 quantile ranges, and E49 W=0 variants; plus last
year's department volumes for the same calendar window (E50).

Usage: python plan_dump.py <comma-separated window indices> <out dir> [--budget 540]
Several windows: each runs in its own subprocess (skips existing outputs, stops before the time budget).
E49 W=0 variants (same LightGBM settings as the E43 W=0 model, lockdown launches x0.25):
  v_price  + the launch price and price vs department (list price is set before launch; proxied by the first
           day's average paid price, markdowns in days 1-3 being rare: E21)
  v_season + training launches in the same calendar months as the test window weighted x2
  v_both   both
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WIN, OUT = sys.argv[1], sys.argv[2]
BUDGET = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 540
DATA = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else ""          # E69: another data folder
MING = int(sys.argv[sys.argv.index("--min-group") + 1]) if "--min-group" in sys.argv else 30   # scored dept size
if "--views" in sys.argv:   # E78 simulation: synthetic first-day views signal with this correlation (children inherit)
    os.environ["EARLY_VIEWS_CORR"] = sys.argv[sys.argv.index("--views") + 1]
if "--flags" in sys.argv:   # E92: EARLY_FLAGS switch overrides for early_train.py (children inherit)
    os.environ["EARLY_FLAGS"] = sys.argv[sys.argv.index("--flags") + 1]
if "--online-target" in sys.argv:   # E94: outcome = online units in weeks 2-8 (children inherit)
    os.environ["EARLY_ONLINE_TARGET"] = "1"
if "--expo" in sys.argv:    # E80: placement exposure sigma (log scale); --feedback puts it on the pre-launch favourites
    os.environ["EARLY_VIEWS_EXPO"] = sys.argv[sys.argv.index("--expo") + 1]
if "--feedback" in sys.argv:
    os.environ["EARLY_VIEWS_FEEDBACK"] = "1"
os.makedirs(OUT, exist_ok=True)
if "," in WIN:
    t0 = time.time()
    for w in WIN.split(","):
        if os.path.exists(os.path.join(OUT, f"plan{w}.npz")):
            continue
        if time.time() - t0 > BUDGET - 170:
            break
        extra = (["--data", DATA] if DATA else []) + ["--min-group", str(MING)]
        r = subprocess.run([sys.executable, os.path.abspath(__file__), w, OUT] + extra, capture_output=True, text=True,
                           timeout=420)
        print(r.stdout.strip() or f"FAILED {w}: {r.stderr[-300:]}", flush=True)
    print(f"{sum(os.path.exists(os.path.join(OUT, f'plan{w}.npz')) for w in WIN.split(','))} done, {time.time() - t0:.0f}s")
    sys.exit(0)

WI = int(WIN)
_keep = os.dup(1)
_log = os.open(os.path.join(OUT, f"plan{WI}.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
os.dup2(_log, 1)
os.dup2(_log, 2)
sys.path.insert(0, HERE)
os.chdir(HERE)
import runpy  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import early_prepare as ep  # noqa: E402
import rolling_eval as rv  # noqa: E402

lo, hi = rv.WINDOWS_[WI]
if DATA:
    ep.DATA_DIR = os.path.expanduser(DATA)
ep.MIN_GROUP_TEST = MING
if os.environ.get("EARLY_ONLINE_TARGET") == "1":   # E94: the loader's copy of the namespace picks this up
    _ct = ep.compute_target
    ep.compute_target = lambda rows: _ct(rows[rows["sales_channel_id"] == 2])
ep.load_split = rv.make_window_loader(ep, lo, hi)
ep.report = lambda p: None
g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__")
st = ep._STATE
tr, te, ATTRS = g["tr"], g["te"], g["ATTRS"]
ids = st["test_ids"]
rows = st["test_rows"]
arts = st["articles"].reindex(ids)
out = dict(ids=ids.values, y=st["y_test"].values.astype(float), grp=st["groups"].values.astype(str),
           scored=np.asarray(st["scored"]), dept=arts["department_no"].values,
           naive2=rows[rows["age"] < 2].groupby("article_id").size().reindex(ids).fillna(0).values.astype(float),
           p0=np.asarray(ep._as_pred(g["preds"][0], ids), dtype=float),
           index_group_name=arts["index_group_name"].values.astype(str))
for W in (1, 2, 3):
    out[f"p{W}"] = np.asarray(ep._as_pred(g["preds"][W], ids), dtype=float)
    out[f"naive{W}"] = rows[rows["age"] < W].groupby("article_id").size().reindex(ids).fillna(0).values.astype(float)
prm = dict(learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, verbose=-1, random_state=g["SEED"], num_threads=g["NUM_THREADS"])
# W=2 ranges (as quantile_dump.py)
F2 = g["build_features"](2).join(g["SIB"]).join(g["SEAS"])
if g["USE_TXT"]:
    F2 = F2.join(g["TXT"])
if g["USE_WX"]:
    F2 = F2.join(g["weather_feats"](2))
if g["USE_IMG"]:
    F2 = F2.join(g["IMGF"])
if g["USE_E7"]:
    F2 = F2.join(g["two_level"](2, F2))
ly = np.log1p(tr["y"].values)
for a in (0.1, 0.5, 0.9):
    m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=400, **prm)
    m.fit(F2.loc[tr.index], ly, categorical_feature=ATTRS)
    out[f"q{int(a * 100)}_2"] = np.expm1(m.predict(F2.loc[ids]))
# W=0 ranges and variants on the E43 pre-launch frame
F0, cols0, w0 = g["F"], list(g["pre_cols"]), g["TRW0"]
for a in (0.1, 0.5, 0.9):
    m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=300, **prm)
    m.fit(F0.loc[tr.index, cols0], ly, sample_weight=w0, categorical_feature=ATTRS)
    out[f"q{int(a * 100)}_0"] = np.expm1(m.predict(F0.loc[ids, cols0]))
tm = {pd.Timestamp(lo).month, (pd.Timestamp(hi) - pd.Timedelta(days=1)).month}
ws = w0 * np.where(g["launch"].loc[tr.index].dt.month.isin(tm).values, 2.0, 1.0)
pcols = cols0 + [c for c in ("avg_price", "price_vs_dept") if c not in cols0]
for name, cols, w in (("v_price", pcols, w0), ("v_season", cols0, ws), ("v_both", pcols, ws)):
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=g["SEED"],
                          num_threads=g["NUM_THREADS"])
    m.fit(F0.loc[tr.index, cols], ly, sample_weight=w / w.mean(), categorical_feature=ATTRS)
    out[name] = m.predict(F0.loc[ids, cols])
# last year's department volumes for the same calendar window (launches lo-365d .. hi-365d, weeks 2-8 units)
lt = g["launch"].loc[tr.index]
ml = ((lt >= pd.Timestamp(lo) - pd.Timedelta(days=365)) & (lt < pd.Timestamp(hi) - pd.Timedelta(days=365))).values
ly_dep = tr["y"][ml].groupby(st["articles"].reindex(tr.index[ml])["department_no"].values).sum()
out["ly_dept"], out["ly_units"] = ly_dep.index.values, ly_dep.values.astype(float)
np.savez(os.path.join(OUT, f"plan{WI}.npz"), **out)
os.write(_keep, f"SAVED plan{WI} n={len(ids)} last-year depts={len(ly_dep)}\n".encode())
os._exit(0)
