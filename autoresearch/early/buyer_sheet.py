"""E59: a buyer's daily sheet. Every product launched in the last 3 days up to <date>, with its early sales, chance of
becoming a department top-10% seller, a weeks 2-8 forecast range, a target stock and the top 3 reasons.

Usage: python buyer_sheet.py <date YYYY-MM-DD> <out.csv> --calib <diag dump dir>
  --calib  diag_dump.py outputs (win<i>.npz) used to calibrate P(winner) (isotonic on the within-department
           percentile of the forecast), leaving out the window that contains <date>.
Model: the current early_train.py (lean model + E43/E49 pre-launch model). The test window is the 14 days up to
<date> (so each product is ranked against its department's recent launches); products launched on <date>-2 .. <date>
have 3 / 2 / 1 days of sales. Ranges: LightGBM quantiles on log units, with the E30 calibration (P10 x e^-0.36,
P90 x e^+0.08). Target stock = newsvendor at critical ratio 0.6 (a lost sale costs 1.5x a leftover unit); the
reorder is the target minus stock on hand (stock is not in the data). Reasons: SHAP values relative to the
department's other recent launches, from the model without the launch-wave summaries (as BRIEF.md's appendix).
Works for dates up to 2020-07-28 (the harness needs 8 weeks of follow-up to define the window).
"""
import argparse
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("date")
ap.add_argument("out")
ap.add_argument("--calib", required=True)
ap.add_argument("--calib-pat", default="win{}.npz")   # E81: e.g. plan{}.npz for plan_dump.py outputs
ap.add_argument("--data", default="")                 # E81: data folder (e.g. ~/.cache/hm_villoid)
a = ap.parse_args()
_keep = os.dup(1)
_log = os.open(a.out.replace(".csv", ".log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
os.dup2(_log, 1)
os.dup2(_log, 2)
sys.path.insert(0, HERE)
os.chdir(HERE)
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
import early_prepare as ep  # noqa: E402
import rolling_eval as rv  # noqa: E402

date = pd.Timestamp(a.date)
lo, hi = (date - pd.Timedelta(days=13)).date().isoformat(), (date + pd.Timedelta(days=1)).date().isoformat()
if a.data:
    ep.DATA_DIR = os.path.expanduser(a.data)
ep.load_split = rv.make_window_loader(ep, lo, hi)
ep.report = lambda p: None
g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__")
st = ep._STATE
tr, ATTRS, ids = g["tr"], g["ATTRS"], st["test_ids"]
arts = st["articles"].reindex(ids)
launch = g["launch"].reindex(ids)
days_seen = (date - launch.dt.normalize()).dt.days.values + 1
dept = arts["department_no"].values
rows_all = st["test_rows"]

WORDS = {"units": "units sold so far", "buyers": "number of buyers", "online_share": "share bought online",
         "avg_price": "price", "price_vs_dept": "price vs the department", "units_vs_grp7": "sales vs similar launches",
         "rep_day_buyers": "buyers who came back", "multi_unit_buyers": "buyers who took 2+",
         "colour_group_code": "colour", "graphical_appearance_no": "pattern", "product_type_no": "product type",
         "perceived_colour_value_id": "colour tone", "section_no": "section", "garment_group_no": "garment group",
         "psib_u28_mean": "earlier colours' sales", "psib_u28_max": "best earlier colour's sales",
         "psib_u28_last": "latest earlier colour's sales", "te_dep_month": "department's normal level for the month",
         "text_score": "product description", "img_score": "product photo", "launch_dow": "launch weekday",
         "wx_tanom": "unusually warm / cold", "wx_temp": "temperature", "units_day0": "units on launch day",
         "last_vs_first": "sales trend over the days seen", "active_days": "days with sales",
         "units_per_buyer": "units per buyer", "revenue": "revenue so far", "department_no": "department",
         "index_group_no": "index group", "grp7_n": "number of similar launches"}
word = lambda n: "photo style" if n.startswith("img_pc") else WORDS.get(n, n.replace("_", " "))  # noqa: E731


def frame(W, e7=True):
    F = g["build_features"](W).join(g["SIB"]).join(g["SEAS"])
    if g["USE_TXT"]:
        F = F.join(g["TXT"])
    if g["USE_WX"]:
        F = F.join(g["weather_feats"](W))
    if g["USE_IMG"]:
        F = F.join(g["IMGF"])
    if e7 and g["USE_E7"]:
        F = F.join(g["two_level"](W, F))
    return F


calib = {}
for W in (1, 2, 3):
    xs, ys = [], []
    for k, (wlo, whi) in enumerate(rv.WINDOWS_):
        if pd.Timestamp(wlo) <= date < pd.Timestamp(whi):
            continue
        z = np.load(os.path.join(a.calib, a.calib_pat.format(k)), allow_pickle=True)
        s = z["scored"]
        y, grp, p = z["y"][s], z["grp"][s], z[f"p{W}"][s]
        xs.append(pd.Series(p).groupby(grp).rank(pct=True).values)
        win = np.zeros(len(y))
        for _, idx in pd.Series(y).groupby(grp).groups.items():
            idx = np.asarray(idx)
            win[idx[np.argsort(-y[idx], kind="stable")[:max(1, int(len(idx) * 0.1))]]] = 1
        ys.append(win)
    calib[W] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(np.concatenate(xs), np.concatenate(ys))

prm = dict(learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, verbose=-1, random_state=g["SEED"], num_threads=g["NUM_THREADS"])
out = pd.DataFrame({"article_id": ids.values, "product": arts["prod_name"].values,
                    "department": arts["department_name"].values, "colour": arts["colour_group_name"].values,
                    "launched": launch.dt.date.values, "days_of_sales": days_seen})
out["photo"] = [p if os.path.exists(p) else "" for p in
                (os.path.expanduser(f"~/.cache/hm/images/{str(i).zfill(10)[:3]}/{str(i).zfill(10)}.jpg") for i in ids)]
cols = {c: np.full(len(ids), np.nan) for c in ("units_so_far", "p_winner", "p10", "p50", "p90", "target_stock",
                                                "target_stock_poisson")}
reasons = [""] * len(ids)
for W in (1, 2, 3):
    sel = days_seen == W
    if not sel.any():
        continue
    F = frame(W)
    cols["units_so_far"][sel] = F.loc[ids[sel], "units"].values
    pct = pd.Series(np.asarray(g["preds"][W])).groupby(dept).rank(pct=True).values
    cols["p_winner"][sel] = calib[W].predict(pct[sel])
    q = {}
    for al in (0.1, 0.5, 0.9):
        m = lgb.LGBMRegressor(objective="quantile", alpha=al, n_estimators=400, **prm)
        m.fit(F.loc[tr.index], np.log1p(tr["y"].values), categorical_feature=ATTRS)
        q[al] = m.predict(F.loc[ids[sel]])
    l10, l50, l90 = q[0.1] - 0.36, q[0.5], q[0.9] + 0.08
    cols["p10"][sel], cols["p50"][sel], cols["p90"][sel] = np.expm1(np.minimum(l10, l50)), np.expm1(l50), np.expm1(np.maximum(l90, l50))
    cols["target_stock"][sel] = np.expm1(l50 + norm.ppf(0.6) * np.maximum((l90 - l50) / norm.ppf(0.9), 1e-3))
    from scipy.stats import poisson as _po     # E77/E81: count-based (Poisson) target, the default reorder rule
    cols["target_stock_poisson"][sel] = _po.ppf(0.6, np.maximum(np.exp(np.asarray(g["preds"][W])[sel]), 1e-6))
    Fx = frame(W, e7=False)
    mx = lgb.LGBMRegressor(n_estimators=400, objective="tweedie", tweedie_variance_power=1.3, extra_trees=True, **prm)
    mx.fit(Fx.loc[tr.index], tr["y"], categorical_feature=ATTRS)
    c = mx.predict(Fx.loc[ids], pred_contrib=True)[:, :-1]
    c = c - pd.DataFrame(c).groupby(dept).transform("mean").values
    names = list(Fx.columns)
    for i in np.where(sel)[0]:
        top = np.argsort(-np.abs(c[i]))[:3]
        reasons[i] = "; ".join(f"{'+' if c[i][j] > 0 else '-'} {word(names[j])}" for j in top)
for k, v in cols.items():
    out[k] = np.round(np.maximum(v, 0), 3) if k == "p_winner" else pd.Series(np.maximum(v, 0)).round().astype("Int64").values
out["top_reasons"] = reasons
out = out[out["days_of_sales"].between(1, 3)].sort_values(["department", "p_winner"], ascending=[True, False])
out.to_csv(a.out, index=False)
os.write(_keep, f"WROTE {a.out}: {len(out)} launches from {(date - pd.Timedelta(days=2)).date()} to {date.date()}, "
                f"{out['department'].nunique()} departments\n".encode())
os._exit(0)
