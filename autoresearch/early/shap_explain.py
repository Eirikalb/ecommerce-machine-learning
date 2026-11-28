"""E41: plain-language drivers for the day-1 calls in one recent window (Jun-Jul 2020, window 6).

Usage: python shap_explain.py <out markdown>
Runs early_train.py (the current default model) on the window, rebuilds its W=1 feature table, refits one LightGBM
with the final model's settings and uses LightGBM's SHAP values (pred_contrib). Picks the 20 most confident winners
and the 20 most confident losers: the highest / lowest within-department percentile of the W=1 forecast, in
departments with >= 30 launches. Lists the 3 largest drivers of each, in words, and whether the call was right.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
_keep = os.dup(1)
_log = os.open(OUT.replace(".md", ".log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
os.dup2(_log, 1)
os.dup2(_log, 2)
sys.path.insert(0, HERE)
os.chdir(HERE)
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import early_prepare as ep  # noqa: E402
import rolling_eval as rv  # noqa: E402

lo, hi = rv.WINDOWS_[6]
ep.load_split = rv.make_window_loader(ep, lo, hi)
ep.report = lambda p: None
g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__")
st = ep._STATE
tr, ATTRS = g["tr"], g["ATTRS"]
ids, y, grp, sc = st["test_ids"], st["y_test"].values, st["groups"].values, np.asarray(st["scored"])
W = 1
F = g["build_features"](W).join(g["SIB"]).join(g["SEAS"])
if g["USE_TXT"]:
    F = F.join(g["TXT"])
if g["USE_WX"]:
    F = F.join(g["weather_feats"](W))
if g["USE_IMG"]:
    F = F.join(g["IMGF"])
NO_E7 = len(sys.argv) > 2 and sys.argv[2] == "no_e7"   # explain the model without the launch-wave summaries
if g["USE_E7"] and not NO_E7:
    F = F.join(g["two_level"](W, F))
m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.8, verbose=-1, objective="tweedie",
                      tweedie_variance_power=1.3, random_state=g["SEED"], num_threads=g["NUM_THREADS"], extra_trees=True)
m.fit(F.loc[tr.index], tr["y"], categorical_feature=ATTRS)
X = F.loc[ids]
p = np.log(m.predict(X))
contrib = m.predict(X, pred_contrib=True)[:, :-1]
# explain the rank within the department: each feature's contribution minus its department mean
contrib = contrib - pd.DataFrame(contrib).groupby(grp).transform("mean").values
names = list(X.columns)

WORDS = {"units": "units sold on day 1", "revenue": "day-1 revenue", "buyers": "number of day-1 buyers",
         "online_share": "share bought online", "active_days": "days with sales", "avg_price": "price",
         "units_day0": "units on launch day", "units_last_day": "units on the last day seen",
         "rep_day_buyers": "buyers who came back", "multi_unit_buyers": "buyers who took 2+",
         "units_per_buyer": "units per buyer", "last_vs_first": "sales trend over the first days",
         "price_vs_dept": "price vs the department", "grp7_n": "number of similar launches this week",
         "units_vs_grp7": "sales vs similar launches this week", "launch_month": "launch month",
         "launch_dow": "launch weekday", "product_type_no": "product type", "graphical_appearance_no": "pattern",
         "colour_group_code": "colour", "perceived_colour_value_id": "colour tone", "department_no": "department",
         "index_group_no": "index group", "section_no": "section", "garment_group_no": "garment group",
         "psib_n": "number of earlier colours", "psib_u28_mean": "earlier colours' sales",
         "psib_u28_max": "best earlier colour's sales", "psib_u28_last": "latest earlier colour's sales",
         "psib_any": "has earlier colours", "te_dep_month": "department's normal level for the month",
         "text_score": "product description", "wx_temp": "temperature", "wx_tanom": "unusually warm / cold",
         "wx_rain": "rain", "wx_sun": "sunshine", "img_score": "product photo",
         "st_logT": "the style's forecast across colours", "st_logshare": "this colour's share of the style",
         "st_two_level": "style forecast x colour share"}


def word(n):
    return "photo style" if n.startswith("img_pc") else WORDS.get(n, n)


art = st["articles"].reindex(ids)
dfp = pd.DataFrame({"p": p, "grp": grp, "sc": sc, "y": y})
dfp["pct"] = dfp.groupby("grp")["p"].rank(pct=True)
dfp["ypct"] = dfp.groupby("grp")["y"].rank(pct=True)
dfp["n_dep"] = dfp.groupby("grp")["p"].transform("size")
ok = dfp[dfp["sc"] & (dfp["n_dep"] >= 30)]
lines = ["# Appendix: why the model made its day-1 calls (Jun-Jul 2020 launches, after 1 day of sales)", "",
         "Top 3 drivers per product from the model's SHAP values: ↑ pushes the forecast up, ↓ down. 'Outcome' is the "
         "product's actual rank in its department over weeks 2-8 (top 10% = winner, bottom 20% = loser).", ""]
for title, pick in (("20 most confident winners", ok.sort_values(["pct", "p"], ascending=False).head(20)),
                    ("20 most confident losers", ok.sort_values(["pct", "p"]).head(20))):
    lines += [f"## {title}", "", "| product | department | day-1 units | driver 1 | driver 2 | driver 3 | outcome |",
              "|---|---|---|---|---|---|---|"]
    right = 0
    for i in pick.index:
        c = contrib[i]
        top = np.argsort(-np.abs(c))[:3]
        drv = [f"{'↑' if c[j] > 0 else '↓'} {word(names[j])}" for j in top]
        yp = dfp.loc[i, "ypct"]
        out = "winner" if yp > 0.9 else ("loser" if yp <= 0.2 else f"middle (top {100 * (1 - yp):.0f}%)")
        right += (out == "winner") if "winners" in title else (out == "loser")
        lines.append(f"| {art['prod_name'].iloc[i]} | {art['department_name'].iloc[i]} | {int(X['units'].iloc[i])} | "
                     f"{drv[0]} | {drv[1]} | {drv[2]} | {out} |")
    lines += ["", f"{right} of 20 calls right.", ""]
imp = pd.Series(np.abs(contrib[ok.index]).mean(0), index=[word(n) for n in names]).groupby(level=0).sum()
lines += ["## What drives day-1 calls overall (mean |SHAP|, share of total)", ""]
lines += [f"- {k}: {v / imp.sum():.0%}" for k, v in imp.sort_values(ascending=False).head(10).items()]
open(OUT, "w").write("\n".join(lines) + "\n")
os.write(_keep, ("\n".join(lines) + "\n").encode())
os._exit(0)
