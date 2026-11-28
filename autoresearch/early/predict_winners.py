"""Rank a launch window's new articles by predicted success, per department, with the E10 image model.

What it does
  1. Splits the H&M purchase log at a launch window [start, end) exactly as the evaluation harness does
     (early_prepare.load_split via rolling_eval.make_window_loader):
       * test  = articles first sold in [start, end) that have 56 days of follow-up
       * train = articles first sold before start - 56 days (their outcome is complete before the window opens)
       * the model sees every transaction before `start`, plus each test article's own first W days of sales
  2. Trains the d53a95a model (early_train.py as committed: LightGBM Tweedie on early sales, earlier colours of the
     same style, seasonal department prior, product text score, and the CLIP ViT-B/32 image ridge score + 8 PCA dims).
     W=0 is the pre-launch model: attributes + product text + image, no sales.
  3. Writes one CSV per requested W, ranked within each department (departments with >= 30 launches in the window):
       article_id, product_code, prod_name, department_no, department_name, colour, launch_date,
       pred_units (predicted units in weeks 2-8), rank_in_dept, n_in_dept, pred_top10 (rank <= 10% of the dept),
       early_units (units in the first W days, the signal the model saw), actual_units (units in weeks 2-8 = days
       7..55 after first sale), actual_rank_in_dept, is_winner (true top 10% of the dept), image (path to the photo)
  4. Prints per-W department-level winners caught and units captured (the same metric as the research loop).
     Units captured reproduces eval_v2.py exactly; winners caught can differ by ~0.01 because ties in units at a
     department's 10% cut-off are broken in row order here.

Usage (repo venv):
  .venv/bin/python autoresearch/early/predict_winners.py --start 2019-10-01 --w 0 2
  .venv/bin/python autoresearch/early/predict_winners.py --start 2020-04-01 --end 2020-06-01 --w 0 1 2 3 --out DIR
Default end = start + 2 months; default out = autoresearch/early/predictions/. Needs ~/.cache/hm (transactions,
articles, customers, clip_vitb32.parquet). About 1 minute and < 2.5 GB RAM per window on an M2 Pro.
"""
import argparse
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.expanduser("~/.cache/hm/images")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", required=True, help="first launch date of the window, YYYY-MM-DD")
    ap.add_argument("--end", default="", help="end of the window (exclusive); default start + 2 months")
    ap.add_argument("--w", type=int, nargs="+", default=[0, 2], help="days of sales signal (0 = before launch, max 3)")
    ap.add_argument("--out", default=os.path.join(HERE, "predictions"))
    a = ap.parse_args()

    sys.path.insert(0, HERE)
    os.chdir(HERE)
    import numpy as np
    import pandas as pd
    import early_prepare as ep
    import rolling_eval as rv

    start = pd.Timestamp(a.start)
    end = pd.Timestamp(a.end) if a.end else start + pd.DateOffset(months=2)
    assert all(0 <= w <= 3 for w in a.w), "W must be 0..3"
    ep.load_split = rv.make_window_loader(ep, str(start.date()), str(end.date()))
    preds = {}
    ep.report = lambda p: preds.update(p)
    g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__")

    st = ep._STATE
    ids, y, dept, scored = st["test_ids"], st["y_test"], st["groups"], st["scored"]
    art = st["articles"].reindex(ids)
    rows = st["test_rows"]
    launch = g["split"].data_start + pd.to_timedelta(g["first_day"].reindex(ids).values.astype("int64"), unit="D")
    aid10 = pd.Series(ids).map(lambda x: f"{int(x):010d}")
    img = [os.path.join(IMG_DIR, s[:3], s + ".jpg") for s in aid10]
    base = pd.DataFrame({
        "article_id": aid10.values, "product_code": art["product_code"].values,
        "prod_name": art.get("prod_name", pd.Series("", index=ids)).values,
        "department_no": art["department_no"].values,
        "department_name": art.get("department_name", pd.Series("", index=ids)).values,
        "colour": art.get("colour_group_name", pd.Series("", index=ids)).values,
        "launch_date": pd.DatetimeIndex(launch).date, "actual_units": y.values.astype(int),
        "image": [p if os.path.exists(p) else "" for p in img]}, index=ids)[scored]
    # true winners: the top 10% of each department by weeks 2-8 units (as early_prepare._evaluate_wg)
    base["actual_rank_in_dept"] = base.groupby("department_no")["actual_units"].rank(ascending=False, method="first")
    base["n_in_dept"] = base.groupby("department_no")["actual_units"].transform("size")
    k = np.maximum(1, (base["n_in_dept"] * ep.TOP).astype(int))
    base["is_winner"] = base["actual_rank_in_dept"] <= k

    os.makedirs(a.out, exist_ok=True)
    tag = f"{start.date()}_{end.date()}"
    print(f"window {tag}: {len(base)} launches in {base['department_no'].nunique()} departments, "
          f"{int(base['is_winner'].sum())} winners; model trained on {len(st['train'])} earlier launches")
    for W in a.w:
        p = np.asarray(ep._as_pred(preds[W], ids), dtype=float)
        d = base.copy()
        # W>=1 models predict log units (Tweedie); the W=0 model predicts log1p units
        praw = (np.expm1(p) if W == 0 else np.exp(p))[scored]
        d["pred_units"] = praw.round(1)          # shown rounded; ranked on the raw value (rounding made ties)
        d["_p"] = praw
        d["early_units"] = (rows[rows["age"] < W].groupby("article_id").size().reindex(ids).fillna(0)
                            .values[scored].astype(int))
        d["rank_in_dept"] = d.groupby("department_no")["_p"].rank(ascending=False, method="first").astype(int)
        d["pred_top10"] = d["rank_in_dept"] <= k
        d["actual_rank_in_dept"] = d["actual_rank_in_dept"].astype(int)
        cols = ["article_id", "product_code", "prod_name", "department_no", "department_name", "colour", "launch_date",
                "pred_units", "rank_in_dept", "n_in_dept", "pred_top10", "early_units", "actual_units",
                "actual_rank_in_dept", "is_winner", "image"]
        d = d[cols].sort_values(["department_no", "rank_in_dept"])
        path = os.path.join(a.out, f"winners_{tag}_W{W}.csv")
        d.to_csv(path, index=False)
        caught = (d["pred_top10"] & d["is_winner"]).sum() / d["is_winner"].sum()
        sel = d.groupby("department_no").apply(lambda x: x.loc[x["pred_top10"], "actual_units"].sum()).sum()
        best = d.groupby("department_no").apply(lambda x: x.loc[x["is_winner"], "actual_units"].sum()).sum()
        print(f"W={W}: winners caught {caught:.3f}, units captured {sel / best:.3f}  -> {path}", flush=True)
    os._exit(0)   # skip slow interpreter teardown of the large frames


if __name__ == "__main__":
    main()
