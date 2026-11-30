"""Error analysis, step 1: run early_train.py on one rolling window and save per-article test predictions.

Usage: python diag_dump.py <window index 0..6> <out dir>
Saves <out>/win<i>.npz: ids, y, grp, scored, p1..p3, naive1..3, dept, index_group, product_type, fday, launch_month,
has_sib (earlier colours), online share at W=3.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WI, OUT = int(sys.argv[1]), sys.argv[2]
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np  # noqa: E402
import early_prepare as ep  # noqa: E402
import rolling_eval as rv  # noqa: E402

os.makedirs(OUT, exist_ok=True)
_keep = os.dup(1)                                   # LightGBM's C++ warnings go to a log file, not the console
_log = os.open(os.path.join(OUT, f"win{WI}.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
os.dup2(_log, 1)
os.dup2(_log, 2)
lo, hi = rv.WINDOWS_[WI]
ep.load_split = rv.make_window_loader(ep, lo, hi)
ep.report = lambda p: None
g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__")
st = ep._STATE
ids, y, grp, sc = st["test_ids"], st["y_test"].values, st["groups"].values, st["scored"]
rows = st["test_rows"]
art = st["articles"].reindex(ids)
launch = g["launch"].reindex(ids)
out = dict(ids=ids.values, y=y.astype(float), grp=grp.astype(str), scored=np.asarray(sc),
           dept=art["department_no"].values, index_group=art["index_group_no"].values,
           product_type=art["product_type_no"].values, fday=g["first_day"].reindex(ids).values.astype(np.int64),
           launch_month=launch.dt.month.values, has_sib=(g["SIB"]["psib_n"].reindex(ids).fillna(0).values > 0))
out["p0"] = np.asarray(ep._as_pred(g["preds"][0], ids), dtype=float)
for W in (1, 2, 3):
    out[f"p{W}"] = np.asarray(ep._as_pred(g["preds"][W], ids), dtype=float)
    out[f"naive{W}"] = rows[rows["age"] < W].groupby("article_id").size().reindex(ids).fillna(0).values.astype(float)
np.savez(os.path.join(OUT, f"win{WI}.npz"), **out)
os.write(_keep, f"SAVED win{WI} n={len(ids)} scored={int(np.asarray(sc).sum())}\n".encode())
os._exit(0)
