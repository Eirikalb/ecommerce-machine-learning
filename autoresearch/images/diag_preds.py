"""E10 robustness: run one train file on one rolling window and save per-article test predictions + metadata.

Usage: python diag_preds.py <train file> <tag> <window index 0..6> <out dir>
Saves <out>/<tag>_<i>.npz: ids, y, grp, scored, p0..p3 (W=0..3), naive1..3, psib_any, dept, fday, index_group,
section, pcode; for a train file with image features also p0_img (W=0 on image score + PCA only) and p0_imgcal
(W=0 on image + launch month/dow).
"""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
TF, TAG, WI, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, pandas as pd
import lightgbm as lgb
import early_prepare as ep, rolling_eval as rv
lo, hi = rv.WINDOWS_[WI]
_ld = rv.make_window_loader(ep, lo, hi)
ep.load_split = _ld
ep.report = lambda p: None
g = runpy.run_path(TF, run_name="__main__")
st = ep._STATE
ids, y, grp, sc = st["test_ids"], st["y_test"].values, st["groups"].values, st["scored"]
rows = st["test_rows"]
art = st["articles"].reindex(ids)
out = dict(ids=ids.values, y=y.astype(float), grp=grp.astype(str), scored=np.asarray(sc),
           psib_any=g["SIB"]["psib_any"].reindex(ids).fillna(0).values,
           dept=art["department_no"].values, index_group=art["index_group_no"].values,
           section=art["section_no"].values, garment_group=art["garment_group_no"].values, pcode=art["product_code"].values,
           fday=g["first_day"].reindex(ids).values.astype(np.int64))
for W in (0, 1, 2, 3):
    out[f"p{W}"] = np.asarray(ep._as_pred(g["preds"][W], ids), dtype=float)
for W in (1, 2, 3):
    out[f"naive{W}"] = rows[rows["age"] < W].groupby("article_id").size().reindex(ids).fillna(0).values.astype(float)
IMG = [c for c in g["IMG_E0"] if c.startswith("img_")]
if IMG:
    F, tr, te = g["F"], g["tr"], g["te"]
    for name, cols in (("p0_img", IMG), ("p0_imgcal", IMG + ["launch_month", "launch_dow"])):
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1,
                              random_state=g["SEED"], num_threads=g["NUM_THREADS"])
        m.fit(F.loc[tr.index, cols], g["ytr"])
        out[name] = m.predict(F.loc[te.index, cols]).astype(float)
np.savez(os.path.join(OUT, f"{TAG}_{WI}.npz"), **out)
print(f"SAVED {TAG}_{WI} n={len(ids)} scored={int(np.asarray(sc).sum())} img={bool(IMG)}", flush=True)
os._exit(0)
