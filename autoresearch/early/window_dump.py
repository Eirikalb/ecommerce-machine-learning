"""Run one version of early_train.py on one custom test window and save per-article predictions (like diag_dump.py).

The frozen harness is not edited: like rolling_eval.make_window_loader, load_split's source is exec'd in a copy of
early_prepare's namespace with the test window fixed, and optionally HORIZON (outcome days) and DATA_DIR (a
subsampled data folder) overridden there.

Usage: python window_dump.py <out.npz> <lo> <hi> [--horizon 56] [--data DIR] [--rev REV] [--env KEY=VALUE ...]
  --rev   git revision of autoresearch/early/early_train.py to run (default: the working file)
  --env   environment variables for early_train.py (e.g. EARLY_DROP_GROUP=Ladieswear for E29)
Saves ids, y, grp, scored, p0..p3, naive1..3, dept, index_group, product_type, fday, launch_month.
"""
import argparse
import inspect
import os
import runpy
import subprocess
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("lo")
ap.add_argument("hi")
ap.add_argument("--horizon", type=int, default=56)
ap.add_argument("--data", default="")
ap.add_argument("--rev", default="")
ap.add_argument("--env", nargs="*", default=[])
ap.add_argument("--min-group", type=int, default=30)
ap.add_argument("--online-target", action="store_true")   # E87: outcome = online units in weeks 2-8 only
ap.add_argument("--rollout", action="store_true")         # E89: fit a store-rollout classifier on train launches
a = ap.parse_args()
for kv in a.env:
    k, v = kv.split("=", 1)
    os.environ[k] = v
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
_keep = os.dup(1)                                   # LightGBM's C++ warnings go to a log file, not the console
_log = os.open(a.out.replace(".npz", ".log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
os.dup2(_log, 1)
os.dup2(_log, 2)
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np  # noqa: E402
import early_prepare as ep  # noqa: E402

src = textwrap.dedent(inspect.getsource(ep.load_split))
old = '''    if mode == "val":
        test_lo, test_hi = elig.quantile(0.8), None
    else:
        test_lo, test_hi = elig.quantile(0.6), elig.quantile(0.8)'''
assert old in src, "harness changed: window lines not found"
src = src.replace(old, f'''    test_lo, test_hi = pd.Timestamp("{a.lo}"), pd.Timestamp("{a.hi}")''')
src = src.replace('''    if mode not in ("val", "check"):
        raise ValueError(mode)''', "")
ns = dict(vars(ep))
ns["HORIZON"] = a.horizon
ns["MIN_GROUP_TEST"] = a.min_group
if a.data:
    ns["DATA_DIR"] = os.path.expanduser(a.data)
CH = {}   # E87-E89: per-article channel counts of the outcome rows (captured from the harness's target call)
_orig_target = ns["compute_target"]


def _target(rows):
    a = rows["article_id"].values
    st_ = rows["sales_channel_id"].values == 1
    CH.setdefault("online", []).append(pd.Series(~st_).groupby(a).sum())
    CH.setdefault("store", []).append(pd.Series(st_).groupby(a).sum())
    CH.setdefault("store_7_20", []).append(pd.Series(st_ & (rows["age"].values < 21)).groupby(a).sum())
    return _orig_target(rows[~st_] if a_online else rows)


import pandas as pd  # noqa: E402
a_online = a.online_target
ns["compute_target"] = _target
exec(src, ns)
ep.load_split = ns["load_split"]
ep.report = lambda p: None
train_file = os.path.join(HERE, "early_train.py")
if a.rev:
    code = subprocess.run(["git", "show", f"{a.rev}:autoresearch/early/early_train.py"], capture_output=True,
                          text=True, cwd=HERE, check=True).stdout
    train_file = a.out.replace(".npz", "_train.py")
    open(train_file, "w").write(code)
g = runpy.run_path(train_file, run_name="__main__")
st = ep._STATE
ids, y, grp, sc = st["test_ids"], st["y_test"].values, st["groups"].values, st["scored"]
rows = st["test_rows"]
art = st["articles"].reindex(ids)
launch = g["launch"].reindex(ids)
out = dict(ids=ids.values, y=y.astype(float), grp=grp.astype(str), scored=np.asarray(sc),
           dept=art["department_no"].values, index_group=art["index_group_no"].values,
           index_group_name=art["index_group_name"].values.astype(str),
           product_type=art["product_type_no"].values, fday=g["first_day"].reindex(ids).values.astype(np.int64),
           launch_month=launch.dt.month.values, n_train=len(g["tr"]))
out["p0"] = np.asarray(ep._as_pred(g["preds"][0], ids), dtype=float)
for W in (1, 2, 3):
    out[f"p{W}"] = np.asarray(ep._as_pred(g["preds"][W], ids), dtype=float)
    out[f"naive{W}"] = rows[rows["age"] < W].groupby("article_id").size().reindex(ids).fillna(0).values.astype(float)
for k in ("online", "store", "store_7_20"):   # weeks 2-8 channel units of the test launches
    out[f"y_{k}"] = pd.concat(CH[k]).groupby(level=0).sum().reindex(ids).fillna(0).values.astype(float)
out["store_early"] = rows[(rows["sales_channel_id"] == 1)].groupby("article_id").size().reindex(ids).fillna(0).values
if a.rollout:   # E89: P(first store sale in days 7-20 | no store sale in days 1-3), trained on train launches
    import lightgbm as lgb
    tr_ = g["tr"]
    F3 = g["build_features"](3)
    etr = g["early_tr"]
    se_tr = etr[(etr["age"] < 3) & (etr["sales_channel_id"] == 1)].groupby("article_id").size().reindex(tr_.index).fillna(0)
    s720 = pd.concat(CH["store_7_20"]).groupby(level=0).sum()
    lab_tr = (s720.reindex(tr_.index).fillna(0) > 0).values
    m_tr = (se_tr.values == 0)
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, num_threads=3,
                             random_state=0)
    cols = [c for c in F3.columns]
    clf.fit(F3.loc[tr_.index[m_tr], cols], lab_tr[m_tr], categorical_feature=g["ATTRS"])
    out["p_rollout"] = clf.predict_proba(F3.loc[ids, cols])[:, 1]
np.savez(a.out, **out)
os.write(_keep, f"SAVED {a.out} n_test={len(ids)} scored={int(np.asarray(sc).sum())} "
                f"n_groups={len(set(grp[np.asarray(sc)]))} n_train={len(g['tr'])}\n".encode())
os._exit(0)
