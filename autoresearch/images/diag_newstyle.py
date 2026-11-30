"""Per window: winners caught / units captured split by new style (no earlier colour launched) vs repeat colour."""
import os, sys, runpy, json
HERE, WHICH, LO, HI = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, pandas as pd
import early_prepare as ep, rolling_eval as rv
ep.load_split = rv.make_window_loader(ep, LO, HI)
ep.report = lambda p: None
g = runpy.run_path(WHICH, run_name="__main__")
st = ep._STATE; ids, y, grp, sc = st["test_ids"], st["y_test"].values, st["groups"].values, st["scored"]
new = (g["SIB"]["psib_any"].reindex(ids).fillna(0).values == 0)
out = {}
for W in (0, 1, 2, 3):
    p = np.asarray(ep._as_pred(g["preds"][W], ids), dtype=float)
    pick = np.zeros(len(ids), bool); win = np.zeros(len(ids), bool)
    for d in np.unique(grp[sc]):
        m = np.where(sc & (grp == d))[0]; k = max(1, int(round(0.1 * len(m))))
        pick[m[np.argsort(-p[m], kind="stable")[:k]]] = True
        win[m[np.argsort(-y[m], kind="stable")[:k]]] = True
    for name, s in (("new", new), ("rep", ~new)):
        ws = win & s & sc
        out[f"w{W}_{name}_wc"] = float((pick & ws).sum() / ws.sum())
        out[f"w{W}_{name}_n"] = int(ws.sum())
print("DIAG " + json.dumps(out), flush=True)
os._exit(0)
