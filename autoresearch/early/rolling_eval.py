"""Rolling-origin evaluation of the early-winner model (outside the frozen harness).

For each test window [lo, hi) of launch dates, it reruns the harness split with that window instead of the val/check
quantiles. The split's code is taken verbatim from early_prepare.load_split, with only the window lines swapped, so
the eligibility, target, gap and leak-proof view are identical. Train = launches before lo - 56 days (targets complete
before the window opens); tx = transactions before lo. Then it runs early_train.py unchanged and scores W = 0..3 and
the naive early-units sort, within department (departments with >= 30 test articles), with bootstrap 95% intervals
(articles resampled within each department).

Usage:  .venv/bin/python autoresearch/early/rolling_eval.py            # all windows -> rolling_eval.tsv + table
        .venv/bin/python autoresearch/early/rolling_eval.py --window 3 # one window (child process)
"""
import argparse
import inspect
import json
import os
import runpy
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS_ = [("2019-06-01", "2019-08-01"), ("2019-08-01", "2019-10-01"), ("2019-10-01", "2019-12-01"),
            ("2019-12-01", "2020-02-01"), ("2020-02-01", "2020-04-01"), ("2020-04-01", "2020-06-01"),
            ("2020-06-01", "2020-08-01")]
N_BOOT = 200


def make_window_loader(ep, lo, hi):
    """early_prepare.load_split with the test window fixed to [lo, hi)."""
    src = textwrap.dedent(inspect.getsource(ep.load_split))
    old = '''    if mode == "val":
        test_lo, test_hi = elig.quantile(0.8), None
    else:
        test_lo, test_hi = elig.quantile(0.6), elig.quantile(0.8)'''
    assert old in src, "harness changed: window lines not found"
    src = src.replace(old, f'''    test_lo, test_hi = pd.Timestamp("{lo}"), pd.Timestamp("{hi}")''')
    src = src.replace('''    if mode not in ("val", "check"):
        raise ValueError(mode)''', "")
    ns = dict(vars(ep))
    exec(src, ns)
    return ns["load_split"]


def fast_wg(y, p, grp_idx):
    """Within-group units_captured / winners_caught on numpy arrays (grp_idx: list of index arrays)."""
    cn = cd = ca = nw = 0.0
    for ix in grp_idx:
        yy, pp = y[ix], p[ix]
        k = max(1, int(len(yy) * 0.10))
        tt = np.argsort(-yy, kind="stable")[:k]
        pt = np.argsort(-pp, kind="stable")[:k]
        cn += yy[pt].sum(); cd += yy[tt].sum()
        ca += len(np.intersect1d(tt, pt)); nw += k
    return cn / max(cd, 1.0), ca / nw


def child(i):
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    import early_prepare as ep
    lo, hi = WINDOWS_[i]
    ep.load_split = make_window_loader(ep, lo, hi)
    captured = {}
    ep.report = lambda preds: captured.update(preds)
    runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__")

    st = ep._STATE
    y, ids, grp, sc = st["y_test"], st["test_ids"], st["groups"], st["scored"]
    rows = st["test_rows"]
    P = {f"model_w{W}": ep._as_pred(captured[W], ids) for W in (0, 1, 2, 3)}
    for W in (1, 2, 3):
        P[f"naive_w{W}"] = rows[rows["age"] < W].groupby("article_id").size().reindex(ids).fillna(0).values
    ys, gs = y[sc], grp[sc]
    yv = ys.values.astype(float)
    groups = [np.asarray(v) for v in pd.Series(np.arange(len(gs))).groupby(gs.values).groups.values()]
    rng = np.random.default_rng(0)
    boots = [[rng.choice(g, len(g), replace=True) for g in groups] for _ in range(N_BOOT)]
    out = {"window": f"{lo}..{hi}", "n_test": int(len(ids)), "n_scored": int(sc.sum()),
           "n_depts": int(gs.nunique()), "n_train": int(len(st["train"])), "res": {}}
    for name, p in P.items():
        pv = np.asarray(p, dtype=float)[sc]
        r = ep._evaluate_wg(pv, ys, gs)
        bs = []
        for b in boots:
            ix = np.concatenate(b)
            remap, start = [], 0
            for g in b:
                remap.append(np.arange(start, start + len(g))); start += len(g)
            bs.append(fast_wg(yv[ix], pv[ix], remap))
        bs = np.array(bs)
        out["res"][name] = {"uc": r["units_captured"], "wc": r["winners_caught"],
                            "uc_lo": float(np.percentile(bs[:, 0], 2.5)), "uc_hi": float(np.percentile(bs[:, 0], 97.5)),
                            "wc_lo": float(np.percentile(bs[:, 1], 2.5)), "wc_hi": float(np.percentile(bs[:, 1], 97.5))}
    print("RESULT " + json.dumps(out), flush=True)
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int)
    a = ap.parse_args()
    if a.window is not None:
        return child(a.window)
    recs = []
    for i in range(len(WINDOWS_)):
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--window", str(i)],
                           capture_output=True, text=True, env={**os.environ, "EARLY_SEED": "0"})
        line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print(f"window {i} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"); continue
        rec = json.loads(line[0][7:]); recs.append(rec)
        print(f"{rec['window']}: n_scored {rec['n_scored']}, depts {rec['n_depts']}, train {rec['n_train']}", flush=True)
    rows = []
    for rec in recs:
        for name, v in rec["res"].items():
            rows.append({"window": rec["window"], "predictor": name, **v, "n_scored": rec["n_scored"],
                         "n_depts": rec["n_depts"], "n_train": rec["n_train"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "rolling_eval.tsv"), sep="\t", index=False, float_format="%.4f")
    show = df.assign(uc=lambda d: d.apply(lambda r: f"{r.uc:.3f} [{r.uc_lo:.3f}, {r.uc_hi:.3f}]", axis=1),
                     wc=lambda d: d.apply(lambda r: f"{r.wc:.3f} [{r.wc_lo:.3f}, {r.wc_hi:.3f}]", axis=1))
    print(show.pivot(index="window", columns="predictor", values="wc").to_string())
    print(show.pivot(index="window", columns="predictor", values="uc").to_string())


if __name__ == "__main__":
    main()
