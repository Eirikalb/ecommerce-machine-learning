"""E10o: is visual novelty good or bad for a launch, and does it depend on the season?

Runs early_train.py for one rolling window with the E10o novelty block on (through _OVERRIDE; the MLP probe off to save
time), then relates the novelty of the window's launches to their department-relative log outcome (log1p(units in
weeks 2-8) minus the department's train mean):
  * Spearman correlations, overall and by launch season / index group, for train launches (Nov 2018 .. the window)
    and the window's test launches; also after removing what the image ridge score already explains
  * winner rate (top 10% within department) and mean outcome by within-department novelty quintile, by season
nov_max = highest cosine similarity of the photo to any launch of the same department in the 365 days before it
(other colours of the same product excluded); novelty = 1 - nov_max. nov_recent = the same over the last 28 days,
nov_lastyear = over launches 335..395 days earlier (the same season a year ago).

Usage: python diag_novelty.py [window index 0-6, default 6] [--log-file path]
"""
import argparse
import os
import runpy
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import early_prepare as ep  # noqa: E402
import rolling_eval as rv  # noqa: E402

SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer",
          8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
COLS = ["nov_max", "nov_top5", "nov_recent", "nov_lastyear"]


def spear(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return pd.Series(a[m]).rank().corr(pd.Series(b[m]).rank()), int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("window", nargs="?", type=int, default=6)
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
    lo, hi = rv.WINDOWS_[a.window]
    ep.load_split = rv.make_window_loader(ep, lo, hi)
    ep.report = lambda preds: None
    g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__",
                       init_globals={"_OVERRIDE": {"NOV": {"on": True}, "MLP": {"on": False}}})
    IMGF, tr, te, art_attr, launch = g["IMGF"], g["tr"], g["te"], g["art_attr"], g["launch"]
    st = ep._STATE
    ly_tr = np.log1p(tr["y"].values)
    dep_tr = art_attr["department_no"].loc[tr.index].values
    dm = pd.Series(ly_tr).groupby(dep_tr).mean()
    y_te = pd.Series(np.asarray(st["y_test"], dtype=float), index=np.asarray(st["test_ids"])).reindex(te.index).values
    rows = []
    for name, idx, ly in (("train", tr.index, ly_tr), ("test", te.index, np.log1p(y_te))):
        d = IMGF.loc[idx, COLS + ["nov_n", "img_score"]].copy()
        d["dept"] = art_attr["department_no"].loc[idx].values
        d["rel"] = ly - d["dept"].map(dm).values
        d["month"] = launch.loc[idx].dt.month.values
        d["season"] = d["month"].map(SEASON)
        d["igrp"] = art_attr["index_group_no"].loc[idx].values
        d["set"] = name
        # winners: top 10% within department (departments with >= 30 launches in the set)
        n_d = d.groupby("dept")["rel"].transform("size")
        d["win"] = (d.groupby("dept")["rel"].rank(ascending=False, pct=True) <= 0.10) & (n_d >= 30)
        d["nov_q"] = np.ceil(d.groupby("dept")["nov_max"].rank(pct=True, ascending=False) * 5).clip(1, 5)
        rows.append(d)
    D = pd.concat(rows)
    D = D[D["nov_n"] >= 20]
    say(f"E10o novelty diagnostic, window {lo}..{hi}: {(D['set'] == 'train').sum()} train / "
        f"{(D['set'] == 'test').sum()} test launches with >= 20 same-department launches in the past year")
    say("Spearman with the dept-relative log outcome (positive = similar to past launches sells better):")
    for s in ("train", "test"):
        x = D[D["set"] == s]
        rr = x["rel"].values
        # what the image ridge score leaves: residual of rel on img_score (linear), then correlate
        okk = np.isfinite(x["img_score"].values)
        b = np.polyfit(x["img_score"].values[okk], rr[okk], 1)
        res = rr - np.polyval(b, np.nan_to_num(x["img_score"].values))
        line = "  ".join(f"{c} {spear(x[c].values, rr)[0]:+.3f}" for c in COLS)
        line2 = "  ".join(f"{c} {spear(x[c].values, res)[0]:+.3f}" for c in COLS)
        say(f"  {s:5s}: {line}")
        say(f"  {s:5s} beyond img_score: {line2}")
    say("By launch season (nov_max vs outcome; n):")
    for s in ("train", "test"):
        x = D[D["set"] == s]
        parts = []
        for se in ("winter", "spring", "summer", "autumn"):
            z = x[x["season"] == se]
            if len(z) >= 200:
                r, n = spear(z["nov_max"].values, z["rel"].values)
                parts.append(f"{se} {r:+.3f} ({n})")
        say(f"  {s:5s}: " + "  ".join(parts))
    say("By launch month, train (nov_max vs outcome):")
    x = D[D["set"] == "train"]
    say("  " + "  ".join(f"{m}:{spear(x[x['month'] == m]['nov_max'].values, x[x['month'] == m]['rel'].values)[0]:+.2f}"
                         for m in range(1, 13) if (x["month"] == m).sum() >= 200))
    say("By index group, train (nov_max vs outcome; n):")
    say("  " + "  ".join(f"{gname}:{spear(x[x['igrp'] == gname]['nov_max'].values, x[x['igrp'] == gname]['rel'].values)[0]:+.3f}"
                         f" ({(x['igrp'] == gname).sum()})" for gname in sorted(x["igrp"].unique())))
    say("Within-department novelty quintile (1 = most similar to past launches, 5 = most novel):")
    for s in ("train", "test"):
        x = D[D["set"] == s]
        t = x.groupby("nov_q").agg(n=("rel", "size"), mean_rel=("rel", "mean"), win_rate=("win", "mean"),
                                   nov_max=("nov_max", "mean"))
        say(f"  {s}:")
        for q, r in t.iterrows():
            say(f"    q{int(q)}: n {int(r['n']):5d}  mean sim {r['nov_max']:.3f}  mean rel {r['mean_rel']:+.3f}  "
                f"winner rate {r['win_rate']:.3f}")
    say("Winner rate by season x novelty quintile, train:")
    x = D[D["set"] == "train"]
    t = x.pivot_table(index="season", columns="nov_q", values="win", aggfunc="mean")
    for se, r in t.iterrows():
        say(f"  {se:6s} " + "  ".join(f"q{int(c)} {v:.3f}" for c, v in r.items()))
    if out:
        out.close()
    os._exit(0)


if __name__ == "__main__":
    main()
