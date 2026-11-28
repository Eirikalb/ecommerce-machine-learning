"""C81: does a targeted markdown policy pay where a blanket one doesn't?

Launches: articles first sold from 2020-01-01 to 2020-07-27 (8 weeks of follow-up), demand = units in days 7-55
(weeks 2-8, all channels). Loser flags, bottom 20% of the department:
  model    LightGBM on the first two days (units per day, buyers, online share, price) + attributes (department,
           product type, colour, garment group, section, launch month, weekday), trained on launches first sold
           2018-11-15 .. 2019-10-31 (their outcome ends before the test launches), predicting log weeks 2-8 units
  naive    the lowest units in the first two days
  perfect  the true bottom 20% by weeks 2-8 units (an upper bound)
P&L (the early loop's ops_sim assumptions): price 1, unit cost 0.40, leftovers to an outlet at 0.20 after week 8;
stock = the department's mean demand per article (equal split, so losers end with leftovers); weeks 2-8 demand
spread evenly over 7 weeks. A markdown of depth m from day 7 or day 28 multiplies weekly demand by (1 - m)^e while
it lasts, with e = the department's shrunk elasticity from elasticity.py (truth and selection both; optimistic).
Policies: markdown the flagged losers in every department (blanket) or only where e < -1.5 (targeted); baseline =
no markdown, leftovers to the outlet. Sensitivities: the lift fades after 4 weeks; depth-adjusted elasticity
(e x the depth band's pooled elasticity / the pooled value; small cuts barely move demand).

usage: markdown_sim.py [--out analysis_markdown.md]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

PRICE, COST, SALV = 1.0, 0.40, 0.20
OUT = []
DEPTH_E = {0.20: 0.10, 0.30: -0.72, 0.40: -2.06}     # elasticity.py depth bands (10-20%, 20-35%, 35-50%) on H&M


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def season(D, S, md_from, depth, e, lift_weeks=99):
    """Per article over the 7 weeks of days 7-55; md_from = first marked-down week index (0-based), -1 = never."""
    rem = S.astype(float).copy()
    rev = np.zeros(len(D))
    lift = (1 - depth) ** e
    for wk in range(7):
        on = (md_from >= 0) & (wk >= md_from)
        mult = np.where(on & (wk < md_from + lift_weeks), lift, 1.0)
        s = np.minimum(rem, D / 7 * mult)
        rev += s * np.where(on, PRICE * (1 - depth), PRICE)
        rem -= s
    return rev + SALV * rem


def bottom(score, grp, share=0.2, rng=None):
    flag = np.zeros(len(score), bool)
    df = pd.DataFrame({"s": score + 1e-9 * rng.random(len(score)), "g": grp})
    for _, idx in df.groupby("g").groups.items():
        idx = np.asarray(idx)
        k = max(1, int(len(idx) * share))
        flag[idx[np.argsort(df["s"].values[idx], kind="stable")[:k]]] = True
    return flag


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    rng = np.random.default_rng(0)
    tx = cp._load("full")
    art = cp._articles().sort_values("article_id").reset_index(drop=True)
    aid = art.article_id.values.astype(np.int64)
    ai = np.searchsorted(aid, tx.art)
    na = len(aid)
    first = np.full(na, 1 << 20, np.int64)
    for s in range(0, len(tx), 4_000_000):
        np.minimum.at(first, ai[s:s + 4_000_000], tx.day[s:s + 4_000_000].astype(np.int64))
    age = tx.day.astype(np.int64) - first[ai]
    early = age < 2
    tgt = (age >= 7) & (age < 56)
    y = np.bincount(ai[tgt], minlength=na).astype(np.float64)
    u2 = np.bincount(ai[early], minlength=na).astype(np.float64)
    u0 = np.bincount(ai[age == 0], minlength=na).astype(np.float64)
    on2 = np.bincount(ai[early], weights=(tx.ch[early] == 2).astype(np.float64), minlength=na) / np.maximum(u2, 1)
    p2 = np.bincount(ai[early], weights=tx.price[early].astype(np.float64), minlength=na) / np.maximum(u2, 1)
    ce = np.nonzero(early)[0]
    buyers = np.bincount(np.unique(ai[ce].astype(np.int64) * 2_000_000 + tx.cid[ce]) // 2_000_000, minlength=na)
    cat = {c: art[c].astype("category").cat.codes.values for c in
           ("department_no", "product_type_no", "colour_group_code", "garment_group_no", "section_no")}
    fdate = pd.to_datetime(cp.date(0)) + pd.to_timedelta(np.minimum(first, 800), unit="D")
    X = np.column_stack([u2, u0, u2 - u0, buyers, on2, p2, fdate.month.values, fdate.dayofweek.values] +
                        [cat[c] for c in cat]).astype(np.float32)
    names = ["u2", "u0", "u1", "buyers", "online", "price", "month", "dow"] + list(cat)
    tr = (first >= cp.day("2018-11-15")) & (first <= cp.day("2019-10-31"))
    te = (first >= cp.day("2020-01-01")) & (first <= cp.day("2020-07-27"))
    m = lgb.train(dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
                       feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=cp.NUM_THREADS,
                       seed=0, verbose=-1, deterministic=True),
                  lgb.Dataset(X[tr], np.log1p(y[tr]), feature_name=names,
                              categorical_feature=list(cat)), 300)
    idx = np.nonzero(te)[0]
    D, dept = y[idx], cat["department_no"][idx]
    pred = m.predict(X[idx])
    flags = {"model": bottom(pred, dept, rng=rng), "naive": bottom(u2[idx], dept, rng=rng),
             "perfect": bottom(D, dept, rng=rng)}
    true = flags["perfect"]
    el = json.load(open(os.path.join(HERE, ".cache", "elasticity_hm.json")))
    e_d = np.array([el["dept"].get(str(int(d)), el["pooled"]) for d in dept])
    pooled = el["pooled"]
    S = pd.Series(D).groupby(dept).transform("mean").values             # equal stock per article in a department
    maxm = (PRICE - COST) * D.sum()
    base = (season(D, S, np.full(len(D), -1), 0.0, 0.0).sum() - COST * S.sum()) / maxm
    elastic = e_d < -1.5
    say("# C81: markdown policy simulation (H&M launches Jan–Jul 2020)\n")
    say(f"{len(idx):,} launches; loser flags = bottom 20% of the department by weeks 2–8 units. Precision of the flags "
        f"(share of flagged that are true bottom-20%): model {np.mean(true[flags['model']]):.2f}, naive "
        f"{np.mean(true[flags['naive']]):.2f} (the early loop's model 0.40, naive 0.31). "
        f"{elastic.mean():.0%} of the launches are in elastic departments (e < −1.5; {int((np.array(list(el['dept'].values())) < -1.5).sum())} "
        "departments).\n")
    say(f"Baseline, no markdown (leftovers to the outlet at 0.20): gross margin **{100 * base:.1f}%** of the best "
        "possible. Cells: change in gross margin, points of the best possible, vs that baseline.\n")
    rows = []
    for variant in ("department elasticity", "depth-adjusted"):
        for lw in (99, 4):
            for fl in ("model", "naive", "perfect"):
                for where in ("blanket", "targeted"):
                    for start, md in (("day 7", 0), ("day 28", 3)):
                        cells = []
                        for depth in (0.20, 0.30, 0.40):
                            e = e_d if variant == "department elasticity" else \
                                np.minimum(e_d * DEPTH_E[depth] / pooled, 0.0)     # a cut never lowers demand
                            sel = flags[fl] & (elastic if where == "targeted" else True)
                            mdw = np.where(sel, md, -1)
                            mm = (season(D, S, mdw, depth, e, lw).sum() - COST * S.sum()) / maxm
                            cells.append(100 * (mm - base))
                        rows.append((variant, lw, fl, where, start, cells))
    for variant in ("department elasticity", "depth-adjusted"):
        for lw in (99, 4):
            say(f"## {variant.capitalize()}, lift {'lasting' if lw == 99 else 'fading after 4 weeks'}\n")
            say("| flags | where | from | 20% off | 30% off | 40% off |\n|---|---|---|---|---|---|")
            for r in rows:
                if r[0] == variant and r[1] == lw:
                    say(f"| {r[2]} | {r[3]} | {r[4]} | " + " | ".join(f"{c:+.2f}" for c in r[5]) + " |")
            say("")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
