"""C86: new arrivals in baskets.

A basket = customer x day. New launch: an article in its first 4 weeks on sale (first sale on or after 2018-11-15,
so the start of the data does not pass for a launch); established: 8+ weeks on sale. Established best seller in
week w: an established article in the top 5% of articles by units over the 4 weeks before w (computed from those weeks
only). Baskets from 2019-01-01.
(a) Where launches sit: share of lines that are new launches in single- and multi-article baskets; whether baskets
    with a launch also hold a best seller more than baskets of the same size without one.
(b) Launch level (launches first sold 2019-01-01 .. 2020-07-27, 8 weeks of follow-up): in its first week, the share of
    a launch's baskets that hold an established best seller. Outcome: units in weeks 2-8 (days 7-55). Everything is
    relative to launches of the same department and launch month. Compared within deciles of first-week units, and in
    a regression that holds first-week units, the multi-article share and the online share fixed.
(c) Early-winner model (as markdown_sim / the early loop, first two days): LightGBM on two-day sales + attributes,
    trained on launches first sold 2018-11-15 .. 2019-10-31, tested on 2020-01-01 .. 2020-07-27, with and without
    basket context of the first two days (multi-article share, best-seller share, other-launch share, mean basket
    size and value). Test: Spearman with the department-relative outcome and the share of each department's true
    top 10% caught by its predicted top 10% (3 seeds).

usage: newin.py [--data hm|villoid] [--out analysis_newin.md]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

EUR = 4700.0 / 11.5
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def rel(v, grp):
    return v - pd.Series(v).groupby(grp).transform("mean").values


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def caught(pred, y, grp, share=0.10):
    df = pd.DataFrame({"p": pred, "y": y, "g": grp})
    hit, tot = 0, 0
    for _, d in df.groupby("g"):
        k = int(len(d) * share)
        if k < 1:
            continue
        top_true = set(d.y.nlargest(k).index)
        hit += len(top_true & set(d.p.nlargest(k).index))
        tot += k
    return hit / tot


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    if x.data == "villoid":
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
    tx = cp._load("full")
    art = cp._articles().sort_values("article_id").reset_index(drop=True)
    aid = art.article_id.values.astype(np.int64)
    na = len(aid)
    ai = np.searchsorted(aid, tx.art).astype(np.int32)
    dy = tx.day.astype(np.int32)
    new_b = np.r_[True, (np.diff(tx.day) != 0) | (np.diff(tx.cid) != 0)]
    st = np.nonzero(new_b)[0]
    bid = (np.cumsum(new_b) - 1).astype(np.int32)
    del new_b
    first = np.full(na, 1 << 20, np.int64)
    np.minimum.at(first, ai, dy)
    age = (dy - first[ai]).astype(np.int32)
    is_new = (age < 28) & (first[ai] >= cp.day("2018-11-15"))
    # weekly best sellers among established articles, from the 4 weeks before each week
    wk = dy // 7
    nw = int(wk.max()) + 1
    U = np.bincount(ai.astype(np.int64) * nw + wk, minlength=na * nw).reshape(na, nw).astype(np.float32)
    C = np.cumsum(U, axis=1)
    R4 = np.zeros_like(U)
    R4[:, 4:] = C[:, 3:-1] - np.c_[np.zeros(na), C[:, :-5]]             # units in weeks w-4 .. w-1
    del C
    BS = np.zeros((na, nw), bool)
    for w in range(4, nw):
        est = (w * 7 - first >= 56) & (R4[:, w] > 0)
        live = R4[:, w] > 0
        thr = np.quantile(R4[live, w], 0.95) if live.any() else np.inf
        BS[:, w] = est & (R4[:, w] >= thr)
    del R4
    is_bs = BS[ai, wk]
    # distinct articles per basket (dedupe repeated units: keep the first line of each basket x article)
    u, first_line = np.unique(bid.astype(np.int64) * na + ai, return_index=True)
    keep = np.zeros(len(ai), bool)
    keep[first_line] = True
    del u, first_line
    n_art = np.bincount(bid[keep], minlength=len(st))
    n_new = np.bincount(bid[keep], weights=is_new[keep].astype(np.float64), minlength=len(st))
    n_bs = np.bincount(bid[keep], weights=is_bs[keep].astype(np.float64), minlength=len(st))
    val = np.add.reduceat(tx.price.astype(np.float64), st) * EUR
    bday = dy[st]
    lab = "Villoid replica (online only)" if x.data == "villoid" else "H&M (all channels)"
    say(f"# C86: new arrivals in baskets, {lab}\n")
    # (a)
    late = bday >= cp.day("2019-01-01")
    L = keep & late[bid]
    multi_line = n_art[bid] >= 2
    say("## Where new launches sit\n")
    say(f"Lines from 2019 on (one per basket and article): {L.sum():,}. New launches (first 4 weeks on sale) are "
        f"{is_new[L & ~multi_line].mean():.1%} of the articles in single-article baskets and "
        f"{is_new[L & multi_line].mean():.1%} in multi-article baskets; established best sellers "
        f"{is_bs[L & ~multi_line].mean():.1%} and {is_bs[L & multi_line].mean():.1%}.\n")
    has_new = n_new >= 1
    say(f"Baskets with a new launch hold 2+ articles in {(n_art[late & has_new] >= 2).mean():.0%} of cases, baskets "
        f"without one in {(n_art[late & ~has_new] >= 2).mean():.0%} (they are bigger: {n_art[late & has_new].mean():.2f} "
        f"vs {n_art[late & ~has_new].mean():.2f} articles, €{val[late & has_new].mean():.1f} vs "
        f"€{val[late & ~has_new].mean():.1f}).\n")
    say("What a launch is bought with, by basket size. In baskets with a launch: the share of the other articles that "
        "are launches too, and the share of the non-launch articles that are established best sellers; in baskets "
        "without a launch, the share of articles that are best sellers:\n")
    say("| distinct articles | baskets with a launch | other articles: launches | non-launch articles: best sellers "
        "| baskets without a launch | articles: best sellers |\n|---|---|---|---|---|---|")
    for lo, hi in ((2, 2), (3, 3), (4, 5), (6, 10), (11, 10 ** 6)):
        m = late & (n_art >= lo) & (n_art <= hi)
        nm = f"{lo}" if lo == hi else (f"{lo}–{hi}" if hi < 10 ** 6 else f"{lo}+")
        w, wo = m & has_new, m & ~has_new
        say(f"| {nm} | {w.sum():,} | {(n_new[w] - 1).sum() / (n_art[w] - 1).sum():.1%} | "
            f"{n_bs[w].sum() / max((n_art[w] - n_new[w]).sum(), 1):.1%} | {wo.sum():,} | "
            f"{n_bs[wo].sum() / n_art[wo].sum():.1%} |")
    say(f"\nLaunches are {is_new[L].mean():.1%} of all articles bought (one per basket) and established best sellers "
        f"{is_bs[L].mean():.1%}.\n")
    # (b) launch level, first week
    def launch_feats(days):
        m = keep & (age < days) & (first[ai] >= cp.day("2018-11-15"))
        la, lb = ai[m], bid[m]
        other_bs = n_bs[lb] - is_bs[m]
        other_new = n_new[lb] - is_new[m]
        nb = np.bincount(la, minlength=na).astype(np.float64)
        f = {"baskets": nb}
        for nm, v in (("multi", n_art[lb] >= 2), ("with_bs", other_bs >= 1), ("with_new", other_new >= 1),
                      ("size", n_art[lb]), ("value", val[lb])):
            f[nm] = np.bincount(la, weights=v.astype(np.float64), minlength=na) / np.maximum(nb, 1)
        return f
    tgt = (age >= 7) & (age < 56)
    y = np.bincount(ai[tgt], minlength=na).astype(np.float64)
    u7 = np.bincount(ai[age < 7], minlength=na).astype(np.float64)
    on7 = np.bincount(ai[age < 7], weights=(tx.ch[age < 7] == 2).astype(np.float64), minlength=na) / np.maximum(u7, 1)
    F7 = launch_feats(7)
    dept = art.department_no.astype("category").cat.codes.values
    month = (pd.to_datetime(cp.date(0)) + pd.to_timedelta(np.minimum(first, 800), unit="D")).to_period("M").astype(str).values
    minb = 5 if x.data == "hm" else 3
    L1 = (first >= cp.day("2019-01-01")) & (first <= cp.day("2020-07-27")) & (F7["baskets"] >= minb)
    idx = np.nonzero(L1)[0]
    grp = pd.Series(dept[idx]).astype(str).values + "|" + month[idx]
    yr = rel(np.log1p(y[idx]), grp)
    xr = rel(np.log1p(u7[idx]), grp)
    wb = F7["with_bs"][idx]
    say(f"\n## Launches paired with a best seller in their first week\n")
    say(f"{len(idx):,} launches first sold 2019-01-01 .. 2020-07-27 with {minb}+ baskets in their first week. In a "
        f"launch's first-week baskets, {np.mean(wb):.0%} on average also hold an established best seller (median "
        f"{np.median(wb):.0%}); {np.mean(F7['multi'][idx]):.0%} hold 2+ articles. Outcome: weeks 2–8 units relative to "
        "launches of the same department and month.\n")
    dec = pd.qcut(pd.Series(xr).rank(method="first"), 10, labels=False).values
    diffs, ns = [], []
    for d in range(10):
        m = dec == d
        t = pd.qcut(pd.Series(wb[m]).rank(method="first"), 3, labels=False).values
        diffs.append(yr[m][t == 2].mean() - yr[m][t == 0].mean())
        ns.append(m.sum())
    dmean = np.average(diffs, weights=ns)
    say(f"Within deciles of first-week units, launches in the top third by best-seller pairing sell "
        f"{np.expm1(dmean):+.0%} weeks 2–8 units against the bottom third (decile range {np.expm1(min(diffs)):+.0%} to "
        f"{np.expm1(max(diffs)):+.0%}).\n")
    cols = [np.ones(len(idx)), xr, wb, F7["multi"][idx], on7[idx], rel(np.log1p(F7["size"][idx]), grp)]
    names = ["intercept", "first-week units (relative, log)", "share with a best seller", "share multi-article",
             "online share", "mean basket size (relative, log)"]
    ok = [0] + [i for i in range(1, len(cols)) if np.std(cols[i]) > 1e-9]   # the replica is all online
    Z = np.column_stack([cols[i] for i in ok])
    names = [names[i] for i in ok]
    beta, *_ = np.linalg.lstsq(Z, yr, rcond=None)
    r = yr - Z @ beta
    ZtZi = np.linalg.inv(Z.T @ Z)
    se = np.sqrt(np.diag(ZtZi @ (Z.T * r ** 2) @ Z @ ZtZi))
    say("| regression of weeks 2–8 units (relative, log) | coefficient | robust s.e. |\n|---|---|---|")
    for nm, b_, s_ in zip(names[1:], beta[1:], se[1:]):
        say(f"| {nm} | {b_:+.3f} | {s_:.3f} |")
    say(f"\nA launch whose first-week baskets all hold a best seller vs none: {np.expm1(beta[2]):+.0%} weeks 2–8 units "
        "at the same first-week units.\n")
    # (c) early-winner model with basket context of the first two days
    early = age < 2
    u2 = np.bincount(ai[early], minlength=na).astype(np.float64)
    u0 = np.bincount(ai[age == 0], minlength=na).astype(np.float64)
    on2 = np.bincount(ai[early], weights=(tx.ch[early] == 2).astype(np.float64), minlength=na) / np.maximum(u2, 1)
    p2 = np.bincount(ai[early], weights=tx.price[early].astype(np.float64), minlength=na) / np.maximum(u2, 1)
    ce = np.nonzero(early)[0]
    buyers = np.bincount(np.unique(ai[ce].astype(np.int64) * 2_000_000 + tx.cid[ce]) // 2_000_000, minlength=na)
    F2 = launch_feats(2)
    cats = {c: art[c].astype("category").cat.codes.values for c in
            ("department_no", "product_type_no", "colour_group_code", "garment_group_no", "section_no")}
    fdate = pd.to_datetime(cp.date(0)) + pd.to_timedelta(np.minimum(first, 800), unit="D")
    base = [u2, u0, u2 - u0, buyers, on2, p2, fdate.month.values, fdate.day_of_week.values] + [cats[c] for c in cats]
    bnames = ["u2", "u0", "u1", "buyers", "online", "price", "month", "dow"] + list(cats)
    bask = [F2["multi"], F2["with_bs"], F2["with_new"], F2["size"], F2["value"]]
    knames = ["b_multi", "b_with_bs", "b_with_new", "b_size", "b_value"]
    tr = (first >= cp.day("2018-11-15")) & (first <= cp.day("2019-10-31")) & (u2 > 0)
    te = (first >= cp.day("2020-01-01")) & (first <= cp.day("2020-07-27")) & (u2 > 0)
    ti = np.nonzero(te)[0]
    gte = pd.Series(dept[ti]).astype(str).values + "|" + month[ti]
    ytrue = rel(np.log1p(y[ti]), gte)
    say("## Basket context as an early-winner signal (first two days)\n")
    say(f"Train {tr.sum():,} launches (first sold 2018-11-15 .. 2019-10-31), test {te.sum():,} (2020-01-01 .. "
        "2020-07-27), both with a sale in the first two days. Outcome log weeks 2–8 units; scored relative to the "
        "department and month.\n")
    say("| features | Spearman, 3 seeds | department top 10% caught, 3 seeds |\n|---|---|---|")
    for nm, cols, names_ in (("two-day sales + attributes (as the early loop)", base, bnames),
                             ("+ basket context", base + bask, bnames + knames)):
        X = np.column_stack(cols).astype(np.float32)
        sp, ca = [], []
        for seed in range(3):
            m = lgb.train(dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
                               feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                               num_threads=cp.NUM_THREADS, seed=seed, verbose=-1, deterministic=True),
                          lgb.Dataset(X[tr], np.log1p(y[tr]), feature_name=names_, categorical_feature=list(cats)),
                          300)
            p = rel(m.predict(X[ti]), gte)
            sp.append(spearman(p, ytrue))
            ca.append(caught(p, ytrue, dept[ti]))
        say(f"| {nm} | {np.mean(sp):.4f} (±{np.std(sp):.4f}) | {np.mean(ca):.3f} (±{np.std(ca):.3f}) |")
    say("")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
