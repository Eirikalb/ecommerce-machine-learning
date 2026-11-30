"""C84: basket structure. A basket = one customer's purchases on one day (all channels).

- Items per basket (lines; a repeated article is one line per unit) and distinct articles; basket value at the payback
  scale (1 data price unit = 4,700 NOK, 11.5 NOK per EUR; mean basket about EUR 40 on H&M).
- Department pairs above chance: lift = n(A and B) x N / (n(A) n(B)) over all N baskets, minimum support 0.01% of
  baskets and at least 30 baskets. The same for product groups.
- Which first item predicts a larger basket: the basket's first line (file order; baskets are contiguous runs in the
  file, repeated articles sit on adjacent lines and the lines are not sorted by article or price, so this is
  probably receipt order) by product group, department, price quartile, channel and article age. Then a
  time-respecting LightGBM for P(2+ distinct articles): trained on baskets of 2019-03-01 .. 2019-12-31, tested on
  2020-01-01 onward, with the first item's attributes, the customer's past baskets, or both (test ROC-AUC).

usage: basket.py [--data hm|villoid] [--out analysis_basket.md]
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

NOK_PER_UNIT, NOK_PER_EUR = 4700.0, 11.5
EUR = NOK_PER_UNIT / NOK_PER_EUR
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def build(tx, aid, art):
    """Basket arrays (one entry per basket) and the line arrays they index."""
    nc = int(tx.cid.max()) + 1
    key = tx.day.astype(np.int64) * nc + tx.cid
    st = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    del key
    n_lines = np.diff(np.r_[st, len(tx)])
    bid = np.zeros(len(tx), np.int64)
    bid[st[1:]] = 1
    bid = np.cumsum(bid)
    ai = np.searchsorted(aid, tx.art).astype(np.int64)
    ua = np.unique(bid * len(aid) + ai)
    n_art = np.bincount(ua // len(aid), minlength=len(st))
    del ua
    B = pd.DataFrame({"day": tx.day[st].astype(np.int64), "cid": tx.cid[st], "online": tx.ch[st] == 2,
                      "lines": n_lines, "arts": n_art,
                      "value": np.add.reduceat(tx.price.astype(np.float64), st) * EUR,
                      "first_ai": ai[st], "first_price": tx.price[st].astype(np.float64) * EUR})
    return B, bid, ai, st


def pairs(bid, code, ncode):
    """Baskets per code and per code pair (a < b) for a per-line code array."""
    u = np.unique(bid * ncode + code)
    b, c = u // ncode, u % ncode
    n1 = np.bincount(c, minlength=ncode).astype(np.float64)
    n2 = np.zeros(ncode * ncode)
    j = 1
    while True:
        m = b[:-j] == b[j:]
        if not m.any():
            break
        n2 += np.bincount(c[:-j][m] * ncode + c[j:][m], minlength=ncode * ncode)
        j += 1
    per_basket = np.bincount(b)
    return n1, n2.reshape(ncode, ncode), per_basket


def lift_table(n1, n2, N, names, top=12, common=8):
    minsup = max(30, 1e-4 * N)
    a, b = np.nonzero(n2 >= minsup)
    lift = n2[a, b] * N / (n1[a] * n1[b])
    say(f"Pairs with at least {minsup:,.0f} baskets: {len(a):,}. Highest lift:\n")
    say("| pair | baskets with both | lift |\n|---|---|---|")
    for k in np.argsort(-lift)[:top]:
        say(f"| {names[a[k]]} + {names[b[k]]} | {n2[a[k], b[k]]:,.0f} | {lift[k]:.1f} |")
    say("\nMost common pairs:\n")
    say("| pair | baskets with both | share of baskets | lift |\n|---|---|---|---|")
    for k in np.argsort(-n2[a, b])[:common]:
        say(f"| {names[a[k]]} + {names[b[k]]} | {n2[a[k], b[k]]:,.0f} | {n2[a[k], b[k]] / N:.2%} | {lift[k]:.1f} |")
    say("")


def history(B):
    """The customer's past baskets before this one: count, mean distinct articles, share multi, days since last."""
    o = np.lexsort((B.day.values, B.cid.values))
    cid, dy, ar, val = B.cid.values[o], B.day.values[o], B.arts.values[o].astype(np.float64), B.value.values[o]
    new = np.r_[True, cid[1:] != cid[:-1]]
    grp = np.cumsum(new) - 1
    start = np.nonzero(new)[0]
    idx = np.arange(len(cid)) - start[grp]                                   # number of past baskets
    def past(x):
        c = np.cumsum(x)
        prev = np.r_[0.0, c[:-1]]
        return prev - np.r_[0.0, c][start[grp]]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_arts = past(ar) / idx
        multi = past((ar >= 2).astype(np.float64)) / idx
        mean_val = past(val) / idx
    gap = np.where(new, np.nan, np.r_[np.nan, np.diff(dy).astype(np.float64)])
    H = np.full((len(cid), 5), np.nan)
    H[o] = np.column_stack([idx, mean_arts, multi, mean_val, gap])
    return H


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
    B, bid, ai, st = build(tx, aid, art)
    N = len(B)
    lab = "Villoid replica (online only)" if x.data == "villoid" else "H&M (all channels)"
    say(f"# C84: basket structure, {lab}\n")
    say(f"{len(tx):,} lines in {N:,} baskets (customer × day). Lines per basket: mean {B.lines.mean():.2f}, median "
        f"{B.lines.median():.0f}; distinct articles: mean {B.arts.mean():.2f}. Basket value: mean €{B.value.mean():.1f}, "
        f"median €{B.value.median():.1f} (1 price unit = 4,700 NOK, 11.5 NOK/EUR). "
        f"{(B.arts >= 2).mean():.0%} of baskets hold 2+ distinct articles and carry "
        f"{B.value[B.arts >= 2].sum() / B.value.sum():.0%} of the value.\n")
    if x.data == "hm":
        for nm, m in (("online", B.online.values), ("store", ~B.online.values)):
            say(f"- {nm}: {m.mean():.0%} of baskets, mean {B.lines[m].mean():.2f} lines, €{B.value[m].mean():.1f}, "
                f"{(B.arts[m] >= 2).mean():.0%} with 2+ articles")
        say("")
    say("## Items per basket\n")
    say("| lines | share of baskets | share of value | mean value | distinct articles |\n|---|---|---|---|---|")
    for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 10 ** 6)):
        m = (B.lines >= lo) & (B.lines <= hi)
        nm = f"{lo}" if lo == hi else (f"{lo}–{hi}" if hi < 10 ** 6 else f"{lo}+")
        say(f"| {nm} | {m.mean():.1%} | {B.value[m].sum() / B.value.sum():.1%} | €{B.value[m].mean():.1f} | "
            f"{B.arts[m].mean():.2f} |")
    say("")
    # departments and product groups
    dcat = art.department_no.astype("category")
    dcode = dcat.cat.codes.values.astype(np.int64)
    dname = (art.department_name + " (" + art.index_group_name + ")").values
    names_d = {}
    for c, nm, no in zip(dcode, dname, art.department_no.values):
        names_d.setdefault(c, (nm, no))
    dup = pd.Series([v[0] for v in names_d.values()]).value_counts()
    names_d = {c: (nm if dup[nm] == 1 else f"{nm} #{no}") for c, (nm, no) in names_d.items()}
    nd = int(dcode.max()) + 1
    n1, n2, per = pairs(bid, dcode[ai], nd)
    multi = B.arts.values >= 2
    say("## Department pairs\n")
    say(f"Of the baskets with 2+ distinct articles, {np.mean(per[multi] >= 2):.0%} span two or more departments "
        f"(mean {per[multi].mean():.2f} departments).\n")
    lift_table(n1, n2, N, [names_d.get(i, str(i)) for i in range(nd)])
    gcat = art.product_group_name.astype("category")
    gcode = gcat.cat.codes.values.astype(np.int64)
    g1, g2, gper = pairs(bid, gcode[ai], len(gcat.cat.categories))
    say("## Product-group pairs\n")
    say(f"Of the baskets with 2+ distinct articles, {np.mean(gper[multi] >= 2):.0%} span two or more product groups.\n")
    lift_table(g1, g2, N, list(gcat.cat.categories), top=10, common=8)
    # first line
    first = np.full(len(aid), 1 << 20, np.int64)
    np.minimum.at(first, ai, tx.day.astype(np.int64))
    B["dept"] = dcode[B.first_ai.values]
    B["group"] = gcode[B.first_ai.values]
    B["age"] = B.day.values - first[B.first_ai.values]
    say("## Which first item goes with a larger basket\n")
    say("First line of the basket (file order, probably receipt order). By the first item's product group:\n")
    say("| first item's product group | baskets | 2+ articles | mean distinct articles | mean value |\n"
        "|---|---|---|---|---|")
    minb = max(100, 1e-4 * N)
    g = B.groupby("group").agg(n=("arts", "size"), multi=("arts", lambda v: (v >= 2).mean()),
                               arts=("arts", "mean"), value=("value", "mean"))
    g = g[g.n >= minb].sort_values("multi", ascending=False)
    for k, r in g.iterrows():
        say(f"| {gcat.cat.categories[k]} | {r.n:,.0f} | {r.multi:.0%} | {r.arts:.2f} | €{r.value:.1f} |")
    d = B.groupby("dept").agg(n=("arts", "size"), multi=("arts", lambda v: (v >= 2).mean()),
                              arts=("arts", "mean"), value=("value", "mean"))
    d = d[d.n >= max(minb, 300)].sort_values("arts", ascending=False)
    say(f"\nDepartments of the first item (≥ {max(minb, 300):,.0f} baskets; {len(d)} departments), largest and smallest "
        "baskets:\n")
    say("| first item's department | baskets | 2+ articles | mean distinct articles | mean value |\n|---|---|---|---|---|")
    for k, r in pd.concat([d.head(8), d.tail(6)]).iterrows():
        say(f"| {names_d.get(k, k)} | {r.n:,.0f} | {r.multi:.0%} | {r.arts:.2f} | €{r.value:.1f} |")
    say("\nBy the first item's price (quartiles), channel and age:\n")
    say("| first item | baskets | 2+ articles | mean distinct articles | mean value |\n|---|---|---|---|---|")
    q = np.quantile(B.first_price, [0.25, 0.5, 0.75])
    pb = np.digitize(B.first_price, q)
    rows = [(f"price quarter {i + 1} (€{lo:.0f}–{hi:.0f})", pb == i) for i, (lo, hi) in
            enumerate(zip(np.r_[B.first_price.min(), q], np.r_[q, B.first_price.max()]))]
    if x.data == "hm":
        rows += [("online basket", B.online.values), ("store basket", ~B.online.values)]
    late = (B.day.values >= cp.day("2019-01-01")) & (first[B.first_ai.values] >= cp.day("2018-11-15"))
    rows += [("new launch (first 4 weeks on sale)", late & (B.age.values < 28)),
             ("established (8+ weeks on sale)", (B.day.values >= cp.day("2019-01-01")) & (B.age.values >= 56))]
    for nm, m in rows:
        say(f"| {nm} | {m.sum():,} | {(B.arts.values[m] >= 2).mean():.0%} | {B.arts.values[m].mean():.2f} | "
            f"€{B.value.values[m].mean():.1f} |")
    # model: P(2+ distinct articles)
    H = history(B)
    pt = art.product_type_no.astype("category").cat.codes.values
    ig = art.index_group_no.astype("category").cat.codes.values
    dates = pd.to_datetime(cp.date(0)) + pd.to_timedelta(B.day.values, unit="D")
    Fi = np.column_stack([B.dept.values, pt[B.first_ai.values], B.group.values, ig[B.first_ai.values],
                          B.first_price.values, np.minimum(B.age.values, 400), B.online.values,
                          dates.day_of_week.values, dates.month.values]).astype(np.float32)
    fi_names = ["dept", "ptype", "group", "igroup", "price", "age", "online", "dow", "month"]
    Fc = H.astype(np.float32)
    fc_names = ["n_past", "past_arts", "past_multi", "past_value", "gap"]
    y = (B.arts.values >= 2).astype(np.float32)
    rng = np.random.default_rng(0)
    tr = np.nonzero((B.day.values >= cp.day("2019-03-01")) & (B.day.values <= cp.day("2019-12-31")))[0]
    te = np.nonzero(B.day.values >= cp.day("2020-01-01"))[0]
    tr = rng.choice(tr, min(len(tr), 600_000), replace=False)
    te = rng.choice(te, min(len(te), 600_000), replace=False)
    say("\n## Predicting a multi-item basket (time-respecting)\n")
    say(f"P(2+ distinct articles), LightGBM trained on {len(tr):,} baskets of 2019-03-01 .. 2019-12-31, tested on "
        f"{len(te):,} from 2020. Base rate in the test: {y[te].mean():.0%}.\n")
    say("| features | test ROC-AUC |\n|---|---|")
    for nm, F, names, cats in (("first item (department, type, price, age, channel, day)", Fi, fi_names,
                                ["dept", "ptype", "group", "igroup"]),
                               ("the customer's past baskets", Fc, fc_names, []),
                               ("both", np.column_stack([Fi, Fc]), fi_names + fc_names,
                                ["dept", "ptype", "group", "igroup"])):
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
                           feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=cp.NUM_THREADS,
                           seed=0, verbose=-1, deterministic=True, cat_smooth=20),
                      lgb.Dataset(F[tr], y[tr], feature_name=names, categorical_feature=cats), 250)
        say(f"| {nm} | {cp.roc_auc(y[te], m.predict(F[te])):.3f} |")
    np_ = H[:, 0]
    say(f"\nCustomers with no earlier basket: {np.mean(np_[te] == 0):.0%} of test baskets. Among customers with 3+ "
        f"earlier baskets, those whose past baskets averaged 2+ articles have 2+ articles now in "
        f"{np.mean(y[te][(np_[te] >= 3) & (H[te, 1] >= 2)]):.0%} of baskets, the others in "
        f"{np.mean(y[te][(np_[te] >= 3) & (H[te, 1] < 2)]):.0%}.\n")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
