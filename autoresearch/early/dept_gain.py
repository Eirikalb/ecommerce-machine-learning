"""E124: where the margin gain sits at Villoid size - by department, product group, price band and department size.

Usage: python dept_gain.py <out markdown> <out csv> <plan dir>:<data dir> [...]
Set-up A (department totals right for both rules), each launch's own weekly sales, 7 windows, flat valuation (price 1,
cost 0.40, outlet 0.20), each rule at its best share (both 90% with 2-week reorders, both 100% with 4-week). Per
product: margin under the model rule minus margin under the counting rule. Summed per department over the windows,
per sample: the gain in margin units, its share of the sample's total gain ("kroner share"), and the gain in points
of the department's own best possible margin (0.6 x its demand). Ranges = min-max over samples. Aggregates only.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

OUT, CSV = sys.argv[1:3]
PAIRS = [a.split(":") for a in sys.argv[3:] if ":" in a]
SETS = [("2 weeks", 0.9, 3), ("4 weeks", 1.0, 5)]


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def margin_vec(Dw, I, R, arrive):
    rem, sold = I.copy(), np.zeros(len(I))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, Dw[:, wk - 1])
        sold += x
        rem -= x
    return sold + 0.2 * rem - 0.4 * (I + R)


rows = []
for si, (D, DATA) in enumerate(PAIRS):
    DATA = os.path.expanduser(DATA)
    art = pd.read_parquet(os.path.join(DATA, "articles.parquet"),
                          columns=["article_id", "product_group_name", "department_name", "index_group_name"]
                          ).set_index("article_id")
    tx = pd.read_parquet(os.path.join(DATA, "transactions.parquet"), columns=["t_dat", "article_id", "price"])
    tx["day"] = (pd.to_datetime(tx["t_dat"]) - pd.to_datetime(tx["t_dat"]).min()).dt.days
    fd = tx.groupby("article_id")["day"].min()
    tx["aw"] = (tx["day"] - tx["article_id"].map(fd)) // 7
    wkc = (tx[(tx["aw"] >= 1) & (tx["aw"] <= 7)].groupby(["article_id", "aw"]).size().unstack(fill_value=0)
           .reindex(columns=range(1, 8), fill_value=0))
    p3d = tx[tx["day"] < tx["article_id"].map(fd) + 3].groupby("article_id")["price"].mean()
    for w in range(7):
        f = os.path.join(D, f"plan{w}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        sc = z["scored"]
        ids, y, grp = z["ids"][sc], z["y"][sc].astype(float), z["grp"][sc]
        p0, p2, n2 = z["p0"][sc], z["p2"][sc], z["naive2"][sc].astype(float)
        Yw = wkc.reindex(ids).fillna(0).values.astype(float)
        tot = Yw.sum(1)
        Dw = np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / 7)
        G = [np.asarray(ix) for ix in pd.Series(np.arange(len(y))).groupby(grp).groups.values()]
        size = np.zeros(len(y))
        for ix in G:
            size[ix] = len(ix)
        band = pd.Series(p3d.reindex(ids).values).groupby(grp).rank(pct=True).fillna(0.5).values
        band = np.minimum((band * 5).astype(int), 4)
        for lab, fv, arr in SETS:
            gain = np.zeros(len(y))
            for ix in G:
                V = y[ix].sum()
                In, Rn = split(fv * V, np.ones(len(ix))), split((1 - fv) * V, n2[ix])
                Im = split(fv * V, np.expm1(p0[ix]))
                sh = np.maximum(poisson.ppf(0.6, np.maximum(split(V, np.exp(p2[ix])), 1e-6)) - Im, 0)
                Rm = split((1 - fv) * V, sh if sh.sum() > 0 else np.exp(p2[ix]))
                gain[ix] = margin_vec(Dw[ix], Im, Rm, arr) - margin_vec(Dw[ix], In, Rn, arr)
            rows.append(pd.DataFrame({"sample": si, "window": w, "lead": lab, "dept": art["department_name"].reindex(ids).values,
                                      "ig": art["index_group_name"].reindex(ids).values,
                                      "pg": art["product_group_name"].reindex(ids).values, "band": band + 1,
                                      "size": size, "gain": gain, "max": 0.6 * y}))
T = pd.concat(rows, ignore_index=True)
T["sizeb"] = pd.cut(T["size"], [14, 29, 59, 10_000], labels=["15-29 launches", "30-59", "60+"])
T.to_csv(CSV, index=False)


def table(key, lead, top=None):
    g = T[T["lead"] == lead].groupby([key, "sample"], observed=True)[["gain", "max"]].sum().reset_index()
    tot = g.groupby("sample")["gain"].transform("sum")
    totm = g.groupby("sample")["max"].transform("sum")
    g["share"], g["dshare"], g["pts"] = 100 * g["gain"] / tot, 100 * g["max"] / totm, 100 * g["gain"] / g["max"]
    a = g.groupby(key, observed=True).agg(share=("share", "mean"), smin=("share", "min"), smax=("share", "max"),
                                          dshare=("dshare", "mean"), pts=("pts", "mean"), pmin=("pts", "min"),
                                          pmax=("pts", "max")).sort_values("share", ascending=False)
    a = a[a["dshare"] >= 0.2] if key != "dept" else a   # groups under 0.2% of demand: too small to show
    return a if top is None else a.head(top)


lines = [f"# E124: where the gain sits (Villoid replica, {len(PAIRS)} samples x 7 windows, own weekly sales, flat)", ""]
for lead in ("4 weeks", "2 weeks"):
    d = table("dept", lead)
    n = len(d)
    k = max(1, int(round(0.2 * n)))
    cum = d["share"].cumsum()
    lines += [f"## {lead} ({'100%' if lead == '4 weeks' else '90%'} pre-buy)", "",
              f"{n} departments. The top 5 carry **{cum.iloc[4]:.0f}%** of the gain on {d['dshare'].head(5).sum():.0f}% "
              f"of the demand; the top 20% ({k}) carry **{cum.iloc[k - 1]:.0f}%** on {d['dshare'].head(k).sum():.0f}% of "
              f"the demand; the top half {cum.iloc[n // 2 - 1]:.0f}%. {int((d['pts'] < 0).sum())} departments lose on "
              f"average ({d.loc[d['pts'] < 0, 'share'].sum():.1f}% of the gain, {d.loc[d['pts'] < 0, 'dshare'].sum():.0f}% "
              "of the demand), which is why cumulative shares can pass 100%.", "",
              "Top 15 departments by share of the gain:", "",
              "| department | share of gain | share of demand | gain, points of own max |", "|---|---|---|---|"]
    for nm, r in d.head(15).iterrows():
        lines.append(f"| {nm} | {r['share']:.1f}% ({r['smin']:.1f}-{r['smax']:.1f}) | {r['dshare']:.1f}% | "
                     f"{r['pts']:+.1f} ({r['pmin']:+.1f} to {r['pmax']:+.1f}) |")
    for key, title in (("sizeb", "department size (launches per window)"), ("pg", "product group"),
                       ("band", "price band within department (1 = cheapest fifth)"), ("ig", "index group")):
        a = table(key, lead)
        if key == "band":
            a = a.sort_index()
        lines += ["", f"By {title}:", "", "| group | share of gain | share of demand | gain, points |", "|---|---|---|---|"]
        for nm, r in a.iterrows():
            lines.append(f"| {nm} | {r['share']:.1f}% ({r['smin']:.1f}-{r['smax']:.1f}) | {r['dshare']:.1f}% | "
                         f"{r['pts']:+.1f} ({r['pmin']:+.1f} to {r['pmax']:+.1f}) |")
    lines.append("")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
