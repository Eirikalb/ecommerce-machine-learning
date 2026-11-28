"""E10u leakage check: is the launch-day price a clean stand-in for the list price a buyer sets before launch?

The pre-launch model (E10u) uses price_vs_dept from the article's day-0 transactions. Every article sells on its day 0
(launch = first sale), so the feature always exists, but the day-0 mean price could carry demand information through
the day-0 channel mix or launch-day discounts. This compares it with the article's own median price on days 1-13, and
relates both, and their ratio, to the department-relative weeks 2-8 outcome (log1p units, age 7..55).

Usage: python diag_price0.py [--log-file path]
"""
import argparse
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

C = os.path.expanduser("~/.cache/hm")


def spear(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return pd.Series(a[m]).rank().corr(pd.Series(b[m]).rank())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
    t = pq.read_table(os.path.join(C, "transactions.parquet"), columns=["t_dat", "article_id", "price",
                                                                         "sales_channel_id"])
    day = ((t.column("t_dat").to_numpy() - t.column("t_dat").to_numpy().min()) // np.timedelta64(1, "D")).astype(np.int16)
    df = pd.DataFrame({"a": t.column("article_id").to_numpy(), "d": day, "p": t.column("price").to_numpy(),
                       "on": (t.column("sales_channel_id").to_numpy() == 2)})
    del t, day
    fd = df.groupby("a")["d"].min()
    df["age"] = (df["d"] - df["a"].map(fd).values).astype(np.int16)
    last = int(df["d"].max())
    keep = fd[(fd >= 56) & (fd + 56 <= last)].index          # launches after the censor period with a full outcome
    df = df[df["a"].isin(keep)]
    g0 = df[df["age"] == 0].groupby("a")
    # channel-normalised day-0 price (as early_train's price0_cn): per channel mean / dept x channel median, averaged
    art0 = pd.read_parquet(os.path.join(C, "articles.parquet"), columns=["article_id", "department_no"]).set_index(
        "article_id")["department_no"]
    pc = df[df["age"] == 0].groupby(["a", "on"])["p"].mean().rename("p").reset_index()
    pc["dept"] = art0.reindex(pc["a"].values).values
    pc["r"] = pc["p"] / pc.groupby(["dept", "on"])["p"].transform("median")
    p0_cn = pc.groupby("a")["r"].mean()
    p0 = g0["p"].mean()
    p0_max = g0["p"].max()
    on0 = g0["on"].mean()
    n0 = g0.size()
    later = df[(df["age"] >= 1) & (df["age"] <= 13)].groupby("a")["p"].median()
    y = df[(df["age"] >= 7) & (df["age"] <= 55)].groupby("a").size()
    del df
    art = pd.read_parquet(os.path.join(C, "articles.parquet"), columns=["article_id", "department_no"]).set_index(
        "article_id")["department_no"]
    D = pd.DataFrame({"p0": p0, "p0_max": p0_max, "later": later, "on0": on0, "n0": n0, "p0_cn": p0_cn}).reindex(keep)
    D["y"] = y.reindex(keep).fillna(0).values
    D["dept"] = art.reindex(keep).values
    ly = np.log1p(D["y"])
    D["rel"] = ly - ly.groupby(D["dept"]).transform("mean")
    for c in ("p0", "p0_max", "later"):
        D[c + "_vs_dept"] = D[c] / D.groupby("dept")[c].transform("median")
    D["ratio"] = D["p0"] / D["later"]
    has = D["later"].notna()
    say(f"{len(D)} launches with a full 8-week outcome; {has.mean():.3f} also sold on days 1-13")
    r = D.loc[has, "ratio"]
    say(f"day-0 mean price / days 1-13 median price: median {r.median():.4f}; |ratio - 1| < 1% for {(abs(r - 1) < 0.01).mean():.3f}, "
        f"< 5% for {(abs(r - 1) < 0.05).mean():.3f}")
    say("Spearman with the dept-relative weeks 2-8 outcome (launches that also sold on days 1-13):")
    x = D[has]
    for c in ("p0_vs_dept", "p0_max_vs_dept", "p0_cn", "later_vs_dept", "ratio", "on0", "n0"):
        say(f"  {c:16s} {spear(x[c].values, x['rel'].values):+.3f}")
    # does the day-0 price add anything beyond the later (list) price? rank-residualise rel on later_vs_dept
    xr = x["later_vs_dept"].rank(pct=True).values
    b = np.polyfit(xr, x["rel"].values, 3)
    res = x["rel"].values - np.polyval(b, xr)
    say(f"  ratio vs outcome beyond the later price: {spear(x['ratio'].values, res):+.3f}")
    say(f"  p0_vs_dept vs outcome beyond the later price: {spear(x['p0_vs_dept'].values, res):+.3f}")
    say(f"  p0_cn vs outcome beyond the later price: {spear(x['p0_cn'].values, res):+.3f}")
    say(f"  Spearman(p0_cn, on0) {spear(x['p0_cn'].values, x['on0'].values):+.3f}, "
        f"Spearman(p0_vs_dept, on0) {spear(x['p0_vs_dept'].values, x['on0'].values):+.3f}")
    say(f"All launches: Spearman(p0_vs_dept, rel) {spear(D['p0_vs_dept'].values, D['rel'].values):+.3f}; "
        f"launches with no sale on days 1-13: {(~has).sum()} (their rel mean {D.loc[~has, 'rel'].mean():+.2f})")
    if out:
        out.close()


if __name__ == "__main__":
    main()
