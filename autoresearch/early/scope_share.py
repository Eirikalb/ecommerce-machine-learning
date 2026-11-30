"""E118: which share of a year's sales comes from launches bought the way the simulation assumes.

Usage: python scope_share.py <out markdown> <out csv (per sample)> <full H&M dir> <replica dir> [<replica dir> ...]
Article facts come from full H&M (the article's true first sale, so a replica's late first purchase does not make an
old article look new). An article first sold in the first 8 weeks of the log (before 2018-11-15) is treated as
pre-existing stock. Per sale, age = days since the article's first sale. For a year (calendar 2019, pre-lockdown;
and the last 52 weeks, Sep 2019 - Sep 2020) the year's sales value (sum of paid price) and units are split into:
  new, weeks 1-8      age 0-55 days
  new, weeks 2-8      age 7-55 days: the simulation's outcome window
  ... in sim scope    and in a department with enough launches to be scored (15+ per two-month window on a replica,
                      30+ on full H&M, as in the simulations), counted over the year's launches
  first season        age 0-181 days
  carry-over          age 182+ days or pre-existing
  never-out-of-stock  an article sold (on full H&M) in 40+ of the year's 52 weeks, whatever its age
Sales value stands in for gross margin (the log has no costs): with the same margin rate everywhere the shares are
equal; new full-price launches usually carry a higher rate than carry-over, so the new-launch value share is a floor.
Full H&M is read one row group at a time (memory).
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

OUT, CSV, HM = sys.argv[1:4]
REPS = sys.argv[4:]
YEARS = {"2019": ("2019-01-01", "2020-01-01"), "last 52 weeks": ("2019-09-23", "2020-09-21")}
T0 = pd.Timestamp("2018-09-01")
O = int(T0.value // 1000)
PRE_DAY = (pd.Timestamp("2018-11-15") - T0).days
BND = {y: ((pd.Timestamp(lo) - T0).days, (pd.Timestamp(hi) - T0).days) for y, (lo, hi) in YEARS.items()}
CATS = ["new, weeks 1-8", "new, weeks 2-8", "new, weeks 2-8, in sim scope", "first season (weeks 1-26)",
        "carry-over (26+ weeks or pre-existing)", "never-out-of-stock (sold 40+ of 52 weeks)"]
art = pd.read_parquet(os.path.join(os.path.expanduser(HM), "articles.parquet"),
                      columns=["article_id", "department_no", "department_name", "index_group_name"]).set_index("article_id")
DEPNAME = art.groupby("department_no")["department_name"].first()


def days(col):
    return pc.divide(pc.subtract(pc.cast(col, pa.int64()), O), 86_400_000_000).to_numpy()


# pass 1 over full H&M: each article's first sale, and the weeks it sold in each year
pf = pq.ParquetFile(os.path.join(os.path.expanduser(HM), "transactions.parquet"))
mins, wk = [], {y: [] for y in YEARS}
for i in range(pf.num_row_groups):
    rg = pf.read_row_group(i, columns=["t_dat", "article_id"])
    a, d = rg["article_id"].to_numpy(), days(rg["t_dat"])
    mins.append(pd.Series(d).groupby(a).min())
    for y, (l, h) in BND.items():
        m = (d >= l) & (d < h)
        wk[y].append(pd.DataFrame({"a": a[m], "w": (d[m] - l) // 7}).drop_duplicates())
FD = pd.concat(mins).groupby(level=0).min()
NOOS = {y: pd.concat(v).drop_duplicates().groupby("a").size() >= 40 for y, v in wk.items()}
del mins, wk


def chunk(a, d, p, y, scored_dep):
    l, h = BND[y]
    m = (d >= l) & (d < h)
    a, d, p = a[m], d[m], p[m]
    fd = FD.reindex(a).values
    age, pre = d - fd, fd < PRE_DAY
    dep = art["department_no"].reindex(a).values
    sc = pd.Series(dep).isin(scored_dep).values
    msk = [(~pre) & (age < 56), (~pre) & (age >= 7) & (age < 56)]
    msk += [msk[1] & sc, (~pre) & (age < 182), pre | (age >= 182), pd.Series(a).map(NOOS[y]).fillna(False).values]
    D = pd.DataFrame({"dep": dep, "ig": art["index_group_name"].reindex(a).values, "v": p, "u": 1.0})
    for c, mm in zip(CATS, msk):
        D[c + "|v"] = np.where(mm, p, 0.0)
        D[c + "|u"] = mm.astype(float)
    return D.groupby(["ig", "dep"], dropna=False).sum(numeric_only=True)


rows, grp_rows = [], []
for label, path, ming in [("full H&M", HM, 30)] + [(f"replica {j}", p, 15) for j, p in enumerate(REPS)]:
    if label == "full H&M":
        chunks = [pf.read_row_group(i, columns=["t_dat", "article_id", "price"]) for i in []]   # streamed below
        src = (pf.read_row_group(i, columns=["t_dat", "article_id", "price"]) for i in range(pf.num_row_groups))
    else:
        src = iter([pq.read_table(os.path.join(os.path.expanduser(path), "transactions.parquet"),
                                  columns=["t_dat", "article_id", "price"])])
    agg = {y: None for y in YEARS}
    rep_seen = []
    if label != "full H&M":
        t = next(src)
        src = iter([t])
        rep_seen = np.unique(t["article_id"].to_numpy())
    scored = {}
    for y, (l, h) in BND.items():   # departments with ming+ launches per two-month window among the year's launches
        pool = FD[(FD >= l) & (FD < h)].index
        if label != "full H&M":
            pool = pool[pool.isin(rep_seen)]
        cnt = pd.Series(art["department_no"].reindex(pool).values).value_counts() / 6.0
        scored[y] = set(cnt[cnt >= ming].index)
    for rg in src:
        a, d, p = rg["article_id"].to_numpy(), days(rg["t_dat"]), rg["price"].to_numpy().astype(float)
        for y in YEARS:
            g = chunk(a, d, p, y, scored[y])
            agg[y] = g if agg[y] is None else agg[y].add(g, fill_value=0)
    for y in YEARS:
        A = agg[y]
        tv, tu = A["v"].sum(), A["u"].sum()
        for c in CATS:
            rows.append({"data": label, "year": y, "category": c, "value_share": A[c + "|v"].sum() / tv,
                         "unit_share": A[c + "|u"].sum() / tu})
        for lvl, key in (("index group", "ig"), ("department", "dep")):
            B = A.groupby(level=key).sum()
            for nm, r in B.iterrows():
                grp_rows.append({"data": label, "year": y, "level": lvl,
                                 "name": DEPNAME.get(nm, str(nm)) if lvl == "department" else nm,
                                 "value_share_of_total": r["v"] / tv,
                                 **{c: r[c + "|v"] / r["v"] if r["v"] else np.nan for c in CATS}})
R = pd.DataFrame(rows)
G = pd.DataFrame(grp_rows)
R.to_csv(CSV, index=False)
G.to_csv(CSV.replace(".csv", "_groups.csv"), index=False)
lines = ["# E118: share of a year's sales from launches bought the way the simulation assumes", "",
         "Sales value (sum of paid price) stands in for gross margin; age from the article's first sale on full H&M; "
         "articles first sold before 2018-11-15 count as pre-existing. Replica: online purchases of 2% of customers, "
         f"{len(REPS)} samples (mean, min-max). Per-department shares: `{os.path.basename(CSV).replace('.csv', '_groups.csv')}`.",
         ""]
for y in YEARS:
    lines += [f"## {y}", "", "| category | full H&M, value | full H&M, units | replica, value | replica, units |",
              "|---|---|---|---|---|"]
    for c in CATS:
        f = R[(R["data"] == "full H&M") & (R["year"] == y) & (R["category"] == c)].iloc[0]
        r = R[(R["data"] != "full H&M") & (R["year"] == y) & (R["category"] == c)]
        lines.append(f"| {c} | {100 * f['value_share']:.1f}% | {100 * f['unit_share']:.1f}% | "
                     f"{100 * r['value_share'].mean():.1f}% ({100 * r['value_share'].min():.1f}-"
                     f"{100 * r['value_share'].max():.1f}) | {100 * r['unit_share'].mean():.1f}% |")
    lines += ["", f"By index group ({y}; share of the group's own sales value; replica = mean of samples):", "",
              "| index group | data | share of all sales | " + " | ".join(CATS) + " |", "|---|---|---|" + "---|" * len(CATS)]
    H = G[(G["year"] == y) & (G["level"] == "index group")].copy()
    H["src"] = np.where(H["data"] == "full H&M", "full H&M", "replica")
    for (nm, s), g in H.groupby(["name", "src"]):
        lines.append(f"| {nm} | {s} | {100 * g['value_share_of_total'].mean():.1f}% | " +
                     " | ".join(f"{100 * g[c].mean():.0f}%" for c in CATS) + " |")
    lines.append("")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
