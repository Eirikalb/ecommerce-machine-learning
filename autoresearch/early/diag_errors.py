"""Error analysis, step 2: where does the model lose winner units? Reads diag_dump.py outputs for windows 0..6.

Usage: python diag_errors.py <dump dir> <out markdown path>
units_captured per segment = sum over (window, department) of future units in the predicted top 10% / units in
the true top 10%, segment = the department's attribute (index group) or the article's (season, sibling history).
"""
import os
import sys

import numpy as np
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
A = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"),
                    columns=["department_no", "department_name", "index_group_name", "product_type_no",
                             "product_type_name"])
DN = A.drop_duplicates("department_no").set_index("department_no")
PT = A.drop_duplicates("product_type_no").set_index("product_type_no")["product_type_name"]
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
          9: "SON", 10: "SON", 11: "SON"}

rows = []
for wi in range(7):
    z = np.load(os.path.join(D, f"win{wi}.npz"), allow_pickle=True)
    df = pd.DataFrame({k: z[k] for k in ("ids", "y", "grp", "dept", "product_type", "launch_month", "has_sib",
                                         "p1", "p2", "p3", "naive1", "naive2", "naive3")})
    df = df[z["scored"]].copy()
    df["win"] = wi
    for g, idx in df.groupby("grp").groups.items():
        sub = df.loc[idx]
        k = max(1, int(len(sub) * 0.1))
        true_top = sub["y"].sort_values(ascending=False).index[:k]
        df.loc[idx, "winner"] = sub.index.isin(true_top)
        for W in (1, 2, 3):
            for src in ("p", "naive"):
                top = sub[f"{src}{W}"].sort_values(ascending=False, kind="stable").index[:k]
                df.loc[idx, f"top_{src}{W}"] = sub.index.isin(top)
    rows.append(df)
df = pd.concat(rows, ignore_index=True)
df["winner"] = df["winner"].astype(bool)
for c in [c for c in df.columns if c.startswith("top_")]:
    df[c] = df[c].astype(bool)
df["season"] = df["launch_month"].map(SEASON)
df["dept_name"] = df["dept"].map(DN["department_name"])
df["index_group"] = df["dept"].map(DN["index_group_name"])
df["ptype"] = df["product_type"].map(PT)
df["covid"] = np.where(df["win"] >= 4, "COVID (Feb-Jul 2020)", "pre-COVID")


def seg(by, min_win=0):
    out = []
    for key, s in df.groupby(by):
        den = s.loc[s["winner"], "y"].sum()
        if s["winner"].sum() < min_win or den == 0:
            continue
        r = {"segment": key, "articles": len(s), "winners": int(s["winner"].sum()), "winner_units": int(den)}
        for W in (1, 2, 3):
            r[f"model_uc_W{W}"] = s.loc[s[f"top_p{W}"], "y"].sum() / den
            r[f"naive_uc_W{W}"] = s.loc[s[f"top_naive{W}"], "y"].sum() / den
            r[f"model_wc_W{W}"] = (s["winner"] & s[f"top_p{W}"]).sum() / s["winner"].sum()
            r[f"naive_wc_W{W}"] = (s["winner"] & s[f"top_naive{W}"]).sum() / s["winner"].sum()
        r["lost_units_W3"] = int(den - s.loc[s["top_p3"], "y"].sum())
        out.append(r)
    t = pd.DataFrame(out)
    t["lost_share_W3"] = t["lost_units_W3"] / t["lost_units_W3"].sum()
    return t


def md(t, cols, n=None, sort=None):
    t = t.sort_values(sort, ascending=False) if sort else t
    t = t.head(n) if n else t
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


C = ["segment", "winners", "winner_units", "model_uc_W1", "naive_uc_W1", "model_uc_W3", "naive_uc_W3", "model_wc_W3",
     "lost_share_W3"]
parts = ["# Error analysis, 7 rolling windows (model at the current commit, seed 0)", ""]
df["all"] = "all (pooled over windows)"
H = ["segment"] + [f"{a}_{m}_W{W}" for m in ("wc", "uc") for W in (1, 2, 3) for a in ("model", "naive")]
parts += ["## Headline", md(seg("all"), H), ""]
pw = seg("win")
parts += ["## Per window", md(pw, H), "",
          "Mean over windows: " + ", ".join(f"{c} {pw[c].mean():.3f}" for c in H[1:]), ""]
parts += ["## By index group", md(seg("index_group"), C, sort="winner_units"), ""]
parts += ["## By launch season", md(seg("season"), C), ""]
parts += ["## By season x period", md(seg(["covid", "season"]), C), ""]
parts += ["## Earlier colours known (has_sib)", md(seg("has_sib"), C), ""]
dt = seg("dept_name", min_win=20)
parts += ["## Departments losing the most winner units (W=3; >= 20 winners over 7 windows)",
          md(dt, C, n=15, sort="lost_units_W3"), ""]
dt["gap_W3"] = dt["model_uc_W3"] - dt["naive_uc_W3"]
parts += ["## Departments where the model beats naive least (W=3)", md(dt, C + ["gap_W3"], n=10, sort=None) if False
          else md(dt.sort_values("gap_W3").head(10), C + ["gap_W3"]), ""]
pt = seg("ptype", min_win=30)
parts += ["## Product types losing the most winner units (W=3)", md(pt, C, n=12, sort="lost_units_W3"), ""]
# profile of missed vs caught winners at W=3
w = df[df["winner"]]
prof = w.groupby(w["top_p3"]).agg(n=("y", "size"), median_y=("y", "median"), median_naive3=("naive3", "median"),
                                  zero_day3=("naive3", lambda v: float((v == 0).mean())),
                                  has_sib=("has_sib", "mean"))
prof.index = prof.index.map({True: "caught", False: "missed"})
prof = prof.reset_index().rename(columns={"top_p3": "segment"})
parts += ["## Missed vs caught winners (W=3)", md(prof, list(prof.columns)), ""]
nw = df[~df["winner"] & df["top_p3"]]
parts += [f"False positives at W=3: {len(nw)}; median early units {nw['naive3'].median():.0f}, median future units "
          f"{nw['y'].median():.0f}, has_sib {nw['has_sib'].mean():.3f}", ""]
open(OUT, "w").write("\n".join(parts))
print("\n".join(parts))
