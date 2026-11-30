"""Where does the model work? Pooled over the 7 windows' predict_winners.py outputs (W=0 and W=2 CSVs).

For each index group and each garment group with enough winners: winners caught (share of the true department top 10%
that is in the predicted top 10%) before launch (W=0), after 2 days (W=2), and for the naive sort by day 1-2 units;
plus the share of the W=0 shortlist (predicted top 10%) that sold in the top half of its department.
Random = 10% winners caught, 50% top half. Departments are the unit of ranking, as in the evaluation; a group's numbers
pool the articles of that group across departments and windows.

Usage: python where_it_works.py [predictions dir] [--min-winners 40] [--log-file path]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir", nargs="?", default=os.path.join(HERE, "predictions"))
    ap.add_argument("--min-winners", type=int, default=40)
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
    rows = []
    for f0 in sorted(glob.glob(os.path.join(a.pred_dir, "winners_*_W0.csv"))):
        d0 = pd.read_csv(f0, dtype={"article_id": str})
        d2 = pd.read_csv(f0.replace("_W0.csv", "_W2.csv"), dtype={"article_id": str})
        d = d0[["article_id", "department_no", "is_winner", "actual_rank_in_dept", "n_in_dept", "pred_top10"]].merge(
            d2[["article_id", "pred_top10", "early_units"]].rename(columns={"pred_top10": "top2"}), on="article_id")
        d = d.rename(columns={"pred_top10": "top0"})
        k = np.maximum(1, (d["n_in_dept"] * 0.10).astype(int))
        rs = np.random.RandomState(0)                    # naive sort: ties in day 1-2 units broken at random
        d["_tie"] = rs.rand(len(d))
        d["naive_rank"] = d.sort_values(["early_units", "_tie"], ascending=False).groupby("department_no").cumcount() + 1
        d["topn"] = d["naive_rank"] <= k
        d["top_half"] = d["actual_rank_in_dept"] <= d["n_in_dept"] / 2
        d["window"] = os.path.basename(f0)[8:18]
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    art = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"),
                          columns=["article_id", "index_group_name", "garment_group_name"])
    art["article_id"] = art["article_id"].astype(str).str.zfill(10)
    D = D.merge(art, on="article_id", how="left")

    def table(by):
        g = D.groupby(by)
        t = pd.DataFrame({
            "launches": g.size(), "winners": g["is_winner"].sum(),
            "W0": g.apply(lambda x: (x["top0"] & x["is_winner"]).sum() / max(x["is_winner"].sum(), 1)),
            "W2": g.apply(lambda x: (x["top2"] & x["is_winner"]).sum() / max(x["is_winner"].sum(), 1)),
            "naive W2": g.apply(lambda x: (x["topn"] & x["is_winner"]).sum() / max(x["is_winner"].sum(), 1)),
            "W0 top half": g.apply(lambda x: x.loc[x["top0"], "top_half"].mean())})
        return t[t["winners"] >= a.min_winners].sort_values("winners", ascending=False)

    tot = table(lambda _: "all")
    say(f"{D['window'].nunique()} windows, {len(D)} launches, {int(D['is_winner'].sum())} winners")
    for name, by in (("All", lambda _: "all"), ("Index group", "index_group_name"), ("Garment group", "garment_group_name")):
        t = table(by) if name != "All" else tot
        say(f"\n{name} (winners caught before launch / after 2 days / naive after 2 days; share of the W=0 shortlist that "
            f"sold in the top half)")
        say("| | launches | winners | W=0 | W=2 | naive W=2 | W=0 shortlist in top half |")
        say("|---|---|---|---|---|---|---|")
        for i, r in t.iterrows():
            say(f"| {i} | {int(r['launches'])} | {int(r['winners'])} | {r['W0']:.2f} | {r['W2']:.2f} | "
                f"{r['naive W2']:.2f} | {r['W0 top half']:.2f} |")
    if out:
        out.close()


if __name__ == "__main__":
    main()
