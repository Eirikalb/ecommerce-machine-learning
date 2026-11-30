"""Build the markdown tables for GALLERY.md from predict_winners.py output, and copy the shown photos.

Usage: python gallery_build.py <W0 csv> <W2 csv> <out md fragment> [n_depts] [top_n]
Picks the n_depts largest departments of the window (by launches), shows the top_n predicted articles at W=0 and
at W=2 with photo, predicted rank, true rank and winner flag. Photos are copied to autoresearch/early/gallery/.
Also prints, per department, the W=0 confident misses (predicted top 10%, true bottom half) for the write-up.
"""
import os
import shutil
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GAL = os.path.join(HERE, "gallery")


def main():
    f0, f2, out = sys.argv[1], sys.argv[2], sys.argv[3]
    nd = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    top = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    d0 = pd.read_csv(f0, dtype={"article_id": str})
    d2 = pd.read_csv(f2, dtype={"article_id": str})
    os.makedirs(GAL, exist_ok=True)
    # departments with the most units sold in weeks 2-8 (where the money is), not the most launches
    size = d0.groupby(["department_no", "department_name"])["actual_units"].sum().sort_values(ascending=False)
    md = []
    # summary over every scored department: share of winners and mean true percentile among the predicted top 10%
    summ = ["| | Winners in predicted top 10% | Top-half share of predicted top 10% | Units vs perfect pick |", "|---|---|---|---|"]
    for W, d in ((0, d0), (2, d2)):
        p = d[d["pred_top10"]]
        pct = p["actual_rank_in_dept"] / p["n_in_dept"]
        su = d.groupby("department_no").apply(lambda x: x.loc[x["pred_top10"], "actual_units"].sum()).sum()
        sb = d.groupby("department_no").apply(lambda x: x.loc[x["is_winner"], "actual_units"].sum()).sum()
        summ.append(f"| W={W} model | {p['is_winner'].mean():.0%} (random 10%) | {(pct <= 0.5).mean():.0%} (random 50%) |"
                    f" {su / sb:.0%} |")
    md += ["#### All departments in the window", ""] + summ + [""]
    for (dno, dname), units in size.head(nd).items():
        n = int((d0["department_no"] == dno).sum())
        nw = int(d0.loc[d0["department_no"] == dno, "is_winner"].sum())
        md.append(f"### {dname} ({n} launches, {nw} winners, {units:,} units in weeks 2-8)\n")
        for W, d in ((0, d0), (2, d2)):
            x = d[d["department_no"] == dno].sort_values("rank_in_dept").head(top)
            hit = int(x["is_winner"].sum())
            half = int((x["actual_rank_in_dept"] <= n / 2).sum())
            lab = "Before launch (W=0: attributes, text, photo)" if W == 0 else "After 2 days of sales (W=2)"
            md.append(f"**{lab}: {hit} of the top {top} are true winners (random: {top * nw / n:.1f}); "
                      f"{half} of {top} sold in the top half.**\n")
            md.append("| " + " | ".join(f"![{a}](gallery/{a}.jpg)" for a in x["article_id"]) + " |")
            md.append("|" + "---|" * len(x))
            md.append("| " + " | ".join(f"#{r} {('**WIN**' if w else '')}" for r, w in zip(x["rank_in_dept"], x["is_winner"])) + " |")
            md.append("| " + " | ".join(str(p)[:22] for p in x["prod_name"]) + " |")
            md.append("| " + " | ".join(f"pred {p:.0f} / actual {u} (#{ar})" + (f", day1-2 {e}" if W else "")
                                        for p, u, ar, e in zip(x["pred_units"], x["actual_units"],
                                                               x["actual_rank_in_dept"], x["early_units"])) + " |")
            md.append("")
            for a, src in zip(x["article_id"], x["image"]):
                if isinstance(src, str) and src and not os.path.exists(os.path.join(GAL, a + ".jpg")):
                    shutil.copy(src, os.path.join(GAL, a + ".jpg"))
        z = d0[(d0["department_no"] == dno)]
        miss = z[z["pred_top10"] & (z["actual_rank_in_dept"] > z["n_in_dept"] / 2)]
        caught = z[z["pred_top10"] & z["is_winner"]]
        print(f"{dname}: W0 top10% hits {len(caught)}: {list(caught['article_id'])} {list(caught['prod_name'])}")
        print(f"{dname}: W0 confident misses {len(miss)}: {list(miss['article_id'])} {list(miss['prod_name'])}")
    open(out, "w").write("\n".join(md) + "\n")
    print("wrote", out, "photos in", GAL)


if __name__ == "__main__":
    main()
