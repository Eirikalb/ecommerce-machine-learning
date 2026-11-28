"""A simple buying simulation on top of predict_winners.py output: does the image model put stock where demand is?

Setting (per department and launch window, all 7 rolling windows):
  * Demand of an article = its units sold in weeks 2-8 (days 7..55 after first sale), the research target.
  * The buyer's total volume for the department equals its total demand (a perfect department-level plan), so the
    simulation measures only how stock is spread across the new articles, not how much is bought.
  * Before launch (W=0) the buyer places an initial buy of INITIAL (70%) of that volume. After 2 days of sales (W=2)
    a reorder of the remaining REORDER (30%) arrives in time for weeks 2-8.
  * Stock of an article = initial + reorder. Units sold = min(demand, stock).

Policies:
  equal         initial split equally over the department's launches; reorder split equally too (no information)
  naive         initial equal; reorder split equally over the top 10% by units sold in the first 2 days
  model_reorder initial equal; reorder split equally over the image model's predicted top 10% at W=2
  image_buy     initial in proportion to the W=0 prediction (attributes + text + photo); reorder equal
  model         initial in proportion to the W=0 prediction; reorder over the model's predicted top 10% at W=2
  naive_prop    initial equal; reorder in proportion to units sold in the first 2 days
  model_prop    initial in proportion to the W=0 prediction; reorder in proportion to the W=2 prediction

Measures (pooled over all departments and windows):
  unmet_win     demand above stock on true winners (department top 10%), as % of winners' demand
  over_lose     stock above demand on losers (department bottom half by demand), as % of total stock
  reorder_win   share of the reorder units that land on true winners
  sold          units sold / total demand (= / total stock, since they are equal)
Assumptions and limits: the demand proxy is observed sales, which were themselves capped by H&M's real stock (a sold-out
winner looks smaller than its demand); no sizes, no lead times, no markdowns; reorders arrive in time.

Usage: python buying_sim.py [predictions dir] [--initial 0.7]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
POLICIES = ["equal", "naive", "model_reorder", "image_buy", "model", "naive_prop", "model_prop"]


ALPHA = 1.0     # proportional policies allocate in proportion to (prediction or early units) ** ALPHA


def simulate(d, initial):
    """d: one department's launches (columns D, p0, p2top, naivetop, win, lose). Returns stock per policy."""
    n, T = len(d), d["D"].sum()
    b0, b1 = initial * T, (1 - initial) * T
    eq0 = np.full(n, b0 / n)
    w0 = d["p0"].clip(lower=0).values ** ALPHA
    img0 = b0 * w0 / w0.sum() if w0.sum() > 0 else eq0

    def top(mask):
        m = mask.values.astype(float)
        return b1 * m / m.sum()
    def prop(v):
        v = np.clip(np.asarray(v, dtype=float), 0, None) ** ALPHA
        return b1 * v / v.sum() if v.sum() > 0 else np.full(n, b1 / n)
    eq1 = np.full(n, b1 / n)
    return {"equal": (eq0, eq1), "naive": (eq0, top(d["naivetop"])), "model_reorder": (eq0, top(d["p2top"])),
            "image_buy": (img0, eq1), "model": (img0, top(d["p2top"])),
            "naive_prop": (eq0, prop(d["early_units"])), "model_prop": (img0, prop(d["p2"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir", nargs="?", default=os.path.join(HERE, "predictions"))
    ap.add_argument("--initial", type=float, default=0.7, help="share of the volume bought before launch")
    ap.add_argument("--reorder-w", type=int, default=2, help="days of sales before the reorder (needs _W<w>.csv)")
    ap.add_argument("--alpha", type=float, default=1.0, help="proportional policies use value ** alpha")
    a = ap.parse_args()
    global ALPHA
    ALPHA = a.alpha
    rows = []
    for f0 in sorted(glob.glob(os.path.join(a.pred_dir, "winners_*_W0.csv"))):
        win = os.path.basename(f0)[8:-7]
        d0 = pd.read_csv(f0, dtype={"article_id": str})
        d2 = pd.read_csv(f0.replace("_W0.csv", f"_W{a.reorder_w}.csv"), dtype={"article_id": str})
        d = d0[["article_id", "department_no", "actual_units", "is_winner", "actual_rank_in_dept", "n_in_dept",
                "pred_units"]].rename(columns={"actual_units": "D", "pred_units": "p0", "is_winner": "win"})
        d = d.merge(d2[["article_id", "pred_top10", "early_units", "pred_units"]]
                    .rename(columns={"pred_top10": "p2top", "pred_units": "p2"}),
                    on="article_id")
        d["lose"] = d["actual_rank_in_dept"] > d["n_in_dept"] / 2
        # naive top 10%: most units in the first 2 days; ties broken by the order of the file (department, model rank)
        k = np.maximum(1, (d["n_in_dept"] * 0.10).astype(int))
        d["naive_rank"] = d.groupby("department_no")["early_units"].rank(ascending=False, method="first")
        d["naivetop"] = d["naive_rank"] <= k
        for dep, g in d.groupby("department_no"):
            if g["D"].sum() <= 0:
                continue
            for pol, (s0, s1) in simulate(g, a.initial).items():
                S = s0 + s1
                D = g["D"].values
                rows.append({"window": win, "dept": dep, "policy": pol, "demand": D.sum(),
                             "win_demand": D[g["win"].values].sum(),
                             "unmet_win": np.maximum(D - S, 0)[g["win"].values].sum(),
                             "over_lose": np.maximum(S - D, 0)[g["lose"].values].sum(),
                             "reorder": s1.sum(), "reorder_win": s1[g["win"].values].sum(),
                             "sold": np.minimum(D, S).sum()})
    r = pd.DataFrame(rows)

    def summarise(x):
        return pd.Series({"unmet_win_%": 100 * x["unmet_win"].sum() / x["win_demand"].sum(),
                          "unmet_win_units": x["unmet_win"].sum(),
                          "over_lose_%": 100 * x["over_lose"].sum() / x["demand"].sum(),
                          "over_lose_units": x["over_lose"].sum(),
                          "reorder_on_winners_%": 100 * x["reorder_win"].sum() / x["reorder"].sum(),
                          "sold_%": 100 * x["sold"].sum() / x["demand"].sum()})
    tot = r.groupby("policy").apply(summarise).reindex(POLICIES)
    pw = r.groupby(["window", "policy"]).apply(summarise)
    out = os.path.join(HERE, ("buying_sim" if a.reorder_w == 2 else f"buying_sim_w{a.reorder_w}")
                       + ("" if a.alpha == 1.0 else f"_a{a.alpha:g}")
                       + ("" if a.initial == 0.7 else f"_i{a.initial:g}") + ".tsv")
    pw.reset_index().to_csv(out, sep="\t", index=False, float_format="%.2f")
    print(f"{r['window'].nunique()} windows, {r.groupby('window')['dept'].nunique().sum()} department-windows, "
          f"{r.loc[r['policy'] == 'equal', 'demand'].sum():,.0f} units of demand; initial buy {a.initial:.0%}, "
          f"reorder after {a.reorder_w} day(s) of sales")
    print(tot.round(1).to_string())
    pairs = [("naive", "equal"), ("model_reorder", "naive"), ("image_buy", "equal"), ("model", "equal"),
             ("model", "naive"), ("naive_prop", "equal"), ("model_prop", "equal"), ("model_prop", "naive_prop")]
    for pol, base in pairs:
        for _ in (0,):
            if pol == base:
                continue
            a_ = pw.xs(pol, level="policy"); b_ = pw.xs(base, level="policy")
            print(f"{pol} vs {base}: fewer unmet units on winners in {(a_['unmet_win_units'] < b_['unmet_win_units']).sum()}/7 windows, "
                  f"less overstock on losers in {(a_['over_lose_units'] < b_['over_lose_units']).sum()}/7, "
                  f"more sold in {(a_['sold_%'] > b_['sold_%']).sum()}/7")
    print("per window ->", out)


if __name__ == "__main__":
    main()
