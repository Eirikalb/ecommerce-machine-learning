"""E108: does the E47 stock gain depend on spreading weeks 2-8 demand evenly?

Usage: python shape_sim.py <out markdown> <plan dir>:<data dir> [<plan dir>:<data dir> ...]
Same stock rules as plan_sim.py / value_sim.py (naive: even pre-buy share f + reorder by 2-day units; model: pre-buy
share f by the W=0 forecast + Poisson reorder at CR 0.6 for the rest of the department's true total), reorders
decided at day 2 and arriving after L weeks. Three demand shapes over the 7 season weeks (life weeks 2-8):
  even      - y / 7 a week (what every earlier money figure assumed);
  dept      - y times the department's pooled weekly profile in that window (systematic decay, no launch noise);
  own       - each launch's own weekly sales on the replica (decay plus week-to-week noise).
Valuation flat (price 1, cost 0.40, outlet 0.20) or the churn lookup (value_sim.py). Pre-buy shares searched:
0.5-1.0 for both rules, the best chosen on the mean over samples. Ranges: min-max of per-sample 7-window means.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

OUT = sys.argv[1]
ARROW = "--arrow" in sys.argv   # E109: read only the plan dumps' launches, row group by row group (full H&M)
W0 = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--w0=")), "p0")   # e.g. v_both on old H&M dumps
CSV = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None   # E115: per-sample levels
MING = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--min-group=")), 0)   # E114: e.g. 30
PAIRS = [a.split(":") for a in sys.argv[2:] if ":" in a and not a.startswith("--")]


def load_tx(DATA, D):
    if not ARROW:
        return pd.read_parquet(os.path.join(DATA, "transactions.parquet"), columns=["t_dat", "article_id", "price"])
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    need = np.unique(np.concatenate([np.load(os.path.join(D, f"plan{w}.npz"), allow_pickle=True)["ids"]
                                     for w in range(7) if os.path.exists(os.path.join(D, f"plan{w}.npz"))]))
    pf = pq.ParquetFile(os.path.join(DATA, "transactions.parquet"))
    parts = []
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=["t_dat", "article_id", "price"])
        a = rg["article_id"].to_numpy()
        m = np.isin(a, need)
        parts.append(pd.DataFrame({"t_dat": rg["t_dat"].to_numpy()[m], "article_id": a[m],
                                   "price": rg["price"].to_numpy()[m]}))
    return pd.concat(parts, ignore_index=True)
HERE = os.path.dirname(os.path.abspath(__file__))
LK = pd.read_csv(os.path.join(HERE, "product_value_per_unit.csv"))
BANDS = ["lowest fifth", "second", "middle", "fourth", "highest fifth"]
m_med, s_med = LK["margin_per_unit"].median(), LK["new_customer_share_of_unit_margin"].median()
LKi = LK.set_index(["product_group", "price_band"])
FN = FM = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)   # E106: naive grid widened from 0.8-1.0 (best was at its edge)


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def stock(rule, f, y, G, p0, p2, n2):
    I, R = np.zeros(len(y)), np.zeros(len(y))
    for ix in G:
        V = y[ix].sum()
        if rule == "naive":
            I[ix], R[ix] = split(f * V, np.ones(len(ix))), split((1 - f) * V, n2[ix])
        else:
            I[ix] = split(f * V, np.expm1(p0[ix]))
            sh = np.maximum(poisson.ppf(0.6, np.maximum(split(V, np.exp(p2[ix])), 1e-6)) - I[ix], 0)
            R[ix] = split((1 - f) * V, sh if sh.sum() > 0 else np.exp(p2[ix]))
    return I, R


SA = "--shape-aware" in sys.argv   # E110


def stock_sa(f, y, G, p0, p2, prof, arrive, cr=0.6):
    """E110: a reorder only serves the demand after it lands. pre = share of weeks 2-8 demand before arrival, from
    launches whose weeks 2-8 ended before this window opened (point in time). Stock left at arrival = pre-buy minus
    the forecast pre-arrival demand; the reorder budget is split by the Poisson (CR 0.6) shortfall of the forecast
    post-arrival demand below that."""
    pre = prof[:arrive - 1].sum()
    I, R = np.zeros(len(y)), np.zeros(len(y))
    for ix in G:
        V = y[ix].sum()
        I[ix] = split(f * V, np.expm1(p0[ix]))
        fc = split(V, np.exp(p2[ix]))
        left = np.maximum(I[ix] - fc * pre, 0)
        sh = np.maximum(poisson.ppf(cr, np.maximum(fc * (1 - pre), 1e-6)) - left, 0)
        R[ix] = split((1 - f) * V, sh if sh.sum() > 0 else np.exp(p2[ix]))
    return I, R


def season(Dw, I, R, arrive, P, nc):
    rem, val = I.copy(), np.zeros(len(I))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, Dw[:, wk - 1])
        val += x * (P + nc)
        rem -= x
    return (val + 0.2 * P * rem - 0.4 * P * (I + R)).sum()


rows, prof = [], []
for si, (D, DATA) in enumerate(PAIRS):
    DATA = os.path.expanduser(DATA)
    art = pd.read_parquet(os.path.join(DATA, "articles.parquet"),
                          columns=["article_id", "product_group_name"]).set_index("article_id")["product_group_name"]
    tx = load_tx(DATA, D)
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
        if MING:   # only departments with at least MING test launches in the window (the images loop scores 30+)
            sc = sc & (pd.Series(z["grp"]).map(pd.Series(z["grp"]).value_counts()).values >= MING)
        ids, y, grp = z["ids"][sc], z["y"][sc].astype(float), z["grp"][sc]
        p0, p2, n2 = z[W0][sc], z["p2"][sc], z["naive2"][sc].astype(float)
        G = [np.asarray(ix) for ix in pd.Series(np.arange(len(y))).groupby(grp).groups.values()]
        g = art.reindex(ids).fillna("Other").values
        band = np.minimum((pd.Series(p3d.reindex(ids).values).groupby(g).rank(pct=True).fillna(0.5).values * 5)
                          .astype(int), 4)
        m = np.array([LKi["margin_per_unit"].get((gg, BANDS[b]), m_med) for gg, b in zip(g, band)])
        s = np.array([LKi["new_customer_share_of_unit_margin"].get((gg, BANDS[b]), s_med) for gg, b in zip(g, band)])
        Yw = wkc.reindex(ids).fillna(0).values.astype(float)
        tot = Yw.sum(1)
        own = np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / 7)
        dep = np.zeros_like(own)
        for ix in G:
            pr = Yw[ix].sum(0)
            dep[ix] = y[ix, None] * (pr / pr.sum() if pr.sum() > 0 else np.ones(7) / 7)
        prof.append(Yw.sum(0) / max(Yw.sum(), 1))
        shapes = {"even": np.repeat(y[:, None] / 7, 7, axis=1), "dept": dep, "own": own}
        stocks = {("naive", fv): stock("naive", fv, y, G, p0, p2, n2) for fv in FN}
        stocks.update({("model", fv): stock("model", fv, y, G, p0, p2, n2) for fv in FM})
        if SA:
            cut = fd.reindex(ids).min()
            done = wkc.index[np.asarray(wkc.index.map(fd)) + 56 <= cut]
            pp = wkc.loc[done].sum(axis=0).values.astype(float)
            pit = pp / pp.sum() if pp.sum() > 0 else np.ones(7) / 7
            for L in (2, 4):
                stocks.update({(f"model_sa{L}", fv): stock_sa(fv, y, G, p0, p2, pit, 1 + L) for fv in FM})
        for val in ("flat", "lookup"):
            P, nc = (np.ones(len(y)), np.zeros(len(y))) if val == "flat" else (m / 0.6, m * s)
            mx = ((0.6 * P + nc) * y).sum()
            for sh, Dw in shapes.items():
                for L in (2, 4):
                    for (rule, fv), (I, R) in stocks.items():
                        if rule.startswith("model_sa") and rule != f"model_sa{L}":
                            continue
                        rows.append({"sample": si, "window": w, "val": val, "shape": sh, "L": L,
                                     "rule": "model_sa" if rule.startswith("model_sa") else rule, "f": fv,
                                     "pct": 100 * season(Dw, I, R, 1 + L, P, nc) / mx})
T = pd.DataFrame(rows)
A = T.groupby(["val", "shape", "L", "rule", "f", "sample"])["pct"].mean()
if CSV:
    A.reset_index().to_csv(CSV, index=False)
pf = np.mean(prof, axis=0)
where = f"full H&M, W=0 = {W0}" if ARROW else "Villoid replica"
lines = [f"# E108: the E47 stock gain under three weekly demand shapes ({where}, {len(PAIRS)} samples x 7 windows)",
         "", "Weekly profile of weeks 2-8 units (share by life week, all scored launches): " +
         ", ".join(f"week {k + 2} {100 * v:.0f}%" for k, v in enumerate(pf)), "",
         "| valuation | shape | lead time | naive 90% | model 70% | gain at E47 shares | best naive share | "
         "best model share | gain at best shares |", "|---|---|---|---|---|---|---|---|---|"]


def r_(v):
    return f"{v.mean():+.1f} ({v.min():+.1f} to {v.max():+.1f})"


for val in ("flat", "lookup"):
    for sh in ("even", "dept", "own"):
        for L in (2, 4):
            n9, m7 = A.loc[(val, sh, L, "naive", 0.9)], A.loc[(val, sh, L, "model", 0.7)]
            nb = max(FN, key=lambda fv: A.loc[(val, sh, L, "naive", fv)].mean())
            mb = max(FM, key=lambda fv: A.loc[(val, sh, L, "model", fv)].mean())
            gb = A.loc[(val, sh, L, "model", mb)] - A.loc[(val, sh, L, "naive", nb)]
            lines.append(f"| {val} | {sh} | {L} weeks | {n9.mean():.1f}% | {m7.mean():.1f}% | {r_(m7 - n9)} | "
                         f"{nb:.0%} | {mb:.0%} | {r_(gb)} |")
lines += ["", "Model margin by pre-buy share (flat, 2-week reorders), mean of samples:", "",
          "| shape | " + " | ".join(f"{fv:.0%}" for fv in FM) + " |", "|---|" + "---|" * len(FM)]
for sh in ("even", "dept", "own"):
    lines.append(f"| {sh} | " + " | ".join(f"{A.loc[('flat', sh, 2, 'model', fv)].mean():.1f}%" for fv in FM) + " |")
if SA:
    Wn = T.groupby(["val", "shape", "L", "rule", "f", "sample", "window"])["pct"].mean()
    lines += ["", "## E110: shape-aware reorder (post-arrival shortfall, point-in-time weekly profile)", "",
              "Each rule at its best pre-buy share (chosen on the mean over samples). Windows: shape-aware ahead of the "
              "E47 model rule at their best shares, out of all sample-windows.", "",
              "| valuation | shape | lead time | model gain | shape-aware gain | best share (model / shape-aware) | "
              "shape-aware minus model | windows |", "|---|---|---|---|---|---|---|---|"]
    for val in ("flat", "lookup"):
        for sh in ("even", "dept", "own"):
            for L in (2, 4):
                nb = max(FN, key=lambda fv: A.loc[(val, sh, L, "naive", fv)].mean())
                mb = max(FM, key=lambda fv: A.loc[(val, sh, L, "model", fv)].mean())
                sb = max(FM, key=lambda fv: A.loc[(val, sh, L, "model_sa", fv)].mean())
                base = A.loc[(val, sh, L, "naive", nb)]
                gm, gs = A.loc[(val, sh, L, "model", mb)] - base, A.loc[(val, sh, L, "model_sa", sb)] - base
                wd = Wn.loc[(val, sh, L, "model_sa", sb)] - Wn.loc[(val, sh, L, "model", mb)]
                lines.append(f"| {val} | {sh} | {L} weeks | {r_(gm)} | {r_(gs)} | {mb:.0%} / {sb:.0%} | "
                             f"{(gs - gm).mean():+.2f} ({(gs - gm).min():+.2f} to {(gs - gm).max():+.2f}) | "
                             f"{int((wd > 0).sum())}/{len(wd)} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
