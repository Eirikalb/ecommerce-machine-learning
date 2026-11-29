"""E123: the E113 / E121 money under other unit economics (unit cost, outlet salvage).

Usage: python econ_sim.py <out markdown> <out csv> <plan dir>:<data dir> [...]
Same set-up as combo_sim.py, flat valuation, each launch's own weekly sales, windows 2-6:
  A  department totals right for both rules (true shares); model rule vs counting rule within departments;
  B  model rule with forecast department budgets vs counting rule with last year's department shares.
Price 1; unit cost c; anything left after week 8 goes to the outlet at s. Stock decisions do not depend on c or s
(the reorder rule keeps its critical ratio 0.6; at c = 0.53, s = 0.20 the newsvendor ratio is 0.47 / 0.80 = 0.59).
Each arm's best pre-buy share (0.5-1.0) is chosen per economics on the mean over samples. Margin as % of max
((1 - c) x demand). Gains in points; ratio = model / counting - 1; per-sample levels to the csv for worth_sheet-style
pairing with the scope shares.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

OUT, CSV = sys.argv[1:3]
PAIRS = [a.split(":") for a in sys.argv[3:] if ":" in a]
# (unit cost, outlet salvage). 0.53: a 47% full-price margin. 0.345 / 0.365 / 0.385: the costs at which the counting
# retailer's *realised* gross margin on revenue in the simulation equals Villoid's 47.2% (salvage 0.10 / 0.20 / 0.30)
ECON = [(0.40, 0.20), (0.40, 0.10), (0.40, 0.30), (0.53, 0.10), (0.53, 0.20), (0.53, 0.30),
        (0.345, 0.10), (0.365, 0.20), (0.385, 0.30)]
FS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
ARMS = [("naive", "ly"), ("model", "fc"), ("naive", "true"), ("model", "true")]


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def buy(rule, f, Vd, ix, p0, p2, n2):
    if rule == "naive":
        return split(f * Vd, np.ones(len(ix))), split((1 - f) * Vd, n2[ix])
    I = split(f * Vd, np.expm1(p0[ix]))
    sh = np.maximum(poisson.ppf(0.6, np.maximum(split(Vd, np.exp(p2[ix])), 1e-6)) - I, 0)
    return I, split((1 - f) * Vd, sh if sh.sum() > 0 else np.exp(p2[ix]))


def season(Dw, I, R, arrive):
    """units sold and left over (price-free; economics applied afterwards)"""
    rem, sold = I.copy(), np.zeros(len(I))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, Dw[:, wk - 1])
        sold += x
        rem -= x
    return sold.sum(), rem.sum(), (I + R).sum()


rows = []
for si, (D, DATA) in enumerate(PAIRS):
    DATA = os.path.expanduser(DATA)
    tx = pd.read_parquet(os.path.join(DATA, "transactions.parquet"), columns=["t_dat", "article_id"])
    tx["day"] = (pd.to_datetime(tx["t_dat"]) - pd.to_datetime(tx["t_dat"]).min()).dt.days
    fd = tx.groupby("article_id")["day"].min()
    tx["aw"] = (tx["day"] - tx["article_id"].map(fd)) // 7
    wkc = (tx[(tx["aw"] >= 1) & (tx["aw"] <= 7)].groupby(["article_id", "aw"]).size().unstack(fill_value=0)
           .reindex(columns=range(1, 8), fill_value=0))
    for w in range(2, 7):
        f = os.path.join(D, f"plan{w}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        sc = z["scored"]
        ids, y, dep = z["ids"][sc], z["y"][sc].astype(float), z["dept"][sc]
        p0, p2, n2 = z["p0"][sc], z["p2"][sc], z["naive2"][sc].astype(float)
        Yw = wkc.reindex(ids).fillna(0).values.astype(float)
        tot = Yw.sum(1)
        Dw = np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / 7)
        deps = np.unique(dep)
        DI = [np.where(dep == d_)[0] for d_ in deps]
        B = y.sum()
        ly = pd.Series(z["ly_units"], index=z["ly_dept"]).groupby(level=0).sum().reindex(deps)
        ly = ly.fillna(ly.mean() if ly.notna().any() else 1.0).values
        fcd = np.array([np.expm1(p0[ix]).sum() for ix in DI])
        act = np.array([y[ix].sum() for ix in DI])
        share = {"ly": ly / ly.sum(), "fc": fcd / fcd.sum(), "true": act / act.sum()}
        for rule, sh in ARMS:
            for fv in FS:
                I, R = np.zeros(len(y)), np.zeros(len(y))
                for d_, ix in enumerate(DI):
                    I[ix], R[ix] = buy(rule, fv, B * share[sh][d_], ix, p0, p2, n2)
                for L in (2, 4):
                    sold, left, stock = season(Dw, I, R, 1 + L)
                    for c, s in ECON:
                        rev = sold + s * left
                        rows.append({"sample": si, "window": w, "L": L, "rule": rule, "share": sh, "f": fv, "cost": c,
                                     "salv": s, "pct": 100 * (rev - c * stock) / ((1 - c) * B),
                                     "gmr": 100 * (rev - c * stock) / rev})
T = pd.DataFrame(rows)
A = T.groupby(["cost", "salv", "L", "rule", "share", "f", "sample"])["pct"].mean()
GMR = T.groupby(["cost", "salv", "L", "rule", "share", "f", "sample"])["gmr"].mean()


def best(c, s, L, rule, sh):
    fb = max(FS, key=lambda fv: A.loc[(c, s, L, rule, sh, fv)].mean())
    return fb, A.loc[(c, s, L, rule, sh, fb)]


def r_(v, fmt):
    return f"{fmt.format(v.mean())} ({fmt.format(v.min())} to {fmt.format(v.max())})"


lines = [f"# E123: money under other unit economics ({len(PAIRS)} samples, windows 2-6, own weekly sales, flat)", "",
         "A = department totals right, model vs counting within departments; B = model with forecast department budgets "
         "vs counting with last year's shares. Best pre-buy shares in brackets (counting / model).", "",
         "| unit cost | outlet salvage | full-price margin | lead time | counting retailer's realised gross margin on "
         "revenue (B) | A: counting base | A: gain, points | A: ratio | B: counting base | B: gain, points | B: ratio |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
csv = []
for c, s in ECON:
    for L in (2, 4):
        fa, na = best(c, s, L, "naive", "true")
        fm, ma = best(c, s, L, "model", "true")
        fb_, nb = best(c, s, L, "naive", "ly")
        fmb, mb = best(c, s, L, "model", "fc")
        gm = GMR.loc[(c, s, L, "naive", "ly", fb_)]
        lines.append(f"| {c:.3f} | {s:.2f} | {1 - c:.1%} | {L} weeks | {r_(gm, '{:.1f}%')} | "
                     f"{r_(na, '{:.1f}%')} ({fa:.0%}/{fm:.0%}) | "
                     f"{r_(ma - na, '{:+.2f}')} | {r_(100 * (ma / na - 1), '{:+.1f}%')} | {r_(nb, '{:.1f}%')} | "
                     f"{r_(mb - nb, '{:+.2f}')} | {r_(100 * (mb / nb - 1), '{:+.1f}%')} |")
        for smp in na.index:
            csv.append({"cost": c, "salv": s, "L": L, "sample": smp, "A_naive": na[smp], "A_model": ma[smp],
                        "B_naive": nb[smp], "B_model": mb[smp]})
pd.DataFrame(csv).to_csv(CSV, index=False)
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
