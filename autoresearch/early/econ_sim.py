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
OPT = dict((a[2:] + "=1").split("=", 1) if "=" not in a else a[2:].split("=", 1) for a in sys.argv[3:] if a.startswith("--"))
PAIRS = [a.split(":") for a in sys.argv[3:] if ":" in a and not a.startswith("--")]
# (unit cost, outlet salvage). 0.53: a 47% full-price margin. 0.345 / 0.365 / 0.385: the costs at which the counting
# retailer's *realised* gross margin on revenue in the simulation equals Villoid's 47.2% (salvage 0.10 / 0.20 / 0.30)
ECON = [(0.40, 0.20), (0.40, 0.10), (0.40, 0.30), (0.53, 0.10), (0.53, 0.20), (0.53, 0.30),
        (0.345, 0.10), (0.365, 0.20), (0.385, 0.30)]
# E138 / E139 options (defaults leave every figure unchanged):
#   --uncensor=<csv>    censor_build.py output: an affected launch's weekly demand becomes y x u_w / sum(s), and the
#                       department totals (the plan the retailer gets right in A, and the budget) use that demand
#   --returns=r         a share r of each week's sales comes back 2 weeks later and can be sold again; returns arriving
#                       after week 8 go to the outlet; every returned unit is refunded
#   --returns-full=r2   the rate for Garment Full body (dresses, jumpsuits) instead of r
#   --econ=c:s,c:s      replace the economics grid
if "econ" in OPT:
    ECON = [tuple(float(v) for v in x.split(":")) for x in OPT["econ"].split(",")]
#   --windows=0,1,...   windows to run (default 2-6, where last year's department volumes exist for B)
#   --by-window         E141: add a per-window table (A on every window run; B on windows 2-6 only)
WINS = [int(x) for x in OPT["windows"].split(",")] if "windows" in OPT else list(range(2, 7))
RET = float(OPT.get("returns", 0))
RET_FULL = float(OPT.get("returns-full", RET))
UNC = pd.read_csv(OPT["uncensor"]).set_index("article_id") if "uncensor" in OPT else None
CAL = []   # (sample, window) counting-rule levels for the 47.2% calibration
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


def season(Dw, I, R, arrive, rr=None):
    """units sold net of returns, units to the outlet, units bought (price-free; economics applied afterwards)"""
    rem, sold = I.copy(), np.zeros(len(I))
    rr = np.zeros(len(I)) if rr is None else rr
    xs = []
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        if wk >= 3:
            rem = rem + rr * xs[wk - 3]            # E139: returns of 2 weeks ago are back in stock
        x = np.minimum(rem, Dw[:, wk - 1])
        xs.append(x)
        sold += x
        rem -= x
    late = rr * (xs[5] + xs[6])                    # returned after week 8: outlet
    return (sold * (1 - rr)).sum(), (rem + late).sum(), (I + R).sum()


rows = []
for si, (D, DATA) in enumerate(PAIRS):
    DATA = os.path.expanduser(DATA)
    tx = pd.read_parquet(os.path.join(DATA, "transactions.parquet"), columns=["t_dat", "article_id"])
    tx["day"] = (pd.to_datetime(tx["t_dat"]) - pd.to_datetime(tx["t_dat"]).min()).dt.days
    fd = tx.groupby("article_id")["day"].min()
    tx["aw"] = (tx["day"] - tx["article_id"].map(fd)) // 7
    wkc = (tx[(tx["aw"] >= 1) & (tx["aw"] <= 7)].groupby(["article_id", "aw"]).size().unstack(fill_value=0)
           .reindex(columns=range(1, 8), fill_value=0))
    pgf = None
    if RET_FULL != RET:
        pgf = pd.read_parquet(os.path.join(DATA, "articles.parquet"), columns=["article_id", "product_group_name"]
                              ).set_index("article_id")["product_group_name"] == "Garment Full body"
    for w in WINS:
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
        if UNC is not None:                        # E138: uncensored weekly demand for likely stock-outs
            u = UNC.reindex(ids)
            hit = u["s1"].notna().values & (y > 0)
            S = u.loc[hit, [f"s{k}" for k in range(1, 8)]].values.sum(1)
            Uw = u.loc[hit, [f"u{k}" for k in range(1, 8)]].values
            ok = S > 0
            idx = np.where(hit)[0][ok]
            Dw[idx] = y[idx, None] * Uw[ok] / S[ok, None]
            y = Dw.sum(1)
        rr = np.full(len(y), RET)
        if pgf is not None:
            rr[pgf.reindex(ids).fillna(False).values.astype(bool)] = RET_FULL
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
                    sold, left, stock = season(Dw, I, R, 1 + L, rr)
                    if rule == "naive" and sh == "true" and L == 2 and fv == 0.9:
                        CAL.append((sold, left, stock))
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
if "by-window" in OPT:   # E141: the gain launch window by launch window, each rule at its best share over all windows
    WL = ["Jun-Jul 2019", "Aug-Sep 2019", "Oct-Nov 2019", "Dec 2019-Jan 2020", "Feb-Mar 2020 (lockdown from March)",
          "Apr-May 2020 (lockdown)", "Jun-Jul 2020 (reopening)"]
    for c, s in ECON:
        lines += ["", f"Gain by launch window, unit cost {c}, outlet {s}: points of the best possible margin, mean over "
                  "samples (min to max), samples ahead; ratio in brackets. B needs last year's volumes (windows 2-6).", "",
                  "| window | A, 2 weeks | A, 4 weeks | B, 2 weeks | B, 4 weeks |", "|---|---|---|---|---|"]
        cells = {}
        for L in (2, 4):
            for arm, (rn, sn), (rm, sm) in (("A", ("naive", "true"), ("model", "true")), ("B", ("naive", "ly"), ("model", "fc"))):
                fn, fm = best(c, s, L, rn, sn)[0], best(c, s, L, rm, sm)[0]
                Q = T[(T["cost"] == c) & (T["salv"] == s) & (T["L"] == L)]
                for w in WINS:
                    if arm == "B" and w < 2:
                        cells[(arm, L, w)] = "–"
                        continue
                    q = Q[Q["window"] == w]
                    n_ = q[(q["rule"] == rn) & (q["share"] == sn) & (q["f"] == fn)].set_index("sample")["pct"]
                    m_ = q[(q["rule"] == rm) & (q["share"] == sm) & (q["f"] == fm)].set_index("sample")["pct"]
                    g, r = m_ - n_, 100 * (m_ / n_ - 1)
                    cells[(arm, L, w)] = (f"{g.mean():+.2f} ({g.min():+.2f} to {g.max():+.2f}), {int((g > 0).sum())}/{len(g)} "
                                          f"[{r.mean():+.1f}%]")
        for w in WINS:
            lines.append(f"| {WL[w]} | " + " | ".join(str(cells[(a, L, w)]) for a in ("A", "B") for L in (2, 4)) + " |")
if RET or UNC is not None:
    lines += ["", f"Options: returns {RET:.0%} (full body {RET_FULL:.0%}), uncensored demand: "
              f"{'yes' if UNC is not None else 'no'}."]
# the unit cost at which the counting retailer (department plan right, 2-week supplier, 90% pre-buy) realises 47.2%
# gross margin on revenue, for each outlet rate: c = revenue x (1 - 0.472) / units bought
cs = np.array(CAL)
for s in sorted({s for _, s in ECON}):
    rev = cs[:, 0].sum() + s * cs[:, 1].sum()
    lines.append(f"Calibrated unit cost at outlet {s:.2f} (counting realises 47.2%): {rev * 0.528 / cs[:, 2].sum():.3f}")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
