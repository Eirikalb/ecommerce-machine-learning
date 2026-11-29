"""E128: does E124's top-department finding hold window by window and on the untouched holdout?

Usage: python dept_stab.py <out markdown> <replica rows csv> <full H&M data dir> <full H&M plan dir>
       <holdout npz> [<holdout npz> ...]

Same rules as dept_gain.py (set-up A: department totals right for both rules; each launch's own weekly sales; flat,
price 1, cost 0.40, outlet 0.20; 90% pre-buy with 2-week reorders, 100% with 4-week). Per product: model-rule margin
minus counting-rule margin. Departments by name, as in E124.

Part 1, replica: the rows csv written by dept_gain.py (5 samples x 7 windows, conservative default model). Each
sample picks its own sets. For each window w:
- own top 5: share of window w's gain carried by w's own top 5 (concentration, picked in-sample);
- pooled top 5: share carried by the top 5 over all 7 windows (the E124 set, also partly in-sample);
- other-windows top 5: picked on the other 6 windows (out of sample);
- earlier-windows top 5: picked on the windows before w only (what a phased rollout would do);
- overlap: how many of w's own top 5 are in the pooled top 5.
The same for the top 20% of departments.

Part 2, full H&M: the 7 windows from the full-model plan dumps (E109), and the Aug 2020 holdout (launches
2020-08-01..18, weeks 2-5 only, one dump per seed). Sets picked on the 7 windows (or on the same season a year
earlier, Aug-Sep 2019) are scored on the holdout, against the holdout's own top 5.
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import poisson

OUT, CSV, DATA, PLAN = sys.argv[1:5]
HOLD = sys.argv[5:]
SETS = [("4 weeks", 1.0, 5), ("2 weeks", 0.9, 3)]
WLAB = ["Jun-Jul 2019", "Aug-Sep 2019", "Oct-Nov 2019", "Dec 2019-Jan 2020", "Feb-Mar 2020", "Apr-May 2020",
        "Jun-Jul 2020"]


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def margin_vec(Dw, I, R, arrive):
    rem, sold = I.copy(), np.zeros(len(I))
    for wk in range(1, Dw.shape[1] + 1):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, Dw[:, wk - 1])
        sold += x
        rem -= x
    return sold + 0.2 * rem - 0.4 * (I + R)


def holdout_mask(z, mn=10):
    """score_npz.py's rule: departments with at least mn test articles (the holdout uses 10)."""
    vc = pd.Series(z["grp"]).value_counts()
    return pd.Series(z["grp"]).map(vc).fillna(0).values >= mn


def gains(z, wkc, nweeks, unit, window, sc=None, w0="p0"):
    sc = z["scored"] if sc is None else sc
    ids, y, grp = z["ids"][sc], z["y"][sc].astype(float), z["grp"][sc]
    p0, p2, n2 = z[w0][sc], z["p2"][sc], z["naive2"][sc].astype(float)
    Yw = wkc.reindex(ids).fillna(0).values[:, :nweeks].astype(float)
    tot = Yw.sum(1)
    Dw = np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / nweeks)
    G = [np.asarray(ix) for ix in pd.Series(np.arange(len(y))).groupby(grp).groups.values()]
    out = []
    for lab, fv, arr in SETS:
        g = np.zeros(len(y))
        for ix in G:
            V = y[ix].sum()
            In, Rn = split(fv * V, np.ones(len(ix))), split((1 - fv) * V, n2[ix])
            Im = split(fv * V, np.expm1(p0[ix]))
            sh = np.maximum(poisson.ppf(0.6, np.maximum(split(V, np.exp(p2[ix])), 1e-6)) - Im, 0)
            Rm = split((1 - fv) * V, sh if sh.sum() > 0 else np.exp(p2[ix]))
            g[ix] = margin_vec(Dw[ix], Im, Rm, arr) - margin_vec(Dw[ix], In, Rn, arr)
        out.append(pd.DataFrame({"sample": unit, "window": window, "lead": lab, "ids": ids, "gain": g, "max": 0.6 * y}))
    return pd.concat(out, ignore_index=True)


def topk(s, k):
    return set(s.sort_values(ascending=False).head(k).index)


def window_stats(T, lead, kname):
    """Per unit (sample/seed) and window: the gain carried by each kind of set, the window's total and max."""
    rec = []
    for u, U in T[T["lead"] == lead].groupby("sample"):
        g = U.groupby(["window", "dept"])[["gain", "max"]].sum()
        gw = g["gain"].unstack(0).fillna(0)          # dept x window
        mw = g["max"].unstack(0).fillna(0)
        k = 5 if kname == "5" else max(1, int(round(0.2 * len(gw))))
        pooled = topk(gw.sum(1), k)
        for w in gw.columns:
            col = gw[w]
            own = topk(col, k)
            other = topk(gw.drop(columns=w).sum(1), k)
            prior = topk(gw[[c for c in gw.columns if c < w]].sum(1), k) if w > gw.columns.min() else None
            rec.append({"sample": u, "window": w, "tot": col.sum(), "max": mw[w].sum(), "own": col[list(own)].sum(),
                        "pooled": col[list(pooled)].sum(), "other": col[list(other)].sum(),
                        "prior": np.nan if prior is None else col[list(prior)].sum(),
                        "overlap": len(own & pooled), "dmax": mw[w][list(pooled)].sum(), "k": k})
    return pd.DataFrame(rec)


def ratio(S, key):
    """Share of the gain carried by a set, as a ratio of sums (stable when a window's total is near zero)."""
    s = S.dropna(subset=[key])
    return f"{100 * s[key].sum() / s['tot'].sum():.0f}%" if len(s) else "-"


def ratio_range(S, key):
    """Ratio of sums over windows, then mean (min-max) over samples."""
    r = [100 * x[key].sum() / x["tot"].sum() for _, x in S.dropna(subset=[key]).groupby("sample")]
    return f"{100 * S.dropna(subset=[key])[key].sum() / S.dropna(subset=[key])['tot'].sum():.0f}% " \
           f"({min(r):.0f}-{max(r):.0f})"


def fmt(s, d=0, pct=True):
    s = s.dropna()
    if not len(s):
        return "-"
    u = "%" if pct else ""
    return f"{s.mean():.{d}f}{u} ({s.min():.{d}f}-{s.max():.{d}f})" if s.min() != s.max() else f"{s.mean():.{d}f}{u}"


lines = ["# E128: are the top departments stable? (per window and on the Aug 2020 holdout)", ""]

# ---------------- Part 1: replica, 5 samples x 7 windows ----------------
R = pd.read_csv(CSV, usecols=["sample", "window", "lead", "dept", "gain", "max"])
lines += ["## 1. Villoid replica: 5 samples x 7 windows, conservative default model, plan right (A)", "",
          "Share of a window's gain carried by a set of departments, as a ratio of sums over the 5 samples (a mean of "
          "per-sample shares explodes when a window's total gain is near zero, as in Apr-May 2020). Each sample picks "
          "its own sets. Total gain in points of the window's best possible margin, mean (min-max) over samples. "
          "Last row: ratio of sums over all windows, and (min-max) over samples.", ""]
for lead in ("4 weeks", "2 weeks"):
    for kname in ("5", "20%"):
        S = window_stats(R, lead, kname)
        S["pts"] = 100 * S["tot"] / S["max"]
        k = int(S["k"].iloc[0]) if kname == "5" else f"{int(S['k'].min())}-{int(S['k'].max())}"
        lines += [f"### {lead}, top {kname} of departments ({k})", "",
                  "| window | total gain, points | own top (in-sample) | pooled 7-window top (E124 set) | top from the "
                  "other 6 windows | top from earlier windows only | own top also in pooled top | pooled top's share "
                  "of demand |", "|---|---|---|---|---|---|---|---|"]
        for w, Sw in S.groupby("window"):
            lines.append(f"| {WLAB[w]} | {fmt(Sw['pts'], 1, False)} | {ratio(Sw, 'own')} | {ratio(Sw, 'pooled')} | "
                         f"{ratio(Sw, 'other')} | {ratio(Sw, 'prior')} | {fmt(Sw['overlap'], 1, False)} of "
                         f"{Sw['k'].iloc[0]} | {100 * Sw['dmax'].sum() / Sw['max'].sum():.0f}% |")
        lines += [f"| **all windows** | {fmt(S.groupby('sample')['pts'].mean(), 1, False)} | {ratio_range(S, 'own')} | "
                  f"{ratio_range(S, 'pooled')} | {ratio_range(S, 'other')} | {ratio_range(S, 'prior')} | "
                  f"{fmt(S.groupby('sample')['overlap'].mean(), 1, False)} | "
                  f"{100 * S['dmax'].sum() / S['max'].sum():.0f}% |", ""]

# which departments make the per-window top 5, and the pooled top 5 window by window
for lead in ("4 weeks",):
    U = R[R["lead"] == lead]
    g = U.groupby(["sample", "window", "dept"])["gain"].sum()
    tot = g.groupby(["sample", "window"]).transform("sum")
    sh = (100 * g / tot).unstack("window").fillna(0)          # (sample, dept) x window
    cnt = {}
    for (u, w), x in g.groupby(["sample", "window"]):
        for d in topk(x.droplevel([0, 1]), 5):
            cnt[d] = cnt.get(d, 0) + 1
    pooled_all = U.groupby("dept")["gain"].sum().sort_values(ascending=False).head(5).index
    lines += [f"### {lead}: the pooled top 5 window by window (share of the window's gain, mean over samples)", "",
              "| department | " + " | ".join(WLAB) + " | in a window's top 5 (of 35) |",
              "|---|" + "---|" * (len(WLAB) + 1)]
    for d in pooled_all:
        v = sh.xs(d, level="dept").mean() if d in sh.index.get_level_values("dept") else pd.Series(0, range(7))
        lines.append(f"| {d} | " + " | ".join(f"{v.get(w, 0):.0f}%" for w in range(7)) + f" | {cnt.get(d, 0)} |")
    oth = sorted([(c, d) for d, c in cnt.items() if d not in set(pooled_all)], reverse=True)[:8]
    lines += ["", "Other departments that make a window's top 5 (times, of 35 sample-windows): " +
              ", ".join(f"{d} {c}" for c, d in oth) + ".", ""]

# ---------------- Part 2: full H&M 7 windows and the holdout ----------------
need = set()
plans = []
for w in range(7):
    f = os.path.join(PLAN, f"plan{w}.npz")
    if os.path.exists(f):
        z = dict(np.load(f, allow_pickle=True))
        plans.append((w, z))
        need |= set(z["ids"][z["scored"]].tolist())
holds = []
for i, f in enumerate(HOLD):
    z = dict(np.load(f, allow_pickle=True))
    holds.append((i, z))
    need |= set(z["ids"][holdout_mask(z)].tolist())
need = np.array(sorted(need), dtype=np.int32)
tb = pq.read_table(os.path.join(DATA, "transactions.parquet"), columns=["t_dat", "article_id"])
aid = tb.column("article_id").to_numpy()
keep = np.isin(aid, need)
day = (tb.column("t_dat").to_numpy()[keep].astype("datetime64[D]").astype(np.int64)).astype(np.int32)
aid = aid[keep]
del tb, keep
tx = pd.DataFrame({"a": aid, "d": day})
fd = tx.groupby("a")["d"].min()
tx["aw"] = (tx["d"] - tx["a"].map(fd).values) // 7
wkc = (tx[(tx["aw"] >= 1) & (tx["aw"] <= 7)].groupby(["a", "aw"]).size().unstack(fill_value=0)
       .reindex(columns=range(1, 8), fill_value=0))
del tx
art = pd.read_parquet(os.path.join(DATA, "articles.parquet"), columns=["article_id", "department_name"]
                      ).set_index("article_id")["department_name"]
# the full-H&M plan dumps are E47-era: their v_both column is the current W=0 model (as in E109, shape_sim --w0=v_both)
F = pd.concat([gains(z, wkc, 7, 0, w, w0="v_both" if "v_both" in z else "p0") for w, z in plans], ignore_index=True)
H = pd.concat([gains(z, wkc, 4, i, 0, sc=holdout_mask(z)) for i, z in holds], ignore_index=True)
for X in (F, H):
    X["dept"] = art.reindex(X["ids"].values).values

rep_pooled = {lead: list(R[R["lead"] == lead].groupby("dept")["gain"].sum().sort_values(ascending=False).head(5).index)
              for lead, _, _ in SETS}
lines += ["## 2. Full H&M: 7 windows (full model, E109 dumps) and the Aug 2020 holdout (weeks 2-5, 4 seeds)", ""]
for lead, _, _ in SETS:
    S = window_stats(F, lead, "5")
    Fl, Hl = F[F["lead"] == lead], H[H["lead"] == lead]
    fpool = Fl.groupby("dept")["gain"].sum()
    k20 = max(1, int(round(0.2 * len(fpool))))
    f5, f20 = topk(fpool, 5), topk(fpool, k20)
    season = topk(Fl[Fl["window"] == 1].groupby("dept")["gain"].sum(), 5)
    recent = topk(Fl[Fl["window"] == 6].groupby("dept")["gain"].sum(), 5)
    rep5 = set(rep_pooled[lead])
    rec = []
    for i, Hi in Hl.groupby("sample"):
        hg = Hi.groupby("dept")[["gain", "max"]].sum()
        tot = hg["gain"].sum()
        kh20 = max(1, int(round(0.2 * len(hg))))
        own = topk(hg["gain"], 5)

        def sh(s):
            return 100 * hg["gain"].reindex(list(s)).fillna(0).sum() / tot

        rec.append({"own5": sh(own), "own20": sh(topk(hg["gain"], kh20)), "f5": sh(f5), "f20": sh(f20),
                    "season": sh(season), "recent": sh(recent), "rep5": sh(rep5), "ov": len(own & f5),
                    "tot": 100 * tot / hg["max"].sum(), "n": len(hg), "own": own})
    Q = pd.DataFrame(rec)
    lines += [f"### {lead}", "",
              "7 windows, share of the gain over all windows (ratio of sums, as in part 1): own top 5 "
              f"{ratio(S, 'own')}, pooled top 5 {ratio(S, 'pooled')}, top 5 from the other windows {ratio(S, 'other')}, "
              f"from earlier windows {ratio(S, 'prior')}; per window, top 5 from the other windows: "
              + ", ".join(f"{WLAB[w]} {ratio(Sw, 'other')}" for w, Sw in S.groupby("window"))
              + f". Pooled top 5: {', '.join(sorted(f5))}.", "",
              f"Holdout ({int(Q['n'].iloc[0])} departments; gain {fmt(Q['tot'], 2, False)} points of the best "
              "possible margin; ranges over the 4 seeds):", "",
              "| set picked on | departments | share of the holdout's gain |", "|---|---|---|",
              f"| the holdout itself (in-sample), top 5 | varies by seed | {fmt(Q['own5'])} |",
              f"| the holdout itself, top 20% | | {fmt(Q['own20'])} |",
              f"| full H&M 7 windows, top 5 | {', '.join(sorted(f5))} | {fmt(Q['f5'])} |",
              f"| full H&M 7 windows, top 20% ({k20}) | | {fmt(Q['f20'])} |",
              f"| the same season a year earlier (Aug-Sep 2019), top 5 | {', '.join(sorted(season))} | "
              f"{fmt(Q['season'])} |",
              f"| the latest window (Jun-Jul 2020), top 5 | {', '.join(sorted(recent))} | {fmt(Q['recent'])} |",
              f"| the replica's pooled top 5 (part 1) | {', '.join(sorted(rep5))} | {fmt(Q['rep5'])} |", "",
              f"Holdout's own top 5 that are also in the 7-window top 5: {fmt(Q['ov'], 1, False)} of 5. Holdout top 5 "
              f"at seed 0: {', '.join(sorted(Q['own'].iloc[0]))}.", ""]
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
