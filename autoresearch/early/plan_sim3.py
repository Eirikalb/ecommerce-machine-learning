"""E57 (when to decide the reorder), E58 (department totals set wrong), E60 (calibrated P(winner)).

Usage: python plan_sim3.py <E18a diag dump dir (win<i>.npz)> <plan dump dir (plan<i>.npz)> <out markdown>
Season model as plan_sim.py, but in days: weeks 2-8 demand (days 7-55) spread evenly per day; price 1, cost 0.40,
outlet 0.20. 70% pre-buy (model: by the W=0 forecast; naive: equal), the rest ordered on decision day d and arriving
L weeks later (day d + 7L); demand before arrival is served by the pre-buy only.
E57: d = 1, 2, 3 use the forecasts after d days (model: E18a W=d forecast; naive: units sold so far); d = 7, 14
     use units sold so far for both (the model has no forecast beyond day 3). Days 7-13 overlap the outcome window.
E58: each department's total buy x a factor: systematic 0.75 / 0.9 / 1.1 / 1.25, or random (lognormal, sd 10% / 25%),
     on E47 (70% pre-buy, 2-week lead time; W=0 = E49 forecast) and E52 (40% of departments on drop-ship terms).
E60: P(winner) from the within-department percentile of the W=1 / W=2 forecast; isotonic calibration fitted on the
     earlier windows only (window k uses windows < k; window 0 has none and is skipped). Brier score vs a constant 10%.
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.isotonic import IsotonicRegression

DD, DP, OUT = sys.argv[1:4]
COST, SALV = 0.40, 0.20
RNG = np.random.default_rng(0)
lines = ["# E57 / E58 / E60 (seed 0, 7 windows)", ""]


def split(total, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return total * w / w.sum()


def season_days(y, I, R, arrive_day, salv=SALV):
    rem, val = I.copy(), 0.0
    for day in range(7, 56):
        if day == arrive_day:
            rem = rem + R
        s = np.minimum(rem, y / 49)
        val += s.sum(); rem -= s
    if arrive_day >= 56:
        rem = rem + R
    return val + salv * rem.sum() - COST * (I.sum() + R.sum())


# ---------------- E57 ----------------
W = [dict(np.load(os.path.join(DD, f"win{w}.npz"), allow_pickle=True)) for w in range(7)]
P = [dict(np.load(os.path.join(DP, f"plan{w}.npz"), allow_pickle=True)) for w in range(7)]
allids = np.unique(np.concatenate([w["ids"] for w in W]))
pf = pq.ParquetFile(os.path.expanduser("~/.cache/hm/transactions.parquet"))
start_us = int(pd.Timestamp(pc.min(pf.read_row_group(0, columns=["t_dat"])["t_dat"]).as_py()).normalize().value // 1000)
parts = []
for i in range(pf.num_row_groups):
    rg = pf.read_row_group(i, columns=["t_dat", "article_id"])
    a = rg["article_id"].to_numpy()
    m = np.isin(a, allids)
    day = pc.divide(pc.subtract(pc.cast(rg["t_dat"], pa.int64()), start_us), 86_400_000_000).to_numpy()
    parts.append(pd.DataFrame({"a": a[m], "day": day[m].astype(np.int32)}))
tx = pd.concat(parts, ignore_index=True)
for w, p in zip(W, P):
    assert np.allclose(w["y"], p["y"])
    s = w["scored"]
    ids = w["ids"][s]
    t = tx[np.isin(tx["a"].values, ids)]
    age = t["day"].values - pd.Series(w["fday"][s], index=ids).reindex(t["a"].values).values
    for d in (7, 14):
        w[f"naive{d}"] = pd.Series(t["a"].values[age < d]).value_counts().reindex(ids).fillna(0).values
    for k in ("y", "grp", "p1", "p2", "p3", "naive1", "naive2", "naive3"):
        w[k] = w[k][s]
    w["f0"] = np.expm1(p["v_both"][p["scored"]])
    w["G"] = [np.asarray(ix) for ix in pd.Series(w["grp"]).groupby(w["grp"]).groups.values()]


def e57(w, d, L, rule, f=0.7):
    tot = 0.0
    for idx in w["G"]:
        y = w["y"][idx]
        V = y.sum()
        I = split(f * V, np.ones(len(idx)) if rule == "naive" else w["f0"][idx])
        sig = (w[f"naive{d}"][idx] if (rule == "naive" or d > 3) else np.exp(w[f"p{d}"][idx]))
        tot += season_days(y, I, split((1 - f) * V, sig), d + 7 * L)
    return 100 * tot / ((1 - COST) * w["y"].sum())


lines += ["## E57. When to decide the reorder (70% pre-buy; % of max gross margin)", "",
          "| lead time | rule | day 1 | day 2 | day 3 | day 7 | day 14 | best day |", "|---|---|---|---|---|---|---|---|"]
for L in (1, 2, 4):
    for rule in ("naive", "model"):
        v = [np.mean([e57(w, d, L, rule) for w in W]) for d in (1, 2, 3, 7, 14)]
        lines.append(f"| {L} week{'s' if L > 1 else ''} | {rule} | " + " | ".join(f"{x:.1f}%" for x in v)
                     + f" | day {(1, 2, 3, 7, 14)[int(np.argmax(v))]} |")

# ---------------- E58 ----------------
for p in P:
    s = p["scored"]
    for k in [k for k in p if isinstance(p[k], np.ndarray) and p[k].shape == s.shape and k != "scored"]:
        p[k] = p[k][s]
    p["G"] = [np.asarray(ix) for ix in pd.Series(p["grp"]).groupby(p["grp"]).groups.values()]
    p["f0"] = np.expm1(p["v_both"])


def plan_run(p, mult, f=0.7, L=2, drop_share=0.0, seed=0):
    rng = np.random.default_rng(seed)
    drop = rng.random(len(p["G"])) < drop_share
    out = {}
    for rule in ("naive", "model"):
        tot = 0.0
        for g_, idx in enumerate(p["G"]):
            y = p["y"][idx]
            V = y.sum() * mult[g_]
            ff, arrive, salv = (0.0, 9, 0.32) if drop[g_] else (f, 2 + 7 * L, SALV)
            I = split(ff * V, np.ones(len(idx)) if rule == "naive" else p["f0"][idx])
            R = split((1 - ff) * V, p["naive2"][idx] if rule == "naive" else np.exp(p["p2"][idx]))
            tot += season_days(y, I, R, arrive, salv)
        out[rule] = 100 * tot / ((1 - COST) * p["y"].sum())
    return out["naive"], out["model"]


lines += ["", "## E58. Department totals set wrong (gain = model - naive, points of max gross margin)", "",
          "| department totals | E47 naive | E47 model | E47 gain | E52 (40% drop-ship) naive | model | gain |",
          "|---|---|---|---|---|---|---|"]
for name, gen in (("right", lambda n: np.ones(n)), ("all 25% too low", lambda n: np.full(n, 0.75)),
                  ("all 10% too low", lambda n: np.full(n, 0.9)), ("all 10% too high", lambda n: np.full(n, 1.1)),
                  ("all 25% too high", lambda n: np.full(n, 1.25)),
                  ("random, sd 10%", lambda n: np.exp(RNG.normal(0, 0.10, n))),
                  ("random, sd 25%", lambda n: np.exp(RNG.normal(0, 0.25, n)))):
    a = np.array([plan_run(p, gen(len(p["G"]))) for p in P])
    b = np.array([plan_run(p, gen(len(p["G"])), drop_share=0.4) for p in P])
    lines.append(f"| {name} | {a[:, 0].mean():.1f}% | {a[:, 1].mean():.1f}% | {(a[:, 1] - a[:, 0]).mean():+.1f} | "
                 f"{b[:, 0].mean():.1f}% | {b[:, 1].mean():.1f}% | {(b[:, 1] - b[:, 0]).mean():+.1f} |")
# department totals from the W=0 forecast (scaled to the window's total) vs last year's totals (windows 2-6)
rows = []
for p in P[2:]:
    deps = [p["dept"][idx[0]] for idx in p["G"]]
    act = np.array([p["y"][idx].sum() for idx in p["G"]])
    fc = np.array([p["f0"][idx].sum() for idx in p["G"]])
    ly = pd.Series(p["ly_units"], index=p["ly_dept"]).reindex(deps)
    ly = ly.fillna(ly.mean()).values
    rows.append((plan_run(p, fc / fc.sum() * act.sum() / act)[1], plan_run(p, ly / ly.sum() * act.sum() / act)[1],
                 plan_run(p, np.ones(len(act)))[1]))
r = np.array(rows)
lines += ["", f"Department totals from the W=0 forecast vs last year's shares (same season total, windows 2-6, model "
          f"rules, E47 set-up): {r[:, 0].mean():.1f}% vs {r[:, 1].mean():.1f}% of max (perfect totals {r[:, 2].mean():.1f}%); "
          f"forecast ahead in {int((r[:, 0] > r[:, 1]).sum())}/5 windows.", ""]

# ---------------- E60 ----------------
lines += ["## E60. Calibrated P(winner) (isotonic on earlier windows; windows 1-6 scored)", ""]
for Wd in (1, 2):
    pct, win = [], []
    for w in W:
        pr = pd.Series(w[f"p{Wd}"]).groupby(w["grp"]).rank(pct=True).values
        wn = np.zeros(len(pr))
        for idx in w["G"]:
            wn[idx[np.argsort(-w["y"][idx], kind="stable")[:max(1, int(len(idx) * 0.1))]]] = 1
        pct.append(pr); win.append(wn)
    raw_b, cal_b, base_b, probs, outs = [], [], [], [], []
    for k in range(1, 7):
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(np.concatenate(pct[:k]), np.concatenate(win[:k]))
        pk = iso.predict(pct[k])
        raw_b.append(np.mean((pct[k] - win[k]) ** 2)); cal_b.append(np.mean((pk - win[k]) ** 2))
        base_b.append(np.mean((0.1 - win[k]) ** 2)); probs.append(pk); outs.append(win[k])
    pr_, ou = np.concatenate(probs), np.concatenate(outs)
    lines += [f"W={Wd}: Brier constant 10% {np.mean(base_b):.4f}, raw percentile {np.mean(raw_b):.4f}, "
              f"calibrated {np.mean(cal_b):.4f} ({100 * (1 - np.mean(cal_b) / np.mean(base_b)):.1f}% better than constant).", "",
              "| predicted P(winner) | articles | actual winner rate |", "|---|---|---|"]
    for lo_, hi_ in ((0, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.2), (0.2, 0.3), (0.3, 1.01)):
        m = (pr_ >= lo_) & (pr_ < hi_)
        if m.sum():
            lines.append(f"| {lo_:.2f}-{min(hi_, 1):.2f} (mean {pr_[m].mean():.3f}) | {int(m.sum())} | {ou[m].mean():.3f} |")
    lines.append("")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
