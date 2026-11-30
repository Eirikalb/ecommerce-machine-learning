"""E135: buyer plus model as a stock policy. The buyer's call is proxied by H&M's store rollout (E96).

Usage: python policy_sim.py <out markdown> <full H&M data dir> <channel dump dir> <label>=<pattern> [...]
       [replica <label>=<plan dir>:<replica data dir> ...]
  <pattern> e.g. nohm_k0_w{}.npz: full-H&M window_dump.py outputs with store_early / y_store_7_20 / y_online.
  After the word 'replica': plan_dump.py dirs (plan0..6.npz) of the Villoid replica. Their launches get the rollout
  flag of the same article in the full-H&M dump of the same window (first pattern given).

THE BUYER'S CALL IS A PROXY. H&M's rollout (online-only in days 1-3, first store sale in days 7-20) is a
distribution decision made with up to 20 days of sales, not a buy. Here the buyer is given that call already at the
pre-buy and at the day-2 reorder, which flatters the buyer. Launches: online-only in days 1-3 (where the call is
defined), scored departments with 10+ such launches. Outcome: online units in weeks 2-8 with each launch's own weekly
online sales, so store sales the rollout itself created do not count. The replica is online-only anyway.

Set-up A (department totals right for every policy; the budget is held fixed). Price 1, unit cost 0.365, outlet
0.20 (Villoid's calibrated cost). 2-week supplier: 90% pre-buy, reorder at day 2 lands in week 3; 4-week: 100% pre-buy.
  counting  even pre-buy; reorder by 2-day units (the rule of thumb, the reference)
  (a) model  pre-buy split by the W=0 forecast; reorder by Poisson CR 0.6 shortfall around the day-2 forecast
  (b) buyer  weight R for a flagged launch and 1 otherwise; pre-buy by that weight, reorder by weight x 2-day units.
             R = mean outcome of flagged / unflagged launches on the other 6 windows (no test-window tuning)
  (c) second opinion  the model's quantities, but a flagged launch gets at least the buyer's; the unflagged are
             scaled down so the department total is unchanged
  (d) either  every launch gets the larger of the model's and the buyer's quantity, all scaled to the department total
Margin as % of the best possible (0.635 x units); gains in points vs counting; where it wins: margin by segment
(buyer-flagged / model top 15% by day-2 forecast within department, both, neither) as points of the total max.
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import poisson

OUT, DATA, CHDIR = sys.argv[1:4]
args = sys.argv[4:]
cut = args.index("replica") if "replica" in args else len(args)
FULL = [a.split("=", 1) for a in args[:cut]]
REP = [a.split("=", 1) for a in args[cut + 1:]]
COST, SALV, CR, MIN = 0.365, 0.20, 0.6, 10
LEADS = [("2 weeks", 0.9, 3), ("4 weeks", 1.0, 99)]
POL = ["counting", "(a) model", "(b) buyer", "(c) second opinion", "(d) either"]


def split(t, w):
    w = np.clip(np.asarray(w, float), 0, None)
    w = w if w.sum() > 0 else np.ones(len(w))
    return t * w / w.sum()


def margin(D, I, R, arrive):
    rem, sold = I.copy(), np.zeros(len(I))
    for wk in range(1, D.shape[1] + 1):
        if wk == arrive:
            rem = rem + R
        x = np.minimum(rem, D[:, wk - 1])
        sold += x
        rem -= x
    return sold + SALV * rem - COST * (I + R)


def fixed_total(q, total, keep=None):
    """scale q to the total; entries in keep stay as they are and the rest absorb the difference"""
    q = np.asarray(q, float).copy()
    if keep is None or not keep.any():
        return split(total, q)
    rest = total - q[keep].sum()
    if rest <= 0:
        return split(total, np.where(keep, q, 0))
    q[~keep] = split(rest, q[~keep])
    return q


def weekly_counts(data, ids, online_only):
    cols = ["t_dat", "article_id"] + (["sales_channel_id"] if online_only else [])
    tb = pq.read_table(os.path.join(data, "transactions.parquet"), columns=cols)
    a = tb.column("article_id").to_numpy()
    keep = np.isin(a, np.asarray(sorted(ids), dtype=a.dtype))
    d = tb.column("t_dat").to_numpy()[keep].astype("datetime64[D]").astype(np.int64)
    ch = tb.column("sales_channel_id").to_numpy()[keep] if online_only else None
    a = a[keep]
    del tb
    fd = pd.Series(d).groupby(a).min()                 # first sale, all channels
    aw = (d - fd.reindex(a).values) // 7
    m = (aw >= 1) & (aw <= 7) & ((ch == 2) if online_only else True)
    return (pd.DataFrame({"a": a[m], "w": aw[m]}).groupby(["a", "w"]).size().unstack(fill_value=0)
            .reindex(columns=range(1, 8), fill_value=0))


def run(sets, wk):
    """sets: list of (window, ids, y, grp, p0, p2, naive2, flag). Returns per-launch margins per policy and lead."""
    Rw = {}
    for w, ids, y, grp, *_ , flag in sets:
        Rw[w] = (y[flag].sum(), flag.sum(), y[~flag].sum(), (~flag).sum())
    rows = []
    for w, ids, y, grp, p0, p2, n2, flag in sets:
        o = [v for k, v in Rw.items() if k != w]
        R = (sum(x[0] for x in o) / max(sum(x[1] for x in o), 1)) / (sum(x[2] for x in o) / max(sum(x[3] for x in o), 1))
        Yw = wk.reindex(ids).fillna(0).values.astype(float)
        tot = Yw.sum(1)
        D = np.where(tot[:, None] > 0, y[:, None] * Yw / np.maximum(tot, 1)[:, None], y[:, None] / 7)
        for g in np.unique(grp):
            i = np.where(grp == g)[0]
            if len(i) < MIN:
                continue
            V, k = y[i].sum(), max(1, int(round(0.15 * len(i))))
            mtop = np.zeros(len(i), bool)
            mtop[np.argsort(-p2[i], kind="stable")[:k]] = True
            fl = flag[i]
            wb = np.where(fl, R, 1.0)
            for lab, fv, arr in LEADS:
                P = fv * V
                Q = (1 - fv) * V
                pre = {"counting": split(P, np.ones(len(i))), "(a) model": split(P, np.expm1(p0[i])),
                       "(b) buyer": split(P, wb)}
                sh = np.maximum(poisson.ppf(CR, np.maximum(split(V, np.exp(p2[i])), 1e-6)) - pre["(a) model"], 0)
                reo = {"counting": split(Q, n2[i]), "(a) model": split(Q, sh if sh.sum() > 0 else np.exp(p2[i])),
                       "(b) buyer": split(Q, wb * np.maximum(n2[i], 0.5))}
                for d_ in (pre, reo):
                    tot_ = P if d_ is pre else Q
                    d_["(c) second opinion"] = fixed_total(np.where(fl, np.maximum(d_["(a) model"], d_["(b) buyer"]),
                                                                    d_["(a) model"]), tot_, keep=fl)
                    d_["(d) either"] = fixed_total(np.maximum(d_["(a) model"], d_["(b) buyer"]), tot_)
                seg = np.where(fl & mtop, "both", np.where(fl, "buyer only", np.where(mtop, "model only", "neither")))
                for pol in POL:
                    mg = margin(D[i], pre[pol], reo[pol], arr)
                    rows.append(pd.DataFrame({"window": w, "lead": lab, "policy": pol, "seg": seg, "margin": mg,
                                              "max": (1 - COST) * D[i].sum(1)}))
        rows.append(pd.DataFrame({"window": [w], "lead": ["R"], "policy": ["R"], "seg": ["R"], "margin": [R],
                                  "max": [0.0]}))
    return pd.concat(rows, ignore_index=True)


def summarise(T, title, nsets=1):
    lines = [f"### {title}", ""]
    Rs = T[T["lead"] == "R"]["margin"]
    T = T[T["lead"] != "R"]
    lines += [f"Buyer depth R (flagged / unflagged outcome, other windows): {Rs.min():.1f}-{Rs.max():.1f}. "
              f"Flagged by the buyer: {100 * T[(T['policy'] == 'counting') & T['seg'].isin(['both', 'buyer only'])].shape[0] / max(T[T['policy'] == 'counting'].shape[0], 1):.0f}% of launches.", "",
              "| policy | 2 weeks: margin, % of max | gain vs counting | windows ahead of (a) | 4 weeks: margin | gain vs counting | windows ahead of (a) |",
              "|---|---|---|---|---|---|---|"]
    tab = T.groupby(["lead", "policy", "window"])[["margin", "max"]].sum()
    pct = 100 * tab["margin"] / tab["max"]
    for pol in POL:
        cells = []
        for lab, _, _ in LEADS:
            p = pct.loc[lab, pol]
            c = pct.loc[lab, "counting"]
            a = pct.loc[lab, "(a) model"]
            tot = T[(T["lead"] == lab) & (T["policy"] == pol)]
            totc = T[(T["lead"] == lab) & (T["policy"] == "counting")]
            m = 100 * tot["margin"].sum() / tot["max"].sum()
            mc = 100 * totc["margin"].sum() / totc["max"].sum()
            ahead = "–" if pol == "(a) model" else f"{int((p - a > 0).sum())}/{len(p)}"
            cells += [f"{m:.1f}%", f"{m - mc:+.2f}", ahead]
        lines.append(f"| {pol} | " + " | ".join(cells) + " |")
    lines += ["", "Where each policy wins: margin by segment, points of the whole max, minus the model alone (a):", "",
              "| lead | segment | share of launches | share of the max | (b) buyer - (a) | (c) second opinion - (a) | (d) either - (a) |",
              "|---|---|---|---|---|---|---|"]
    for lab, _, _ in LEADS:
        L = T[T["lead"] == lab]
        mx = L[L["policy"] == "counting"]["max"].sum()
        nl = (L["policy"] == "counting").sum()
        g = L.groupby(["seg", "policy"])["margin"].sum().unstack()
        for s in ("both", "buyer only", "model only", "neither"):
            if s not in g.index:
                continue
            Ls = L[(L["policy"] == "counting") & (L["seg"] == s)]
            lines.append(f"| {lab} | {s} | {100 * len(Ls) / nl:.0f}% | {100 * Ls['max'].sum() / mx:.0f}% | "
                         + " | ".join(f"{100 * (g.loc[s, p] - g.loc[s, '(a) model']) / mx:+.2f}"
                                      for p in ("(b) buyer", "(c) second opinion", "(d) either")) + " |")
    return lines + [""]


lines = ["# E135: buyer plus model as a stock policy (the buyer's call proxied by H&M's store rollout)", "",
         "**The rollout is a proxy for a buyer decision.** It is H&M's call to put an online launch into stores, made "
         "with up to 20 days of sales. Here it is handed to the buyer at the pre-buy and day-2 reorder, which flatters "
         "the buyer. Launches online-only in days 1-3; outcome online units weeks 2-8, own weekly online sales; "
         "department totals right for every policy; cost 0.365, outlet 0.20.", ""]
flags = {}
chpat = FULL[0][1]
for w in range(7):
    z = np.load(os.path.join(CHDIR, chpat.format(w)), allow_pickle=True)
    flags[w] = pd.DataFrame({"online_early": z["store_early"] == 0, "flag": (z["store_early"] == 0) & (z["y_store_7_20"] > 0)},
                            index=z["ids"])
# ---- full H&M
ids_all = set()
Z = {}
for lab, pat in FULL:
    for w in range(7):
        z = dict(np.load(os.path.join(CHDIR, pat.format(w)), allow_pickle=True))
        Z[(lab, w)] = z
        ids_all |= set(z["ids"][z["scored"]].tolist())
wk = weekly_counts(DATA, ids_all, online_only=True)
lines += ["## 1. Full H&M (7 windows)", ""]
for lab, pat in FULL:
    sets = []
    for w in range(7):
        z = Z[(lab, w)]
        m = z["scored"] & (z["store_early"] == 0)
        flag = (z["y_store_7_20"] > 0)[m]
        sets.append((w, z["ids"][m], z["y_online"][m].astype(float), np.asarray(z["grp"])[m], z["p0"][m], z["p2"][m],
                     z["naive2"][m].astype(float), flag))
    lines += summarise(run(sets, wk), f"{lab} model, full H&M")
# ---- replica
if REP:
    lines += ["## 2. Villoid replica (5 samples; the rollout flag of the same article on full H&M)", ""]
    for lab, spec in REP:
        allT = []
        for si, sp in enumerate(spec.split("+")):
            D_, data = sp.split(":")
            zs = [dict(np.load(os.path.join(D_, f"plan{w}.npz"), allow_pickle=True)) for w in range(7)]
            wk_r = weekly_counts(os.path.expanduser(data), set(np.concatenate([q["ids"][q["scored"]] for q in zs]).tolist()),
                                 online_only=False)
            sets = []
            for w, q in enumerate(zs):
                fw = flags[w].reindex(q["ids"])
                m = np.asarray(q["scored"], bool) & fw["online_early"].fillna(False).values.astype(bool)
                sets.append((w, q["ids"][m], q["y"][m].astype(float), np.asarray(q["grp"])[m], q["p0"][m], q["p2"][m],
                             q["naive2"][m].astype(float), fw["flag"].fillna(False).values.astype(bool)[m]))
            T = run(sets, wk_r)
            T["window"] = T["window"] + 10 * si
            allT.append(T)
        lines += summarise(pd.concat(allT, ignore_index=True), f"{lab} model, replica, 5 samples pooled (35 sample-windows)")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
