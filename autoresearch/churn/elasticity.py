"""C80: markdown elasticity by department and price band (the notebook's section 6 event study, per department).

Online sales, weekly article panel (zero weeks filled, price forward-filled, full price = running maximum). Event:
an article's first price cut of 10% or more below its running full price, held two weeks in a row, after at least
4 weeks on sale. Per event, a difference in differences over two weeks before (w-2, w-1) and two weeks after (w, w+1):
  did = log((after + 0.5) / (before + 0.5)) - log(control after / control before)
after = weeks w+1, w+2 (the cut week w is left out: a cut is only observable in a week with a sale, so including w
would add at least one unit to every 'after' by construction, a large fake lift for slow sellers). The control =
all articles of the same department alive over w-2 .. w+2 and not cut in those weeks.
Elasticity of a group = the slope of did on log(1 - depth) through the origin (robust HC0 standard error).
Departments are shrunk toward the pooled value by empirical Bayes (DerSimonian-Laird between-department variance),
with 90% intervals. Elastic: shrunk |e| > 1.5; inelastic: |e| < 1 (a markdown lowers revenue).

usage: elasticity.py [--data hm|villoid] [--out analysis_elasticity.md]
Writes .cache/elasticity_<data>.json (department code -> shrunk elasticity) for markdown_sim.py.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def slope(did, x):
    """OLS through the origin of did on x, HC0 standard error."""
    sxx = (x * x).sum()
    e = (x * did).sum() / sxx
    r = did - e * x
    return e, np.sqrt((x * x * r * r).sum()) / sxx


def build_events(tx, aid, dept_of, min_span=12):
    on = tx.ch == 2
    ai = np.searchsorted(aid, tx.art[on])
    wk = tx.day[on].astype(np.int64) // 7
    pr = tx.price[on]
    nw = int(wk.max()) + 1
    key = ai.astype(np.int64) * nw + wk
    o = np.lexsort((pr, key))
    key, prs = key[o], pr[o]
    st = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    cnt = np.diff(np.r_[st, len(key)])
    ka, kw = key[st] // nw, key[st] % nw
    med = prs[st + (cnt - 1) // 2]
    arts, inv = np.unique(ka, return_inverse=True)
    U = np.zeros((len(arts), nw), np.float32)
    P = np.full((len(arts), nw), np.nan, np.float32)
    U[inv, kw] = cnt
    P[inv, kw] = med
    first = np.argmax(~np.isnan(P), axis=1)
    last = nw - 1 - np.argmax(~np.isnan(P[:, ::-1]), axis=1)
    keep = last - first >= min_span - 1
    arts, U, P, first, last = arts[keep], U[keep], P[keep], first[keep], last[keep]
    # forward-fill price, running full price
    for w in range(1, nw):
        m = np.isnan(P[:, w])
        P[m, w] = P[m, w - 1]
    F = np.fmax.accumulate(np.nan_to_num(P, nan=0), axis=1)
    alive = (np.arange(nw)[None, :] >= first[:, None]) & (np.arange(nw)[None, :] <= last[:, None])
    cut = alive & (P <= 0.90 * F) & (F > 0)
    dept = dept_of[arts]
    nd = int(dept_of.max()) + 1
    # control sums per department and event week w: alive over w-2..w+1 and not cut in those weeks
    Sb = np.zeros((nd, nw))
    Sa = np.zeros((nd, nw))
    for w in range(2, nw - 2):
        m = alive[:, w - 2] & alive[:, w + 2] & ~cut[:, w - 2:w + 3].any(1)
        Sb[:, w] = np.bincount(dept[m], weights=U[m, w - 2] + U[m, w - 1], minlength=nd)
        Sa[:, w] = np.bincount(dept[m], weights=U[m, w + 1] + U[m, w + 2], minlength=nd)
    # first sustained cut after 4 weeks on sale
    start = cut[:, 1:-1] & cut[:, 2:] & ~cut[:, :-2]                 # columns map to weeks 1 .. nw-2
    ev = []
    for i in np.nonzero(start.any(1))[0]:
        ws = np.nonzero(start[i])[0] + 1
        ws = ws[(ws - first[i] >= 4) & (ws - 2 >= first[i]) & (ws + 2 <= last[i])]
        if len(ws) and not cut[i, first[i]:ws[0]].any():
            w = int(ws[0])
            d = int(dept[i])
            if Sb[d, w] > 0 and Sa[d, w] > 0:
                # after = weeks w+1, w+2: the event week is skipped, because a cut is only seen in a week with a sale
                ub, ua = U[i, w - 2] + U[i, w - 1], U[i, w + 1] + U[i, w + 2]
                ev.append((int(arts[i]), d, w, float(1 - P[i, w] / F[i, w]), float(ub), float(ua),
                           float(np.log((ua + 0.5) / (ub + 0.5)) - np.log(Sa[d, w] / Sb[d, w])), float(F[i, w])))
    return ev


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="hm", choices=["hm", "villoid"])
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    if x.data == "villoid":
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
    tx = cp._load("full")
    art = cp._articles().sort_values("article_id")
    aid = art.article_id.values.astype(np.int64)
    cats = art.department_no.astype("category")
    dept_of = cats.cat.codes.values.astype(np.int64)
    dname = dict(zip(dept_of, (art.department_name + " (" + art.index_group_name + ")").values))
    ev = build_events(tx, aid, dept_of)
    E = np.array([e[1:] for e in ev], dtype=np.float64)              # dept, week, depth, ub, ua, did, full
    d_, depth, ub, did, full = E[:, 0].astype(int), E[:, 2], E[:, 3], E[:, 5], E[:, 6]
    xx = np.log(1 - depth)
    e_pool, se_pool = slope(did, xx)
    lab = "Villoid replica" if x.data == "villoid" else "H&M"
    say(f"# C80: markdown elasticity by department ({lab})\n")
    say(f"{len(ev):,} first markdowns (≥ 10% below the running full price for two weeks, after ≥ 4 weeks on sale; "
        f"online sales), median depth {np.median(depth):.0%}, median {np.median(ub):.0f} units in the two weeks "
        f"before. Difference in differences against uncut articles of the same department, weeks −2..−1 vs +1..+2 "
        "(the cut week itself is left out: a cut can only be seen in a week with a sale, so counting that week would "
        "add at least one unit to every 'after' by construction).\n")
    say(f"**Pooled elasticity {e_pool:.2f}** (90% interval {e_pool - 1.645 * se_pool:.2f} to "
        f"{e_pool + 1.645 * se_pool:.2f}); the notebook's event study (weeks 0–3 vs −1, fixed effects): −1.06.\n")
    ua_ = E[:, 4]
    ctrl = did - np.log((ua_ + 0.5) / (ub + 0.5))                        # = -log(control after / before)
    rob = [("smoothing +1 instead of +0.5", np.log((ua_ + 1) / (ub + 1)) + ctrl, np.ones(len(did), bool)),
           ("only events with 5+ units in the two weeks before", did, ub >= 5),
           ("the notebook's transform: log(1 + weekly units)", np.log1p(ua_ / 2) - np.log1p(ub / 2) + ctrl,
            np.ones(len(did), bool))]
    say("Robustness of the pooled value: " + "; ".join(
        f"{nm} {slope(v[m], xx[m])[0]:.2f}" for nm, v, m in rob) + ". With one or two units a week, log(1 + units) "
        "compresses proportional changes (1 → 2 units counts as +0.41 instead of +0.69), which pulls the notebook's "
        "estimate towards zero.\n")
    # per department
    deps = []
    for d in np.unique(d_):
        m = d_ == d
        if m.sum() < 5:
            continue
        e, se = slope(did[m], xx[m])
        deps.append((d, int(m.sum()), e, max(se, 1e-6)))
    D = np.array([(e, se) for _, _, e, se in deps])
    w = 1 / D[:, 1] ** 2
    ebar = (w * D[:, 0]).sum() / w.sum()
    Q = (w * (D[:, 0] - ebar) ** 2).sum()
    tau2 = max(0.0, (Q - (len(D) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    post_w = w + (1 / tau2 if tau2 > 0 else 1e12)
    shrunk = (w * D[:, 0] + (ebar / tau2 if tau2 > 0 else ebar * 1e12)) / post_w
    post_sd = 1 / np.sqrt(post_w)
    order = np.argsort(shrunk)
    n_el, n_in = int((np.abs(shrunk) > 1.5).sum()), int((np.abs(shrunk) < 1).sum())
    n_el_sure = int((shrunk + 1.645 * post_sd < -1.5).sum())
    n_in_sure = int((shrunk - 1.645 * post_sd > -1).sum())
    say(f"## Departments ({len(deps)} with ≥ 5 events)\n")
    say(f"Between-department spread τ = {np.sqrt(tau2):.2f} around {ebar:.2f}. Elastic (shrunk |e| > 1.5): {n_el} "
        f"departments ({n_el_sure} with the 90% interval beyond −1.5); inelastic (|e| < 1): {n_in} ({n_in_sure} with "
        f"the interval above −1). Departments with ≥ 30 events: {int(sum(n >= 30 for _, n, _, _ in deps))}.\n")
    say("| department | events | raw elasticity (s.e.) | shrunk, 90% interval |\n|---|---|---|---|")
    show = list(order[:10]) + list(order[-10:])
    for j in show:
        d, n, e, se = deps[j]
        say(f"| {dname.get(d, d)} | {n} | {e:.2f} ({se:.2f}) | **{shrunk[j]:.2f}** [{shrunk[j] - 1.645 * post_sd[j]:.2f}, "
            f"{shrunk[j] + 1.645 * post_sd[j]:.2f}] |")
    say("\n(The 10 most and the 10 least elastic departments after shrinkage.)\n")
    # price bands: quartiles of the full price at the cut
    q = np.quantile(full, [0.25, 0.5, 0.75])
    band = np.digitize(full, q)
    say("## Price bands (quartiles of the article's full price)\n")
    say("| band | events | median depth | elasticity, 90% interval |\n|---|---|---|---|")
    for b, nm in enumerate(("lowest quarter", "second", "third", "highest quarter")):
        m = band == b
        e, se = slope(did[m], xx[m])
        say(f"| {nm} | {int(m.sum()):,} | {np.median(depth[m]):.0%} | {e:.2f} [{e - 1.645 * se:.2f}, {e + 1.645 * se:.2f}] |")
    # depth bands
    say("\n## Depth of the cut\n")
    say("| depth | events | elasticity, 90% interval |\n|---|---|---|")
    for lo, hi in ((0.10, 0.20), (0.20, 0.35), (0.35, 0.50), (0.50, 1.0)):
        m = (depth >= lo) & (depth < hi)
        if m.sum() >= 5:
            e, se = slope(did[m], xx[m])
            say(f"| {lo:.0%}–{hi:.0%} | {int(m.sum()):,} | {e:.2f} [{e - 1.645 * se:.2f}, {e + 1.645 * se:.2f}] |")
    json.dump({"pooled": e_pool, "tau": float(np.sqrt(tau2)), "dept": {str(int(deps[j][0])): float(shrunk[j])
                                                                      for j in range(len(deps))},
               "dept_sd": {str(int(deps[j][0])): float(post_sd[j]) for j in range(len(deps))},
               "dept_n": {str(int(deps[j][0])): deps[j][1] for j in range(len(deps))},
               "did_sd": float(np.std(did)), "median_units_before": float(np.median(ub))},
              open(os.path.join(HERE, ".cache", f"elasticity_{x.data}.json"), "w"))
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
