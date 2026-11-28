"""C82: how big must a randomized markdown test be to estimate one department's elasticity within +-0.3?

Design: in one department, randomize live articles into a treated half (marked down by m for K weeks) and a control
half (full price). Elasticity estimate = log(treated units / control units) / log(1 - m), either
  simple    comparing the two arms over the K test weeks; article-to-article differences in demand add variance
            (2 CV^2 / n, CV = spread of articles' mean weekly units)
  pre/post  a difference in differences with K weeks before the test as each arm's baseline, which removes most of
            the article differences; what remains is count noise
Count noise: weekly units per article are overdispersed Poisson (variance = phi x mean; phi from week-to-week
changes, so the life-cycle curve does not count as noise), so
  Var(log ratio) ~ phi (1/U_T + 1/U_C [+ 1/U_Tpre + 1/U_Cpre])  with U = units in each arm and period.
Required: 1.645 x SE(e) <= 0.3 (a 90% interval of +-0.3), true elasticity -1.4 (pooled), m = 30% or 40%.
Volumes from the Villoid replica (and H&M for comparison): per department, live articles per week, mean weekly
units per live article, phi and CV; reported for the median department and the largest. A Monte-Carlo check
(negative-binomial draws) confirms the formula for the median department.

usage: pricetest.py [--out analysis_pricetest.md]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

OUT = []
Z90 = 1.645
E_TRUE = -1.4


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def dept_stats(tx, aid, dept_of, lo, hi):
    """Per department over weeks [lo, hi): live articles per week, units per live article-week, phi, CV."""
    ai = np.searchsorted(aid, tx.art)
    wk = tx.day.astype(np.int64) // 7
    first = np.full(len(aid), 1 << 20, np.int64)
    last = np.full(len(aid), -1, np.int64)
    np.minimum.at(first, ai, wk)
    np.maximum.at(last, ai, wk)
    m = (wk >= lo) & (wk < hi)
    nw = hi - lo
    key = ai[m] * nw + (wk[m] - lo)
    U = np.bincount(key, minlength=len(aid) * nw).reshape(len(aid), nw).astype(np.float64)
    W = np.arange(lo, hi)
    alive = (first[:, None] <= W[None, :]) & (last[:, None] >= W[None, :])
    out = {}
    for d in np.unique(dept_of):
        r = np.nonzero(dept_of == d)[0]
        al = alive[r]
        n_live = al.sum(0).mean()
        if n_live < 4:
            continue
        u = U[r][al]
        lam = u.mean()
        if lam <= 0:
            continue
        # week-to-week overdispersion (consecutive-week changes, so the slow life-cycle curve is not counted as
        # noise) and the between-article spread of mean weekly units
        per_art = [U[i][alive[i]] for i in r if alive[i].sum() >= 4]
        d2 = np.concatenate([np.diff(x) ** 2 / 2 for x in per_art]) if per_art else np.array([lam])
        means = np.array([x.mean() for x in per_art]) if per_art else np.array([lam])
        out[int(d)] = dict(n=n_live, lam=lam, phi=max(d2.mean() / max(lam, 1e-9), 1.0),
                           cv=means.std() / max(means.mean(), 1e-9), units=lam * n_live)
    return out


def required(st, m, design):
    """Article-weeks (n per arm x K) and weeks K if the department's live articles are split in two."""
    L = (1 - m) ** E_TRUE
    target_var = (0.3 / Z90 * abs(np.log(1 - m))) ** 2               # Var(log ratio) allowed
    n = st["n"] / 2
    for K in range(1, 105):
        uc = n * K * st["lam"]
        ut = uc * L
        v = st["phi"] * (1 / uc + 1 / ut)
        if design == "pre/post":
            v += st["phi"] * (1 / uc + 1 / uc)                        # the two arms' pre periods (K weeks each)
        else:
            v += 2 * st["cv"] ** 2 / n
        if v <= target_var:
            return K, n
    return None, n


def simulate(st, m, K, design, reps=2000, rng=None):
    """Monte-Carlo half-width of the 90% interval of the elasticity estimate (negative-binomial weekly units)."""
    n = int(round(st["n"] / 2))
    L = (1 - m) ** E_TRUE
    est = []
    shape_art = 1 / max(st["cv"] ** 2, 1e-6)
    for _ in range(reps):
        mu = rng.gamma(shape_art, st["lam"] / shape_art, size=2 * n)   # article mean weekly units
        # NB size so that the aggregated overdispersion sum(var) / sum(mean) equals phi across heterogeneous articles
        r = st["lam"] * (1 + st["cv"] ** 2) / max(st["phi"] - 1, 1e-6)

        def draw(mean):
            if st["phi"] <= 1.0001:
                return rng.poisson(mean)
            return rng.negative_binomial(r, r / (r + mean))
        post = draw(np.repeat(mu, K) * np.r_[np.full(n * K, L), np.ones(n * K)]).reshape(2 * n, K).sum(1)
        t, c = post[:n].sum() + 0.5, post[n:].sum() + 0.5
        lr = np.log(t / c)
        if design == "pre/post":
            pre = draw(np.repeat(mu, K)).reshape(2 * n, K).sum(1)
            lr -= np.log((pre[:n].sum() + 0.5) / (pre[n:].sum() + 0.5))
        est.append(lr / np.log(1 - m))
    est = np.array(est)
    return (np.quantile(est, 0.95) - np.quantile(est, 0.05)) / 2


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    rng = np.random.default_rng(0)
    res = {}
    for data in ("villoid", "hm"):
        if data == "villoid":
            cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
            cp.CACHE = os.path.join(HERE, ".cache", "villoid")
        else:
            cp.DATA = os.path.expanduser("~/.cache/hm")
            cp.CACHE = os.path.join(HERE, ".cache")
        tx = cp._load("full")
        if data == "hm":                                                  # online only, as the elasticity study
            from churn_prepare import Tx
            k = tx.ch == 2
            tx = Tx(**{c: getattr(tx, c)[k] for c in Tx.COLS})
        art = cp._articles().sort_values("article_id")
        aid = art.article_id.values.astype(np.int64)
        dept_of = art.department_no.astype("category").cat.codes.values.astype(np.int64)
        res[data] = dept_stats(tx, aid, dept_of, cp.day("2019-09-19") // 7, cp.day("2020-09-17") // 7)
        print(f"  {data}: {len(res[data])} departments", flush=True)
    say("# C82: sizing a randomized markdown test\n")
    say(f"Goal: one department's elasticity within ±0.3 (90% interval), true value {E_TRUE} (pooled). Half the "
        "department's live articles are marked down, half stay at full price. Volumes over the last year of data "
        "(online).\n")
    for data, lab in (("villoid", "Villoid replica"), ("hm", "H&M online")):
        S = res[data]
        units = np.array([s["units"] for s in S.values()])
        order = np.argsort(units)
        picks = {"median department": list(S)[order[len(order) // 2]], "75th percentile": list(S)[order[int(0.75 * len(order))]],
                 "largest department": list(S)[order[-1]]}
        say(f"## {lab}\n")
        say("| department | live articles per week | units per article and week | overdispersion φ | spread of articles "
            "(CV) | weeks needed, 30% off: simple / pre-post | weeks, 40% off: simple / pre-post |")
        say("|---|---|---|---|---|---|---|")
        for nm, d in picks.items():
            s = S[d]
            cells = []
            for m in (0.30, 0.40):
                ks = [required(s, m, ds)[0] for ds in ("simple", "pre/post")]
                cells.append(" / ".join("never" if k is None else f"{k}" for k in ks))
            say(f"| {nm} | {s['n']:.0f} | {s['lam']:.2f} | {s['phi']:.1f} | {s['cv']:.2f} | {cells[0]} | {cells[1]} |")
        d = picks["median department"]
        s = S[d]
        k, _ = required(s, 0.30, "pre/post")
        if k:
            hw = simulate(s, 0.30, k, "pre/post", rng=rng)
            say(f"\nMonte-Carlo check (median department, 30% off, pre/post, {k} weeks): 90% half-width {hw:.2f} "
                "(target 0.30).\n")
        else:
            say("\nThe median department never gets there, so the Monte-Carlo check is run on H&M below.")
        # what a whole-assortment test needs: pool departments
        say(f"\nShare of departments where a pre/post test at 30% off reaches ±0.3 within 8 weeks: "
            f"{np.mean([(required(s, 0.30, 'pre/post')[0] or 999) <= 8 for s in S.values()]):.0%}; within 26 weeks: "
            f"{np.mean([(required(s, 0.30, 'pre/post')[0] or 999) <= 26 for s in S.values()]):.0%}.\n")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
