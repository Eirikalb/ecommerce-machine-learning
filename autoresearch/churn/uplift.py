"""C102 (SIMULATION): targeting by uplift against targeting by risk, on the Villoid replica.

For the active base at each of the six test dates: q = the churn model's P(churn) (taken as the truth), v = the
value of keeping a customer = trailing-180-day spend x 56/180 (EUR 409 per data unit), margin 50%. A message
raises the 56-day return probability by tau = a g(q) u, with u ~ lognormal (mean 1, sd of log 0.5) for
responsiveness nothing observed explains, a set so that the base's mean tau is 3 points, and tau kept within the
probability range. Shapes g(q):
  mid-risk        4 q (1 - q): the undecided move most, sure churners and sure stayers not at all
  risk            q: the more at risk, the more a message helps (where ranking by risk is right)
  sleeping dogs   4 q (1 - q) - 0.6 (1 - q)^3: mid-risk, and a message puts off the most loyal
Lists: the top 10% of the base by P(churn), by expected lost value (q v), by the best any model on (q, v) could do
(E[tau | q] v) and by the true uplift value (tau v). Contribution per 1,000 contacts = sum(tau v) x margin / k x 1,000.
Learning uplift: each wave randomises the whole base 50/50 (once every 4 weeks, the 28-day cap); outcomes are
Bernoulli(1 - q + tau x treated). After n waves, two estimators: 30 cells (q decile x v tercile, treated minus
control) and a linear-probability model quadratic in q with a treatment interaction. They rank by estimated
uplift x v. 10 simulation seeds per date. The same customers recur in every wave with independent outcomes, which
flatters learning: the waves needed are a lower bound.

usage: uplift.py [--out analysis_uplift.md]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

from case_data import save  # noqa: E402

EUR, MARGIN, MEAN_TAU, SIG = 409.0, 0.5, 0.03, 0.5
SHAPES = {"mid-risk": lambda q: 4 * q * (1 - q), "risk": lambda q: q,
          "sleeping dogs": lambda q: 4 * q * (1 - q) - 0.6 * (1 - q) ** 3}
WAVES = (1, 2, 4, 8, 16, 32, 64)
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def contrib(sel, tau, v):
    return float((tau[sel] * v[sel]).sum() * MARGIN / len(sel) * 1000)


def top(score, k):
    return np.argsort(-score, kind="mergesort")[:k]


def learn(q, v, tau, n, rng):
    N = len(q)
    nT = rng.binomial(n, 0.5, N)
    nC = n - nT
    rT = rng.binomial(nT, np.clip(1 - q + tau, 0, 1))
    rC = rng.binomial(nC, 1 - q)
    # cells: q decile x v tercile
    qb = np.digitize(q, np.quantile(q, np.linspace(0.1, 0.9, 9)))
    vb = np.digitize(v, np.quantile(v, [1 / 3, 2 / 3]))
    c = qb * 3 + vb
    sT = np.bincount(c, weights=rT, minlength=30)
    nTc = np.bincount(c, weights=nT, minlength=30)
    sC = np.bincount(c, weights=rC, minlength=30)
    nCc = np.bincount(c, weights=nC, minlength=30)
    cell = np.where((nTc > 0) & (nCc > 0), sT / np.maximum(nTc, 1) - sC / np.maximum(nCc, 1), 0.0)
    # weighted least squares: ret = b0 + b1 q + b2 q^2 + T (c0 + c1 q + c2 q^2)
    q2 = q * q
    X = np.vstack([np.column_stack([np.ones(N), q, q2, np.ones(N), q, q2]),
                   np.column_stack([np.ones(N), q, q2, np.zeros(N), np.zeros(N), np.zeros(N)])])
    w = np.r_[nT, nC].astype(np.float64)
    yb = np.r_[np.where(nT > 0, rT / np.maximum(nT, 1), 0), np.where(nC > 0, rC / np.maximum(nC, 1), 0)]
    Xw = X * w[:, None]
    beta = np.linalg.lstsq(Xw.T @ X + 1e-9 * np.eye(6), Xw.T @ yb, rcond=None)[0]
    par = beta[3] + beta[4] * q + beta[5] * q2
    return cell[c], par


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="")
    a.add_argument("--sample", type=int, default=0, help="C105: replica sample ~/.cache/hm_villoid_s<n>")
    x = a.parse_args()
    cp._watchdog(585)
    suf = "" if x.sample == 0 else f"_s{x.sample}"
    cp.DATA = os.path.expanduser(f"~/.cache/hm_villoid{suf}")
    cp.CACHE = os.path.join(HERE, ".cache", f"villoid{suf}")
    tag = f"villoid{suf}"
    tx = cp._load("full")
    acc = {}
    for d in cp.TEST_DATES:
        T = cp.day(d)
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"{tag}_full_{d}_s0.npz"))
        ids, q = z["ids"], np.clip(z["p_final"].astype(np.float64), 1e-4, 1 - 1e-4)
        v = cp.trailing_spend(tx, T, ids).astype(np.float64) * EUR * cp.HORIZON / cp.LOOKBACK
        k = int(np.ceil(0.10 * len(ids)))
        for sname, g in SHAPES.items():
            for seed in range(10):
                rng = np.random.default_rng(seed * 100 + cp.TEST_DATES.index(d))
                u = rng.lognormal(-SIG ** 2 / 2, SIG, len(q))
                base = g(q) * u
                aa = MEAN_TAU / base.mean()
                tau = np.clip(aa * base, -(1 - q), q)
                etau = np.clip(aa * g(q), -(1 - q), q)           # E[tau | q]: what a model on q could know
                r = acc.setdefault(sname, {})
                for lname, s in (("P(churn)", q), ("expected lost value", q * v), ("best model on risk and value", etau * v),
                                 ("true uplift (oracle)", tau * v), ("random", rng.random(len(q)))):
                    r.setdefault(lname, []).append(contrib(top(s, k), tau, v))
                for n in WAVES:
                    cell, par = learn(q, v, tau, n, rng)
                    r.setdefault(f"cells, {n} waves", []).append(contrib(top(cell * v, k), tau, v))
                    r.setdefault(f"quadratic, {n} waves", []).append(contrib(top(par * v, k), tau, v))
                r.setdefault("base_size", []).append(len(q))
                r.setdefault("negative_share", []).append(float((tau < 0).mean()))
        print(f"  {d}: {len(ids):,} customers", flush=True)
    say("# C102 (SIMULATION): uplift targeting against risk targeting, Villoid replica\n")
    say("*Simulated message effects (mean +3 points of 56-day return probability) with three plausible shapes; the "
        "churn model's P(churn) stands in for the true risk. Contribution = expected extra margin per 1,000 contacts "
        "of a 10% list. Prices a method Villoid could adopt once it has randomised contact history.*\n")
    res = {}
    for sname, r in acc.items():
        m = {k: float(np.mean(v)) for k, v in r.items()}
        res[sname] = m
        orc = m["true uplift (oracle)"]
        say(f"## Effect shape: {sname} (base {m['base_size']:,.0f} customers, {m['negative_share']:.0%} with a negative effect)\n")
        say("| 10% list ranked by | contribution per 1,000 contacts | share of the oracle |\n|---|---|---|")
        for lname in ("random", "P(churn)", "expected lost value", "best model on risk and value", "true uplift (oracle)"):
            say(f"| {lname} | €{m[lname]:,.0f} | {m[lname] / orc:.0%} |")
        say("\nAn uplift model learnt from randomised waves (the whole base, 50/50, one wave per 4 weeks):\n")
        say("| waves (weeks) | " + " | ".join(f"{n} ({4 * n})" for n in WAVES) + " |\n|---|" + "---|" * len(WAVES))
        for est in ("cells", "quadratic"):
            say(f"| {est} | " + " | ".join(f"€{m[f'{est}, {n} waves']:,.0f}" for n in WAVES) + " |")
        gap = m["best model on risk and value"] - m["expected lost value"]
        reach = [n for n in WAVES if m[f"quadratic, {n} waves"] >= m["expected lost value"] + 0.5 * gap] if gap > 0 else []
        say(f"\nRisk targeting (expected lost value) leaves €{orc - m['expected lost value']:,.0f} per 1,000 contacts "
            f"against the oracle, €{gap:,.0f} against the best a model on risk and value can do. "
            + (f"The quadratic uplift model closes half of that gap after {reach[0]} waves ({4 * reach[0]} weeks)."
               if reach else "Within 64 waves no uplift model closes half of that gap." if gap > 0 else
               "Here risk targeting is already as good as any model on risk and value.") + "\n")
    if x.sample == 0:
        save("c102", res)
    else:
        import json
        json.dump(res, open(os.path.join(HERE, ".cache", f"uplift{suf}.json"), "w"))
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
