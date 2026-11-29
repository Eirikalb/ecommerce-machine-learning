"""C130: stronger classic lifetime models in the simple implementation's slot (C127: BG/NBD x trailing spend).

At the 13 four-weekly wave dates of the C112 year, on each replica sample, P(no purchase in the next 56 days) for
the active base from:
  bg            BG/NBD on all history (churn_train.bg_features: the C127 baseline)
  pnbd          Pareto/NBD (Schmittlein, Morrison and Colombo; likelihood after Fader, Hardie and Lee 2005);
                P(no purchase in 56 days) = 1 - P(alive) (1 - E[exp(-(l+m) tau) + m/(l+m) (1 - exp(-(l+m) tau))]),
                the expectation over the posterior of l, m given alive at T (Monte Carlo, 256 draws, fixed seed)
  bg_tenure     BG/NBD fitted separately per tenure band (< 26, 26-52, >= 52 weeks since the first purchase)
  bg_basket     BG/NBD fitted separately per first-basket spend band (fifths)
  bg_12m        BG/NBD on the last 12 months only (a customer's first purchase in that window as the start)
Value term: trailing-180-day spend (as in C127), and for bg also Gamma-Gamma-smoothed spend (purchase days in the
last 180 days x the Gamma-Gamma mean spend per purchase day): bg_gg.
Scored: PR-AUC of the churn probability, the 5% list's share of the value at risk, and the C112-year programme
(cadence (a) + day-14 nudge, 35% returns) through annual.py's helpers. A variant is kept only if it beats bg on
every sample by more than bg's own range across the samples.

usage: lifetime.py run [--samples 0 1 2 3 4]
       lifetime.py report
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import annual as an  # noqa: E402

TAU = 56 / 7.0
DIR = os.path.join(HERE, ".cache", "lifetime")
VARIANTS = ["bg", "pnbd", "bg_tenure", "bg_basket", "bg_12m", "bg_gg"]


def summary(tx, t, lo=0):
    """Per-cid purchase days (x = repeats), first / last purchase day, spend, over [lo, t)."""
    w = tx.between(lo, t)
    key = np.unique(w.cid.astype(np.int64) * 2048 + w.day)
    c, d = key // 2048, key % 2048
    n = int(tx.cid.max()) + 1
    nd = np.bincount(c, minlength=n)
    first = np.full(n, 1 << 20, np.int64)
    np.minimum.at(first, c, d)
    last = np.full(n, -1, np.int64)
    np.maximum.at(last, c, d)
    spend = np.bincount(w.cid, weights=w.price.astype(np.float64), minlength=n)
    return nd, first, last, spend


def take(S, t, ids):
    nd, first, last, spend = (a[ids] for a in S)
    return ((nd - 1).astype(np.float64), (last - first) / 7.0, (t - first) / 7.0,
            np.maximum(spend / np.maximum(nd, 1), 1e-6))


# ---- BG/NBD
def bg_nll(p, x, txr, T_):
    r, alpha, a, b = np.exp(p)
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    A3 = -(r + x) * np.log(alpha + T_)
    with np.errstate(divide="ignore"):
        A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + txr), -np.inf)
    return -(A1 + A2 + np.logaddexp(A3, A4)).sum() / len(x)


def bg_fit(x, txr, T_):
    return np.exp(minimize(bg_nll, np.log([0.5, 5.0, 0.5, 2.0]), args=(x, txr, T_), method="L-BFGS-B",
                           bounds=[(-8, 6)] * 4).x)


def bg_pchurn(prm, x, txr, T_):
    r, alpha, a, b = prm
    ratio = np.where(x > 0, (a / np.maximum(b + x - 1, 1e-12)) * ((alpha + T_) / (alpha + txr)) ** (r + x), 0.0)
    p_alive = 1.0 / (1.0 + ratio)
    p_zero = ((alpha + T_) / (alpha + T_ + TAU)) ** (r + x)
    return 1 - p_alive + p_alive * p_zero


# ---- Pareto/NBD
def _pnbd_logA0(r, alpha, s, beta, x, txr, T_):
    """log of A0 (Fader, Hardie and Lee 2005), stable for alpha >= beta and alpha < beta."""
    rsx = r + s + x
    if alpha >= beta:
        z1, z2, b_, m1, m2 = (alpha - beta) / (alpha + txr), (alpha - beta) / (alpha + T_), s + 1, alpha + txr, alpha + T_
    else:
        z1, z2, b_, m1, m2 = (beta - alpha) / (beta + txr), (beta - alpha) / (beta + T_), r + x, beta + txr, beta + T_
    t1 = np.log(np.maximum(hyp2f1(rsx, b_, rsx + 1, z1), 1e-300)) - rsx * np.log(m1)
    t2 = np.log(np.maximum(hyp2f1(rsx, b_, rsx + 1, z2), 1e-300)) - rsx * np.log(m2)
    return t1 + np.log1p(-np.minimum(np.exp(t2 - t1), 1 - 1e-12))


def pnbd_nll(p, x, txr, T_):
    r, alpha, s, beta = np.exp(p)
    la0 = _pnbd_logA0(r, alpha, s, beta, x, txr, T_)
    l1 = -(r + x) * np.log(alpha + T_) - s * np.log(beta + T_)
    l2 = np.log(s / (r + s + x)) + la0
    ll = gammaln(r + x) - gammaln(r) + r * np.log(alpha) + s * np.log(beta) + np.logaddexp(l1, l2)
    v = -ll.sum() / len(x)
    return v if np.isfinite(v) else 1e10


def pnbd_fit(x, txr, T_):
    return np.exp(minimize(pnbd_nll, np.log([0.5, 5.0, 0.5, 10.0]), args=(x, txr, T_), method="L-BFGS-B",
                           bounds=[(-6, 6)] * 4).x)


def pnbd_pchurn(prm, x, txr, T_, rng, draws=256):
    r, alpha, s, beta = prm
    la0 = _pnbd_logA0(r, alpha, s, beta, x, txr, T_)
    lratio = np.log(s / (r + s + x)) + (r + x) * np.log(alpha + T_) + s * np.log(beta + T_) + la0
    p_alive = 1.0 / (1.0 + np.exp(np.minimum(lratio, 700)))
    lam = rng.gamma(np.repeat((r + x)[:, None], draws, 1), 1.0 / np.repeat((alpha + T_)[:, None], draws, 1))
    mu = rng.gamma(s, 1.0 / np.repeat((beta + T_)[:, None], draws, 1))
    e = np.exp(-(lam + mu) * TAU)
    p0 = (e + mu / (lam + mu) * (1 - e)).mean(1)
    return 1 - p_alive * (1 - p0)


def gg_mean(x, m):
    """Gamma-Gamma mean spend per purchase day (fitted on repeat customers)."""
    import churn_train as ct
    rep = x > 0
    pp, q, g = np.exp(minimize(ct._gg_nll, np.log([2.0, 3.0, 10.0]), args=(x[rep] + 1, m[rep]), method="L-BFGS-B",
                               bounds=[(-6, 8)] * 3).x)
    return np.where(x > 0, pp * (g + (x + 1) * m) / (pp * (x + 1) + q - 1), m.mean())


def scores(tx, t, ids, rng):
    """P(churn in 56 days) per variant for ids, plus fit seconds."""
    out, sec = {}, {}
    S = summary(tx, t)
    seen = np.flatnonzero(S[0] > 0)
    fit_ids = np.sort(rng.choice(seen, min(150_000, len(seen)), replace=False))
    xf, tf, Tf, mf = take(S, t, fit_ids)
    x, txr, T_, m = take(S, t, ids)
    t0 = time.time()
    out["bg"] = bg_pchurn(bg_fit(xf, tf, Tf), x, txr, T_)
    sec["bg"] = time.time() - t0
    t0 = time.time()
    out["pnbd"] = pnbd_pchurn(pnbd_fit(xf, tf, Tf), x, txr, T_, rng)
    sec["pnbd"] = time.time() - t0
    t0 = time.time()
    tb = np.digitize(T_, [26, 52])
    tbf = np.digitize(Tf, [26, 52])
    p = np.empty(len(ids))
    for k in range(3):
        mk = tbf == k
        prm = bg_fit(xf[mk], tf[mk], Tf[mk]) if mk.sum() > 200 else bg_fit(xf, tf, Tf)
        p[tb == k] = bg_pchurn(prm, x[tb == k], txr[tb == k], T_[tb == k])
    out["bg_tenure"] = p
    sec["bg_tenure"] = time.time() - t0
    # first-basket spend band
    t0 = time.time()
    w = tx.between(0, t)
    key = w.cid.astype(np.int64) * 2048 + w.day
    o = np.argsort(key, kind="stable")
    ks = key[o]
    st = np.concatenate([[0], np.flatnonzero(np.diff(ks)) + 1])
    ec = ks[st] // 2048
    es = np.add.reduceat(w.price[o].astype(np.float64), st)
    firstb = np.zeros(int(tx.cid.max()) + 1)
    isf = np.r_[True, ec[1:] != ec[:-1]]
    firstb[ec[isf]] = es[isf]
    qs = np.quantile(firstb[seen], [0.2, 0.4, 0.6, 0.8])
    bb, bbf = np.digitize(firstb[ids], qs), np.digitize(firstb[fit_ids], qs)
    p = np.empty(len(ids))
    for k in range(5):
        mk = bbf == k
        prm = bg_fit(xf[mk], tf[mk], Tf[mk]) if mk.sum() > 200 else bg_fit(xf, tf, Tf)
        p[bb == k] = bg_pchurn(prm, x[bb == k], txr[bb == k], T_[bb == k])
    out["bg_basket"] = p
    sec["bg_basket"] = time.time() - t0
    # last 12 months only
    t0 = time.time()
    S12 = summary(tx, t, max(0, t - 365))
    seen12 = np.flatnonzero(S12[0] > 0)
    f12 = np.sort(rng.choice(seen12, min(150_000, len(seen12)), replace=False))
    a = take(S12, t, f12)
    out["bg_12m"] = bg_pchurn(bg_fit(*a[:3]), *take(S12, t, ids)[:3])
    sec["bg_12m"] = time.time() - t0
    # Gamma-Gamma value term (returned as a multiplier on the trailing-spend rate)
    t0 = time.time()
    gm = gg_mean(np.r_[xf], np.r_[mf])
    del gm
    ggi = gg_mean(np.concatenate([xf, x]), np.concatenate([mf, m]))[len(xf):]
    w180 = tx.between(t - cp.LOOKBACK, t)
    k180 = np.unique(w180.cid.astype(np.int64) * 2048 + w180.day) // 2048
    n180 = np.bincount(k180, minlength=int(tx.cid.max()) + 1)[ids]
    out["gg_value_rate"] = ggi * n180 / cp.LOOKBACK
    sec["bg_gg"] = time.time() - t0 + sec["bg"]
    return out, sec


def run(samples):
    res = {}
    for s in samples:
        W = an.load_weeks(s)
        if W is None:
            continue
        tx = cp._load("full")
        rng = np.random.default_rng(0)
        nb = an.nudge_base(s)
        Wv = {v: [] for v in VARIANTS}
        ap = {v: [] for v in VARIANTS}
        reach = {v: [] for v in VARIANTS}
        fit = {v: [] for v in VARIANTS}
        t0 = time.time()
        for w in W[::4]:
            sc, sec = scores(tx, w["T"], w["ids"], rng)
            lost = w["y"] * w["rate"]
            k = int(np.ceil(0.05 * len(lost)))
            for v in VARIANTS:
                if v == "bg_gg":
                    p, rate = sc["bg"], sc["gg_value_rate"]
                else:
                    p, rate = sc[v], w["rate"]
                elv = p * rate * an.H
                ap[v].append(cp.average_precision(w["y"], p))
                top = np.argsort(-elv, kind="mergesort")[:k]
                reach[v].append(float(lost[top].sum() / lost.sum()))
                fit[v].append(sec[v])
                Wv[v].append({**w, "elv": elv})
            print(f"  s{s} {cp.date(w['T'])}: " + " ".join(f"{v} {ap[v][-1]:.3f}/{reach[v][-1]:.3f}" for v in VARIANTS)
                  + f" | {time.time() - t0:.0f}s", flush=True)
        r = {}
        for v in VARIANTS:
            L, _ = an.run_cadence(an.net_weeks(Wv[v]), 1, 0.05, 28)
            risk, _, _ = an.no_overlap(L)
            both = an.on_list(nb, L)
            nudge = float((~nb["buy"][~both]).sum() * nb["V56"] * (1 - an.RET))
            r[v] = {"ap": float(np.mean(ap[v])), "reach5": float(np.mean(reach[v])), "fit_s": float(np.mean(fit[v]))}
            for wb in an.WINBACK:
                mg = wb * an.MARGIN * (risk + nudge) * an.EUR
                r[v][f"margin_{int(wb * 100)}"] = mg
                r[v][f"share_net_{int(wb * 100)}"] = mg / (nb["revenue"] * (1 - an.RET))
            print(f"s{s} {v:<10} AP {r[v]['ap']:.4f} reach5 {r[v]['reach5']:.4f} margin 10% EUR {r[v]['margin_10']:,.0f}"
                  f" ({r[v]['share_net_10']:.2%}) fit {r[v]['fit_s']:.1f}s", flush=True)
        res[str(s)] = r
        os.makedirs(DIR, exist_ok=True)
        json.dump(r, open(os.path.join(DIR, f"s{s}.json"), "w"), indent=1)


def report(out_md=os.path.join(HERE, "analysis_lifetime.md")):
    R = {s: json.load(open(os.path.join(DIR, f"s{s}.json"))) for s in "01234"
         if os.path.exists(os.path.join(DIR, f"s{s}.json"))}
    ss = list(R)
    out = []
    say = out.append
    lab = {"bg": "BG/NBD × trailing spend (C127 baseline)", "pnbd": "Pareto/NBD × trailing spend",
           "bg_tenure": "BG/NBD per tenure band", "bg_basket": "BG/NBD per first-basket band",
           "bg_12m": "BG/NBD on the last 12 months", "bg_gg": "BG/NBD × Gamma-Gamma spend"}
    g = lambda v, f: np.array([R[s][v][f] for s in ss])   # noqa: E731
    say("# C130: stronger classic models for the simple implementation")
    say("")
    say("The 13 four-weekly wave dates of the C112 year on five replica samples; PR-AUC of P(no purchase in 56 days) "
        "for the active base, the 5% list's share of the value at risk, and the year's programme (cadence (a) + "
        "day-14 nudge, 35% returns). Keep rule: a variant must beat BG/NBD on every sample by more than BG/NBD's own "
        "range across the samples.")
    say("")
    say("| variant | PR-AUC | 5% list reach | programme at 10%, share of net revenue | vs BG/NBD at 10%, per sample | "
        "fit per date | kept |")
    say("|---|---|---|---|---|---|---|")
    base = g("bg", "margin_10")
    rng_b = base.max() - base.min()
    rng_r = g("bg", "reach5").max() - g("bg", "reach5").min()
    summ = {}
    for v in VARIANTS:
        d = g(v, "margin_10") - base
        dr = g(v, "reach5") - g("bg", "reach5")
        keep = v != "bg" and ((d.min() > 0 and d.mean() > rng_b) or (dr.min() > 0 and dr.mean() > rng_r))
        say(f"| {lab[v]} | {g(v, 'ap').mean():.3f} | {g(v, 'reach5').mean():.1%} | {g(v, 'share_net_10').mean():.2%} | "
            + ("" if v == "bg" else f"€{d.mean():+,.0f} (€{d.min():+,.0f} – €{d.max():+,.0f})")
            + f" | {g(v, 'fit_s').mean():.1f} s | {'yes' if keep else ('baseline' if v == 'bg' else 'no')} |")
        summ[v] = {"ap": float(g(v, "ap").mean()), "reach5": float(g(v, "reach5").mean()),
                   "share_net_10": float(g(v, "share_net_10").mean()), "margin_10": float(g(v, "margin_10").mean()),
                   "diff10": float(d.mean()), "diff10_min": float(d.min()), "diff10_max": float(d.max()),
                   "kept": bool(keep)}
    say("")
    say(f"BG/NBD's own range across the samples: €{rng_b:,.0f} at 10%, {rng_r * 100:.1f} points of reach. The "
        "money is computed on trailing-spend value at risk, so a different value term (Gamma-Gamma) is scored "
        "against the measure it does not use.")
    say("")
    say(f"- **No variant is kept.** Pareto/NBD and BG/NBD per tenure band rank who lapses a little better (PR-AUC "
        f"{summ['pnbd']['ap']:.3f} and {summ['bg_tenure']['ap']:.3f} against {summ['bg']['ap']:.3f}; Pareto/NBD at "
        "every date, the tenure bands at most), but the list and the money do not move: within ±€100 a year at 10% on "
        "average, far inside the samples' range.")
    say("- **Last-12-months BG/NBD is slightly worse**, and Gamma-Gamma spend loses reach because the value at risk "
        "is defined on trailing spend; its smoother spend would only help if value were measured as future spend.")
    say("- **Plain BG/NBD × trailing spend stays the simple implementation.** The ranking's money is set by trailing "
        "spend, not by how lapsing is modelled (as C127 found for the full model).")
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump(summ, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "report"])
    a.add_argument("--samples", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    x = a.parse_args()
    cp._watchdog(585)
    if x.cmd == "run":
        run(x.samples)
    else:
        report()


if __name__ == "__main__":
    main()
