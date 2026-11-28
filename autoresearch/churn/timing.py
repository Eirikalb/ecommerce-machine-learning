"""C52: when to contact. A trigger at day X of silence vs a calendar wave, and a personalised trigger.

Episodes: every purchase day L of every customer (a 1-in-5 customer sample), with G = days to the next purchase
(censored at the data end). Policies, scored on contact windows [T, T + 56) at five test dates (Oct 2019 – Jun 2020;
their 56-day outcomes end inside the data):
  silence trigger X  contact every customer whose silence reaches X days inside the window (still no purchase at
                     L + X). The contact "reaches value at risk" if the customer then does not buy in the 56 days
                     after the contact: value at risk = trailing-180-day spend at the contact x 56/180.
  calendar wave      contact, on day T, the top-n customers of the base by expected lost value (the churn model's
                     P(churn) x trailing spend, best dumps), n = the trigger's contacts in that window.
  personalised       a discrete-time hazard model of lapsing: P(no purchase in the next 56 days | silent for s days,
                     the customer at their last purchase), trained on (episode, s) rows whose outcome ended before
                     T (s on a weekly grid 7..168, monotone in s); contact at the first s where P >= tau, with tau set
                     so the window has as many contacts as the trigger.
Money: value at risk in EUR with one basket (the mean spend per purchase day) assumed at EUR 40.

usage: timing.py [--out analysis_timing.md]
"""
import argparse
import os
import sys
import time

import numpy as np
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

WINDOWS = ["2019-10-22", "2019-12-17", "2020-02-11", "2020-04-07", "2020-06-02"]
XS = [7, 14, 21, 28, 42, 56, 84, 112, 168]
MATCH_XS = [28, 56, 84]
GRID = np.arange(7, 169, 7)
SAMPLE = 5
BASKET_EUR = 40.0
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


class PD:
    """Purchase days of the sampled customers, sorted by (cid, day), with per-episode features at day L."""

    def __init__(self, tx):
        keep = np.zeros(int(tx.cid.max()) + 1, bool)
        u = np.arange(len(keep))
        keep[(cp._hash(u) % SAMPLE) == 0] = True
        m = keep[tx.cid]
        key = tx.cid[m].astype(np.int64) * 1024 + tx.day[m]
        self.key, inv = np.unique(key, return_inverse=True)
        self.spend = np.bincount(inv, weights=tx.price[m].astype(np.float64)).astype(np.float32)
        del key, inv, m
        self.end = int(tx.day.max()) + 1
        self.cid = (self.key // 1024).astype(np.int32)
        self.day = (self.key % 1024).astype(np.int32)
        n = len(self.key)
        nxt = np.r_[self.cid[1:] == self.cid[:-1], False]
        self.G = np.where(nxt, np.r_[self.day[1:], 0] - self.day, self.end - self.day).astype(np.int32)
        starts = np.r_[0, np.nonzero(self.cid[1:] != self.cid[:-1])[0] + 1]
        so = np.repeat(starts, np.diff(np.r_[starts, n]))
        self.idx = (np.arange(n) - so).astype(np.int32)
        first = self.day[so]
        self.cum = np.cumsum(self.spend.astype(np.float64))
        L = self.day
        with np.errstate(divide="ignore", invalid="ignore"):
            self.F = {
                "n_days_365": (np.arange(n) - self._pos(L - 364) + 1).astype(np.float32),
                "spend_180": self.window_sum(L - 179).astype(np.float32),
                "mean_gap": np.where(self.idx > 0, (L - first) / np.maximum(self.idx, 1), np.nan).astype(np.float32),
                "last_gap": np.where(self.idx > 0, L - np.r_[0, L[:-1]], np.nan).astype(np.float32),
                "tenure": (L - first).astype(np.float32),
                "basket": self.spend,
            }
        self.B = float(self.spend.sum() / n)                       # mean spend per purchase day = one basket

    def _pos(self, lo_day):
        return np.searchsorted(self.key, self.cid.astype(np.int64) * 1024 + np.maximum(lo_day, 0))

    def window_sum(self, lo_day, rows=None):
        """Spend in [lo_day, L] of each row's customer (rows: subset of row indices)."""
        r = np.arange(len(self.key)) if rows is None else rows
        j = np.searchsorted(self.key, self.cid[r].astype(np.int64) * 1024 + np.maximum(lo_day, 0))
        return self.cum[r] - np.where(j > 0, self.cum[np.maximum(j - 1, 0)], 0.0)

    def X(self, rows, s):
        cols = [s.astype(np.float32), (s / self.F["mean_gap"][rows]).astype(np.float32)]
        cols += [self.F[k][rows] for k in ("n_days_365", "spend_180", "mean_gap", "last_gap", "tenure", "basket")]
        return np.column_stack(cols)


NAMES = ["silence", "silence_vs_gap", "n_days_365", "spend_180", "mean_gap", "last_gap", "tenure", "basket"]


def trigger(P, T, X):
    """Rows whose silence reaches X inside [T, T + 56): (rows, lapsed, value at risk)."""
    L, G = P.day, P.G
    r = np.nonzero((L + X >= T) & (L + X < T + 56) & (G > X))[0]
    lap = G[r] > X + 56
    trail = P.window_sum(L[r] + X - 180, r)          # the 180 days before the contact (no purchase after L)
    return r, lap, lap * trail * 56 / 180


def hazard_model(P, T, rng):
    L, G = P.day, P.G
    rows, ss = [], []
    for s in GRID:                                     # (episode, s): still silent at s, outcome ended before T
        r = np.nonzero((G > s) & (L + s + 56 <= T) & (L + s >= cp.day("2019-03-19")))[0]
        if len(r) > 60_000:
            r = rng.choice(r, 60_000, replace=False)
        rows.append(r)
        ss.append(np.full(len(r), s))
    rows, ss = np.concatenate(rows), np.concatenate(ss)
    y = (G[rows] > ss + 56).astype(np.int8)
    mono = [1, 1, 0, 0, 0, 0, 0, 0]
    return lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                          feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=cp.NUM_THREADS,
                          seed=0, verbose=-1, deterministic=True, force_row_wise=True, monotone_constraints=mono),
                     lgb.Dataset(P.X(rows, ss), y, feature_name=NAMES), 300), len(rows)


def personalised(P, model, T, n_target):
    """First grid s with P >= tau inside [T, T + 56), not crossed before; tau set to give n_target contacts."""
    L, G = P.day, P.G
    pairs_r, pairs_s = [], []
    for s in GRID:
        r = np.nonzero((L + s >= T - 7) & (L + s < T + 56) & (G > s))[0]
        pairs_r.append(r)
        pairs_s.append(np.full(len(r), s))
    pr, ps = np.concatenate(pairs_r), np.concatenate(pairs_s)
    p = model.predict(P.X(pr, ps))
    inside = L[pr] + ps >= T
    o = np.lexsort((ps, pr))                             # by episode, then silence
    pr, ps, p, inside = pr[o], ps[o], p[o], inside[o]

    def contacts(tau):
        hit = p >= tau
        crossed_before = np.zeros(len(P.key), bool)
        crossed_before[pr[hit & ~inside]] = True
        ok = hit & inside & ~crossed_before[pr]
        first = np.r_[True, pr[1:] != pr[:-1]]           # first qualifying pair per episode
        ok_idx = np.nonzero(ok)[0]
        keep = np.r_[True, pr[ok_idx][1:] != pr[ok_idx][:-1]] if len(ok_idx) else np.zeros(0, bool)
        del first
        sel = ok_idx[keep]
        return pr[sel], ps[sel]

    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if len(contacts(mid)[0]) > n_target:
            lo = mid
        else:
            hi = mid
    r, s = contacts(hi)
    lap = G[r] > s + 56
    trail = P.window_sum(L[r] + s - 180, r)
    return r, s, lap, lap * trail * 56 / 180, hi


def personalised_value(P, model, T, n_target):
    """Contact at the first grid s where P(lapse | s) x trailing spend at L + s >= theta (exact first crossing)."""
    L, G = P.day, P.G
    pr, ps = [], []
    for s in GRID:
        r = np.nonzero((L >= T - 168) & (L + s < T + 56) & (G > s))[0]
        pr.append(r)
        ps.append(np.full(len(r), s))
    pr, ps = np.concatenate(pr), np.concatenate(ps)
    trail = P.window_sum(L[pr] + ps - 180, pr)
    score = model.predict(P.X(pr, ps)) * trail
    o = np.lexsort((ps, pr))
    pr, ps, score, trail = pr[o], ps[o], score[o], trail[o]
    inside = L[pr] + ps >= T

    def contacts(theta):
        h = np.nonzero(score >= theta)[0]
        if not len(h):
            return h
        first = h[np.r_[True, pr[h][1:] != pr[h][:-1]]]          # first crossing per episode
        return first[inside[first]]

    lo, hi = 0.0, float(score.max())
    for _ in range(40):
        mid = (lo + hi) / 2
        if len(contacts(mid)) > n_target:
            lo = mid
        else:
            hi = mid
    c = contacts(hi)
    lap = G[pr[c]] > ps[c] + 56
    return lap, lap * trail[c] * 56 / 180


def calendar_hazard(P, model, T, n):
    """Calendar wave on day T ranked by the hazard model's P(lapse | current silence) x trailing spend."""
    L, G = P.day, P.G
    r = np.nonzero((L < T) & (L >= T - 180) & (L + G >= T))[0]       # each customer's last purchase before T
    s = (T - L[r]).astype(np.int32)
    trail = P.window_sum(T - 180 + np.zeros(len(r), np.int32), r)
    score = model.predict(P.X(r, s)) * trail
    top = np.argsort(-score, kind="mergesort")[:n]
    lap = G[r[top]] > s[top] + 56
    return lap, lap * trail[top] * 56 / 180


def calendar(tx, P, T, n):
    z = np.load(os.path.join(HERE, ".cache", "dumps", f"best_full_{cp.date(T)}_s0.npz"))
    ids = z["ids"]
    m = (cp._hash(ids.astype(np.int64)) % SAMPLE) == 0
    ids, p = ids[m], z["p_final"][m]
    y, _ = cp._outcome(tx, T, ids)
    trail = cp.trailing_spend(tx, T, ids).astype(np.float64)
    top = np.argsort(-p * trail, kind="mergesort")[:n]
    lap = y[top] == 1
    return lap, lap * trail[top] * 56 / 180, len(ids)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    t0 = time.time()
    tx = cp._load("full")
    P = PD(tx)
    eur = BASKET_EUR / P.B
    print(f"purchase days {len(P.key)} of a 1/{SAMPLE} sample, {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(0)
    tab = {X: [] for X in XS}
    match = {X: [] for X in MATCH_XS}
    for d in WINDOWS:
        T = cp.day(d)
        base = len(np.unique(P.cid[(P.day >= T - 180) & (P.day < T)]))
        for X in XS:
            r, lap, val = trigger(P, T, X)
            tab[X].append((len(r) / base, lap.mean(), val.sum(), len(r)))
        model, ntr = hazard_model(P, T, rng)
        for X in MATCH_XS:
            r, lap, val = trigger(P, T, X)
            n = len(r)
            c_lap, c_val, nb = calendar(tx, P, T, n)
            _, _, h_lap, h_val, tau = personalised(P, model, T, n)
            v_lap, v_val = personalised_value(P, model, T, n)
            k_lap, k_val = calendar_hazard(P, model, T, n)
            match[X].append(dict(n=n, base=base, trig=(lap.mean(), val.sum()), cal=(c_lap.mean(), c_val.sum()),
                                 per=(h_lap.mean(), h_val.sum(), len(h_lap)), tau=tau,
                                 perv=(v_lap.mean(), v_val.sum(), len(v_lap)), calh=(k_lap.mean(), k_val.sum())))
        print(f"  {d}: base {base}, hazard model on {ntr} rows, {time.time() - t0:.0f}s", flush=True)
    say("# C52: when to contact\n")
    say(f"1-in-{SAMPLE} customer sample; contact windows of 56 days from {', '.join(WINDOWS)}. 'At risk' = no purchase "
        "in the 56 days after the contact; value at risk = trailing-180-day spend at the contact × 56/180, in EUR "
        f"(one basket = EUR {BASKET_EUR:.0f}).\n")
    say("## A trigger at day X of silence (pooled over the windows)\n")
    say("| silence day X | contacts per 56 days, % of the active base | at risk (no purchase in the next 56 days) | "
        "value at risk per contact (EUR) | value at risk reached per 1,000 active customers (EUR) |")
    say("|---|---|---|---|---|")
    for X in XS:
        rows = tab[X]
        n = sum(r[3] for r in rows)
        say(f"| {X} | {np.mean([r[0] for r in rows]):.1%} | {np.average([r[1] for r in rows], weights=[r[3] for r in rows]):.1%} |"
            f" {eur * sum(r[2] for r in rows) / n:.1f} | "
            f"{1000 * eur * np.mean([r[2] / (r[3] / r[0]) for r in rows]):,.0f} |")
    say("\n## Same number of contacts: silence trigger vs calendar wave vs personalised trigger\n")
    say("Policies with the same number of contacts in each window:\n"
        "- **silence trigger**: every customer whose silence reaches X days;\n"
        "- **calendar, churn model**: on day T, the top customers by the full churn model's expected lost value "
        "(P(churn) × trailing spend);\n"
        "- **calendar, hazard model**: the same wave, ranked by the hazard model (8 purchase-history features) at each "
        "customer's current silence;\n"
        "- **personalised, P(lapse)**: contact when the hazard model's P(no purchase in the next 56 days | silence) "
        "first reaches a threshold;\n"
        "- **personalised, value**: contact when P(lapse | silence) × trailing spend first reaches a threshold.\n")
    keys = [("trig", "silence trigger"), ("cal", "calendar, churn model"), ("calh", "calendar, hazard model"),
            ("per", "personalised, P(lapse)"), ("perv", "personalised, value")]
    say("| volume (= trigger day X) | contacts per 56 days, % of base | " +
        " | ".join(f"{lab}: at risk / EUR per 1,000 active" for _, lab in keys) + " |")
    say("|---|---|" + "---|" * len(keys))
    for X in MATCH_XS:
        ms = match[X]
        vol = np.mean([m["n"] / m["base"] for m in ms])
        w = [m["n"] for m in ms]
        cells = []
        for k, _ in keys:
            at = np.average([m[k][0] for m in ms], weights=w)
            val = 1000 * eur * np.mean([m[k][1] / m["base"] for m in ms])
            cells.append(f"{at:.1%} / {val:,.0f}")
        say(f"| X = {X} | {vol:.1%} | " + " | ".join(cells) + " |")
    say("\nPer window (X = 56 volume), EUR per 1,000 active: " + "; ".join(
        f"{d} " + ", ".join(f"{lab} {eur * m[k][1] / m['base'] * 1000:,.0f}" for k, lab in keys)
        for d, m in zip(WINDOWS, match[56])))
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")
    print(f"peak {max(cp._PEAK[0], cp._rss_gb()):.2f} GB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
