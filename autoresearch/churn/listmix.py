"""C135: who ends up on the value list. Aggregates only.

The list's make-up by age band, tenure (weeks since the first purchase in the data, censored at its start
2018-09-20), postal-code size (customers sharing the code in the full customers file; the one 120k-customer
placeholder code apart) and, on full H&M, online share of the items bought in the last 180 days, against the active
base and against the value at risk (churners' trailing-180-day spend over the 56-day window).
  replica   the C112 year's cadence (a) lists (5% every 4 weeks, 28-day cap, both arms), five samples pooled, base
            = the active base at the 13 wave dates. The replica is online only, so online share is not a dimension.
  hm        full H&M, the best model's 5% list at each of the six test dates (one isolated wave, as modelcard.py).
Ratio = share of the list / share of the base; a group is flagged when the list over- or under-contacts it by more
than 2x (ratio > 2 or < 0.5). Ratio to value = share of the list / share of the value at risk: near 1 means the
skew follows who holds the money at risk, not the model.

usage: listmix.py replica | hm | report
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

DIR = os.path.join(HERE, ".cache", "listmix")
DIMS = {"age": ["< 25", "25–39", "40–59", "60+", "missing"],
        "tenure": ["< 13 weeks", "13–26 weeks", "26–52 weeks", "52+ weeks"],
        "postal-code size": ["alone (1)", "2–5", "6–20", "21+", "placeholder code", "missing"],
        "online share": ["store only (0%)", "mostly store (< 50%)", "mostly online (50–99%)", "online only (100%)"]}


def attrs(data_dir):
    cu = pd.read_parquet(os.path.join(data_dir, "customers.parquet"), columns=["cid", "age", "postal_code"])
    n = int(cu.cid.max()) + 1
    age = np.full(n, np.nan)
    age[cu.cid.values] = cu.age.values
    vc = cu.postal_code.value_counts()
    ph = vc.index[0]
    size = np.full(n, -1.0)
    size[cu.cid.values] = cu.postal_code.map(vc).fillna(-1).values
    isph = np.zeros(n, bool)
    isph[cu.cid.values] = (cu.postal_code == ph).values
    return age, size, isph


def label(dim, ids, T, A, first, online=None):
    age, size, isph = A
    if dim == "age":
        a = age[ids]
        return np.select([np.isnan(a), a < 25, a < 40, a < 60], ["missing", "< 25", "25–39", "40–59"], "60+")
    if dim == "tenure":
        w = (T - first[ids]) / 7.0
        return np.select([w < 13, w < 26, w < 52], DIMS[dim][:3], DIMS[dim][3])
    if dim == "postal-code size":
        s = size[ids]
        return np.select([isph[ids], s < 0, s <= 1, s <= 5, s <= 20],
                         ["placeholder code", "missing", "alone (1)", "2–5", "6–20"], "21+")
    o = online
    return np.select([o <= 0, o < 0.5, o < 1], DIMS[dim][:3], DIMS[dim][3])


def tally(acc, dim, lab_base, lost, lab_list):
    a = acc.setdefault(dim, {g: {"base": 0, "lost": 0.0, "list": 0} for g in DIMS[dim]})
    for g in DIMS[dim]:
        m = lab_base == g
        a[g]["base"] += int(m.sum())
        a[g]["lost"] += float(lost[m].sum())
        a[g]["list"] += int((lab_list == g).sum())


def replica():
    import annual as an
    out = {}
    for s in range(5):
        W = an.load_weeks(s)
        if W is None:
            continue
        tx = cp._load("full")
        A = attrs(cp.DATA)
        first = np.full(int(tx.cid.max()) + 1, 1 << 20, np.int64)
        np.minimum.at(first, tx.cid, tx.day.astype(np.int64))
        L, _ = an.run_cadence(W, 4, 0.05, 28)
        acc = {}
        for w in W[::4]:
            T, ids = w["T"], w["ids"]
            lost = w["y"] * w["rate"]
            lids = L.cid.values[L["T"].values == T].astype(np.int64)
            for dim in ("age", "tenure", "postal-code size"):
                tally(acc, dim, label(dim, ids, T, A, first), lost, label(dim, lids, T, A, first))
        out[str(s)] = acc
        print(f"sample {s}: {len(L):,} listings over 13 waves", flush=True)
    os.makedirs(DIR, exist_ok=True)
    json.dump(out, open(os.path.join(DIR, "replica.json"), "w"), indent=1)


def hm():
    tx = cp._load("full")
    A = attrs(cp.DATA)
    first = np.full(int(tx.cid.max()) + 1, 1 << 20, np.int64)
    np.minimum.at(first, tx.cid, tx.day.astype(np.int64))
    acc = {}
    for d in cp.TEST_DATES:
        T = cp.day(d)
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"best_full_{d}_s0.npz"))
        ids, p = z["ids"].astype(np.int64), z["p_final"].astype(np.float64)
        y, _ = cp._outcome(tx, T, ids)
        trail = cp.trailing_spend(tx, T, ids).astype(np.float64)
        lost = y * trail
        top = np.argsort(-(p * trail), kind="mergesort")[:int(np.ceil(0.05 * len(ids)))]
        w = tx.between(T - cp.LOOKBACK, T)
        n = int(max(ids.max(), w.cid.max())) + 1
        on = np.bincount(w.cid, weights=(w.ch == 2).astype(np.float64), minlength=n)[ids] / np.maximum(
            np.bincount(w.cid, minlength=n)[ids], 1)
        for dim in DIMS:
            lb = label(dim, ids, T, A, first, on)
            tally(acc, dim, lb, lost, lb[top])
        print(f"  {d}: {len(ids):,} active, list {len(top):,}", flush=True)
    os.makedirs(DIR, exist_ok=True)
    json.dump(acc, open(os.path.join(DIR, "hm.json"), "w"), indent=1)


def table(say, acc_list, dims, flags, where):
    """acc_list: one accumulator per sample (pooled for the shares; the ratio's range over samples)."""
    say("| dimension | group | share of the base | share of the value at risk | share of the list | list / base | "
        "list / value | flag |")
    say("|---|---|---|---|---|---|---|---|")
    for dim in dims:
        tot = {k: sum(a[dim][g][k] for a in acc_list for g in DIMS[dim]) for k in ("base", "lost", "list")}
        for g in DIMS[dim]:
            sh = {k: sum(a[dim][g][k] for a in acc_list) / max(tot[k], 1e-12) for k in ("base", "lost", "list")}
            if sh["base"] == 0:
                continue
            rb = sh["list"] / sh["base"]
            rv = sh["list"] / sh["lost"] if sh["lost"] > 0 else float("nan")
            per = []
            if len(acc_list) > 1:
                for a in acc_list:
                    tb = sum(a[dim][h]["base"] for h in DIMS[dim])
                    tl = sum(a[dim][h]["list"] for h in DIMS[dim])
                    if a[dim][g]["base"]:
                        per.append((a[dim][g]["list"] / tl) / (a[dim][g]["base"] / tb))
            rng = f" ({min(per):.2f}–{max(per):.2f})" if per else ""
            fl = "over" if rb > 2 else ("under" if rb < 0.5 else "")
            if fl:
                flags.append({"where": where, "dimension": dim, "group": g, "base": sh["base"], "list": sh["list"],
                              "lost": sh["lost"], "ratio": rb, "ratio_value": rv, "flag": fl})
            say(f"| {dim} | {g} | {sh['base']:.1%} | {sh['lost']:.1%} | {sh['list']:.1%} | {rb:.2f}{rng} | {rv:.2f} | "
                f"{'**' + fl + '-contacted**' if fl else ''} |")


def report(out_md=os.path.join(HERE, "analysis_listmix.md")):
    out = []
    say = out.append
    flags = []
    say("# C135: who ends up on the value list (aggregates only)")
    say("")
    say("Share of the active base, of the value at risk (churners' trailing spend over the 56-day window) and of "
        "the value list, per group. A group is flagged when the list contacts it more than twice, or less than half, "
        "as often as its share of the base. **list / value** near 1 means the skew follows who holds the value at "
        "risk; far from 1 means the ranking itself leans.")
    say("")
    R = json.load(open(os.path.join(DIR, "replica.json")))
    say(f"**Villoid replica, the C112 year** (cadence (a): 5% every 4 weeks, 28-day cap; {len(R)} samples pooled, the "
        "ratio's range over the samples in brackets; online only, so no channel dimension):")
    say("")
    table(say, list(R.values()), ("age", "tenure", "postal-code size"), flags, "replica")
    say("")
    H = json.load(open(os.path.join(DIR, "hm.json")))
    say("**Full H&M, the best model's 5% list at the six test dates** (pooled):")
    say("")
    table(say, [H], tuple(DIMS), flags, "hm")
    say("")
    json.dump(flags, open(os.path.join(DIR, "flags.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["replica", "hm", "report"])
    x = a.parse_args()
    cp._watchdog(585)
    {"replica": replica, "hm": hm, "report": report}[x.cmd]()


if __name__ == "__main__":
    main()
