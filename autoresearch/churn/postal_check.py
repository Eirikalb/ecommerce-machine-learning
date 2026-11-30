"""Is the placeholder postal code (one code with ~120k customers) a leak from the end-of-data customer snapshot?

If addresses were wiped when accounts lapsed, placeholder customers would (a) almost never buy near the end of the
data, (b) grow as a share of each cutoff's churners as the cutoff moves away from the snapshot, and (c) their
"churn" would be near-deterministic. If the code is a stable registration attribute, placeholder customers keep
buying until the end, and their share is flat or tied to when they first bought.

usage: postal_check.py [mode] [--out file.md]
"""
import argparse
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


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", nargs="?", default="full")
    a.add_argument("--out", default="")
    x = a.parse_args()
    tx = cp._load(x.mode)
    cust = cp._customers(x.mode)
    n = int(max(cust.cid.max(), tx.cid.max())) + 1
    pcm = np.full(n, -1, np.int64)
    pcm[cust.cid.values] = cust.postal_code.cat.codes.values
    size = np.bincount(pcm[pcm >= 0])
    ph = int(np.argmax(size))
    isph = pcm == ph
    say(f"# Placeholder postal code check ({x.mode})\n")
    say(f"Placeholder code #{ph}: {size[ph]} customers of {len(cust)} in the table ({size[ph] / len(cust):.2%}).\n")

    # attributes of placeholder vs others
    say("## Attributes (customer table)\n\n| | placeholder | others |\n|---|---|---|")
    m = isph[cust.cid.values]
    for col in ("age", "FN", "Active"):
        v = cust[col].values.astype(np.float64)
        say(f"| {col} missing | {np.isnan(v[m]).mean():.3f} | {np.isnan(v[~m]).mean():.3f} |")
    say(f"| age median | {np.nanmedian(cust.age.values[m]):.0f} | {np.nanmedian(cust.age.values[~m]):.0f} |")
    for col in ("club_member_status", "fashion_news_frequency"):
        for lev in cust[col].cat.categories:
            vm = (cust[col].values[m] == lev).mean()
            vo = (cust[col].values[~m] == lev).mean()
            if vm > 0.01 or vo > 0.01:
                say(f"| {col} = {lev} | {vm:.3f} | {vo:.3f} |")

    # first and last purchase over the whole data
    first = np.full(n, 10_000, np.int32)
    np.minimum.at(first, tx.cid, tx.day.astype(np.int32))
    last = np.full(n, -1, np.int32)
    np.maximum.at(last, tx.cid, tx.day.astype(np.int32))
    end = int(tx.day.max())
    buyers = last >= 0
    say("\n## Purchases over the whole log (customers with >= 1 purchase)\n")
    say("| | placeholder | others |\n|---|---|---|")
    for name, f in (("bought in the last 28 days of the data", lambda: last > end - 28),
                    ("bought in the last 56 days", lambda: last > end - 56),
                    ("last purchase > 365 days before the end", lambda: last <= end - 365)):
        v = f()
        say(f"| {name} | {v[buyers & isph].mean():.3f} | {v[buyers & ~isph].mean():.3f} |")
    say(f"| median first purchase | {cp.date(np.median(first[buyers & isph]))} | "
        f"{cp.date(np.median(first[buyers & ~isph]))} |")
    say(f"| median last purchase | {cp.date(np.median(last[buyers & isph]))} | "
        f"{cp.date(np.median(last[buyers & ~isph]))} |")

    # placeholder share by first-purchase cohort (quarter)
    say("\n## Placeholder share by first-purchase quarter (cohort)\n\n| first purchase | customers | placeholder share |"
        "\n|---|---|---|")
    fq = first[buyers] // 91
    ph_b = isph[buyers]
    for q in np.unique(fq):
        mm = fq == q
        say(f"| {cp.date(q * 91)} | {mm.sum()} | {ph_b[mm].mean():.3f} |")

    # per cutoff: share in population, churn rate, and share among churners
    say("\n## Per cutoff\n")
    say("| cutoff | days to end | share of population | churn placeholder | churn others | "
        "placeholder churners who buy again later | others churners who buy again later |")
    say("|---|---|---|---|---|---|---|")
    for d in cp.CUTOFF_DATES:
        t = cp.day(d)
        ids = cp.population(tx, t)
        y, _ = cp._outcome(tx, t, ids)
        p = isph[ids]
        # churned at t but bought again after t + 56 (so not a closed account)
        again = last[ids] >= t + cp.HORIZON
        cm = y == 1
        say(f"| {d} | {end - t} | {p.mean():.3f} | {y[p].mean():.3f} | {y[~p].mean():.3f} | "
            f"{again[cm & p].mean():.3f} | {again[cm & ~p].mean():.3f} |")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
