"""E126: paired comparison of two models on the untouched Aug 2020 holdout over several seeds.

Usage: python holdout_compare.py <out markdown> <label A> <npz,npz,...> <label B> <npz,npz,...> [<label C> <npz,...>]
The npz files are window_dump.py outputs for the same launches (one per seed). Scoring as score_npz.py with min 10
articles per department: per W = 1..3, units captured = sum of weeks 2-5 units of the model's top 10% per department
/ sum of the true top 10%, pooled over departments; score = mean over W. W=0 the same with p0.
Reported: per-seed scores; the seed-mean paired difference A - B with 95% bootstrap intervals over departments (1000
draws, the same draws for every seed and model) and over articles within departments (300 draws); the difference
broken down by department, index group and product group (each group's share of captured units, so the parts add up
to the total difference).
"""
import os
import sys

import numpy as np
import pandas as pd

OUT = sys.argv[1]
SPEC = [(sys.argv[i], sys.argv[i + 1].split(",")) for i in range(2, len(sys.argv) - 1, 2)]
RNG = np.random.default_rng(0)
MIN = 10
PG = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"),
                     columns=["article_id", "product_group_name", "department_name"]).set_index("article_id")


def load(path):
    z = np.load(path, allow_pickle=True)
    grp = z["grp"]
    vc = pd.Series(grp).value_counts()
    keep = pd.Series(grp).map(vc).fillna(0).values >= MIN
    d = {k: z[k][keep] for k in ("ids", "y", "grp", "p0", "p1", "p2", "p3", "index_group_name")}
    return d


def picks(y, grp, p):
    """per article: 1 if in the model's top 10% of its department; per department: best possible units"""
    pick, best = np.zeros(len(y)), {}
    for g in np.unique(grp):
        i = np.where(grp == g)[0]
        k = max(1, int(len(i) * 0.1))
        pick[i[np.argsort(-p[i], kind="stable")[:k]]] = 1
        best[g] = y[i][np.argsort(-y[i], kind="stable")[:k]].sum()
    return pick, best


M = {}
for lab, paths in SPEC:
    M[lab] = []
    for p in paths:
        d = load(p)
        d["pick"] = {W: picks(d["y"], d["grp"], d[f"p{W}"]) for W in (0, 1, 2, 3)}
        M[lab].append(d)
base = M[SPEC[0][0]][0]
ids, y, grp = base["ids"], base["y"], base["grp"]
for lab in M:
    for d in M[lab]:
        assert (d["ids"] == ids).all()
depts = np.unique(grp)
D = len(depts)
dix = {g: np.where(grp == g)[0] for g in depts}


def score(d, Ws=(1, 2, 3), dsel=None):
    dsel = depts if dsel is None else dsel
    out = []
    for W in Ws:
        pick, best = d["pick"][W]
        cap = sum((y[dix[g]] * pick[dix[g]]).sum() for g in dsel)
        out.append(cap / sum(best[g] for g in dsel))
    return np.mean(out)


lines = [f"# E126: holdout comparison (Aug 2020 launches, weeks 2-5 outcome, departments with {MIN}+ articles: "
         f"{len(y)} articles, {D} departments)", "", "| model | seeds | W1-3 score per seed | mean | W=0 per seed | W=0 mean |",
         "|---|---|---|---|---|---|"]
S = {}
for lab in M:
    s = [score(d) for d in M[lab]]
    s0 = [score(d, Ws=(0,)) for d in M[lab]]
    S[lab] = (np.mean(s), np.mean(s0))
    lines.append(f"| {lab} | {len(s)} | {' / '.join(f'{v:.4f}' for v in s)} | **{np.mean(s):.4f}** | "
                 f"{' / '.join(f'{v:.4f}' for v in s0)} | {np.mean(s0):.4f} |")

# department bootstrap: same department draws for all
draws = [RNG.choice(depts, D, replace=True) for _ in range(1000)]
labs = list(M)
lines += ["", "Paired differences (seed means), 95% bootstrap intervals:", "",
          "| comparison | W1-3 difference | over departments | over articles | W=0 difference | over departments |",
          "|---|---|---|---|---|---|"]


def boot_articles(la, lb, n=300):
    """resample articles within each department, recompute picks and best"""
    out = []
    for _ in range(n):
        sel = np.concatenate([RNG.choice(dix[g], len(dix[g]), replace=True) for g in depts])
        yy, gg = y[sel], grp[sel]
        val = []
        for lab in (la, lb):
            sc = []
            for d in M[lab]:
                ws = []
                for W in (1, 2, 3):
                    pick, best = picks(yy, gg, d[f"p{W}"][sel])
                    ws.append((yy * pick).sum() / sum(best.values()))
                sc.append(np.mean(ws))
            val.append(np.mean(sc))
        out.append(val[0] - val[1])
    return np.percentile(out, [2.5, 97.5])


for la, lb in [(labs[0], l) for l in labs[1:]] + ([(labs[2], labs[1])] if len(labs) > 2 else []):
    diff = S[la][0] - S[lb][0]
    bd = [np.mean([score(a, dsel=dr) for a in M[la]]) - np.mean([score(b, dsel=dr) for b in M[lb]]) for dr in draws]
    bd0 = [np.mean([score(a, Ws=(0,), dsel=dr) for a in M[la]]) - np.mean([score(b, Ws=(0,), dsel=dr) for b in M[lb]])
           for dr in draws[:300]]
    ba = boot_articles(la, lb)
    lines.append(f"| {la} - {lb} | {diff:+.4f} | [{np.percentile(bd, 2.5):+.4f}, {np.percentile(bd, 97.5):+.4f}] | "
                 f"[{ba[0]:+.4f}, {ba[1]:+.4f}] | {S[la][1] - S[lb][1]:+.4f} | "
                 f"[{np.percentile(bd0, 2.5):+.4f}, {np.percentile(bd0, 97.5):+.4f}] |")

# breakdown of A - B (first two labels): contribution of each part to the pooled captured share, W1-3, seed means
la, lb = labs[0], labs[1]
pg = PG["product_group_name"].reindex(ids).fillna("Unknown").values
dn = PG["department_name"].reindex(ids).fillna("?").values
ig = base["index_group_name"]


def contrib(lab, key):
    tot = {}
    for d in M[lab]:
        for W in (1, 2, 3):
            pick, best = d["pick"][W]
            den = sum(best.values())
            s = pd.Series(y * pick / den).groupby(key).sum()
            for k_, v in s.items():
                tot[k_] = tot.get(k_, 0.0) + v / (3 * len(M[lab]))
    return pd.Series(tot)


for key, title in ((ig, "index group"), (pg, "product group"), (grp, "department")):
    c = (contrib(la, key) - contrib(lb, key)).sort_values()
    n_art = pd.Series(1, index=key).groupby(level=0).sum()
    lines += ["", f"Difference {la} - {lb} by {title} (contribution to the W1-3 score; parts sum to the total):", "",
              f"| {title} | articles | contribution |", "|---|---|---|"]
    show = c if len(c) <= 14 else pd.concat([c.head(8), c.tail(6)])
    for k_, v in show.items():
        name = k_ if title != "department" else f"{k_} ({pd.Series(dn[grp == k_]).mode().iloc[0]})"
        lines.append(f"| {name} | {int(n_art.get(k_, 0))} | {v:+.4f} |")
    if title == "department":
        neg = c[c < 0]
        lines.append(f"\n{len(neg)} of {len(c)} departments lower; the 5 worst sum to {neg.head(5).sum():+.4f} "
                     f"of the total {c.sum():+.4f}.")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
