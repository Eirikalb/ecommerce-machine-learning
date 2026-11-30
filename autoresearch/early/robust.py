"""Robustness of the final model: headline table at W=0..3 and department-bootstrap intervals per window.

Usage: python robust.py <I1 dump dir> <purchases-only dump dir (with p0)> <out markdown>
Score = units_captured averaged over W=1..3 (as eval_v2). Bootstrap: resample departments within each window
(1000 reps), paired across models, 95% percentile intervals. Random = expected value over 50 random orderings.
"""
import os
import sys

import numpy as np

D1, D2, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NAME = sys.argv[4] if len(sys.argv) > 4 else "I1"          # short name of model A
LABEL = sys.argv[5] if len(sys.argv) > 5 else "with images (I1)"
B, RNG = 1000, np.random.default_rng(0)


def per_group(y, grp, p):
    """per department: (units in predicted top 10%, units in true top 10%, caught, k)"""
    out = []
    for g in np.unique(grp):
        i = np.where(grp == g)[0]
        k = max(1, int(len(i) * 0.1))
        yi = y[i]
        tt = set(np.argsort(-yi, kind="stable")[:k])
        pt = np.argsort(-p[i], kind="stable")[:k]
        out.append((yi[pt].sum(), np.sort(yi)[::-1][:k].sum(), len(tt.intersection(pt)), k))
    return np.array(out, dtype=float)


rows = {}
for wi in range(7):
    a, b = (np.load(os.path.join(d, f"win{wi}.npz"), allow_pickle=True) for d in (D1, D2))
    s = a["scored"]
    y, grp = a["y"][s], a["grp"][s]
    assert (a["ids"] == b["ids"]).all()
    preds = {"attrs (W=0)": {0: b["p0"][s]}}
    preds["naive"] = {W: a[f"naive{W}"][s] for W in (1, 2, 3)}
    preds["purchases-only (32857a7)"] = {W: b[f"p{W}"][s] for W in (1, 2, 3)}
    preds[LABEL] = {W: a[f"p{W}"][s] for W in (1, 2, 3)}
    rnd = [per_group(y, grp, RNG.random(len(y))) for _ in range(50)]
    preds["random"] = None
    rows[wi] = {m: ({W: per_group(y, grp, p) for W, p in d.items()} if d else None) for m, d in preds.items()}
    rows[wi]["random_arr"] = rnd

models = ["random", "attrs (W=0)", "naive", "purchases-only (32857a7)", LABEL]
lines = [f"# Robustness of {NAME} (seed 0 dumps; 7 rolling windows)", "", "## Headline (mean over the 7 windows)", "",
         "| Signal | winners caught W0 / W1 / W2 / W3 | units captured W0 / W1 / W2 / W3 |", "|---|---|---|"]
for m in models:
    wc, uc = [], []
    for W in (0, 1, 2, 3):
        if m == "random":
            v = [np.mean([r[:, 2].sum() / r[:, 3].sum() for r in rows[wi]["random_arr"]]) for wi in range(7)]
            u = [np.mean([r[:, 0].sum() / r[:, 1].sum() for r in rows[wi]["random_arr"]]) for wi in range(7)]
        elif W in rows[0][m]:
            v = [rows[wi][m][W][:, 2].sum() / rows[wi][m][W][:, 3].sum() for wi in range(7)]
            u = [rows[wi][m][W][:, 0].sum() / rows[wi][m][W][:, 1].sum() for wi in range(7)]
        else:
            wc.append("–"); uc.append("–"); continue
        wc.append(f"{np.mean(v):.3f}"); uc.append(f"{np.mean(u):.3f}")
    lines.append(f"| {m} | {' / '.join(wc)} | {' / '.join(uc)} |")


def score(arrs, idx):
    return np.mean([arrs[W][idx, 0].sum() / arrs[W][idx, 1].sum() for W in (1, 2, 3)])


lines += ["", "## Per window: score (mean units captured W1-3) with 95% department-bootstrap intervals", "",
          f"| window | {NAME} | {NAME} - naive | {NAME} - purchases-only |", "|---|---|---|---|"]
boots = {}
for wi in range(7):
    A, N, P = rows[wi][LABEL], rows[wi]["naive"], rows[wi]["purchases-only (32857a7)"]
    n = len(A[1])
    full = np.arange(n)
    bs = np.array([[score(A, ix), score(N, ix), score(P, ix)] for ix in (RNG.integers(0, n, n) for _ in range(B))])
    boots[wi] = bs
    pt = np.array([score(A, full), score(N, full), score(P, full)])

    def ci(v, c):
        return f"{c:+.4f} [{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]"
    lines.append(f"| {wi} | {pt[0]:.4f} [{np.percentile(bs[:, 0], 2.5):.4f}, {np.percentile(bs[:, 0], 97.5):.4f}] | "
                 f"{ci(bs[:, 0] - bs[:, 1], pt[0] - pt[1])} | {ci(bs[:, 0] - bs[:, 2], pt[0] - pt[2])} |")
lines += ["", "## Pooled periods (mean of window scores; bootstrap draws combined across windows)", "",
          f"| period | {NAME} | {NAME} - naive | {NAME} - purchases-only | P({NAME} > purchases-only) |",
          "|---|---|---|---|---|"]
for name, ws in (("all 7", range(7)), ("pre-COVID (Jun 2019-Jan 2020)", range(4)), ("COVID (Feb-Jul 2020)", range(4, 7))):
    bs = np.mean([boots[w] for w in ws], axis=0)
    d1, d2 = bs[:, 0] - bs[:, 1], bs[:, 0] - bs[:, 2]
    f = lambda v: f"{v.mean():+.4f} [{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]"  # noqa: E731
    lines.append(f"| {name} | {bs[:, 0].mean():.4f} | {f(d1)} | {f(d2)} | {(d2 > 0).mean():.3f} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
