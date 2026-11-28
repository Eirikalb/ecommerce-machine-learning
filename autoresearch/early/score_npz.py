"""Score window_dump.py / diag_dump.py outputs: model vs naive, units captured and winners caught at W=0..3.

Usage: python score_npz.py <min articles per department> <name=path.npz> [<name=path.npz> ...] [--group G]
Departments with at least <min> test articles are scored (the harness uses 30). Score = mean units captured W=1..3.
Bootstrap: 1000 resamples of departments, 95% interval of (model - naive) score, paired.
--group G: score only articles whose index_group_name == G.
"""
import sys

import numpy as np
import pandas as pd

args = [x for x in sys.argv[1:]]
grp_only = ""
if "--group" in args:
    i = args.index("--group")
    grp_only = args[i + 1]
    del args[i:i + 2]
MIN = int(args[0])
RNG = np.random.default_rng(0)


def per_group(y, grp, p):
    out = []
    for g in np.unique(grp):
        i = np.where(grp == g)[0]
        k = max(1, int(len(i) * 0.1))
        tt = np.argsort(-y[i], kind="stable")[:k]
        pt = np.argsort(-p[i], kind="stable")[:k]
        out.append((y[i][pt].sum(), y[i][tt].sum(), len(np.intersect1d(tt, pt)), k))
    return np.array(out, dtype=float)


for spec in args[1:]:
    name, path = spec.split("=", 1)
    z = np.load(path, allow_pickle=True)
    grp = z["grp"]
    keep = np.ones(len(grp), bool)
    if grp_only:
        if "index_group_name" in z.files:
            gname = z["index_group_name"]
        else:
            import os
            A = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"),
                                columns=["index_group_no", "index_group_name"]).drop_duplicates("index_group_no")
            gname = pd.Series(z["index_group"]).map(A.set_index("index_group_no")["index_group_name"]).values
        keep &= gname == grp_only
    vc = pd.Series(grp[keep]).value_counts()
    keep &= pd.Series(grp).map(vc).fillna(0).values >= MIN
    y, grp = z["y"][keep], grp[keep]
    arr = {("model", W): per_group(y, grp, z[f"p{W}"][keep]) for W in (0, 1, 2, 3)}
    arr.update({("naive", W): per_group(y, grp, z[f"naive{W}"][keep]) for W in (1, 2, 3)})
    uc = {k: v[:, 0].sum() / v[:, 1].sum() for k, v in arr.items()}
    wc = {k: v[:, 2].sum() / v[:, 3].sum() for k, v in arr.items()}
    n = len(arr[("model", 1)])
    sc = lambda src, ix: np.mean([arr[(src, W)][ix, 0].sum() / arr[(src, W)][ix, 1].sum() for W in (1, 2, 3)])  # noqa
    full = np.arange(n)
    d = [sc("model", ix) - sc("naive", ix) for ix in (RNG.integers(0, n, n) for _ in range(1000))]
    print(f"{name}: {keep.sum()} articles, {n} departments (>= {MIN}){' in ' + grp_only if grp_only else ''}; "
          f"score model {sc('model', full):.4f}  naive {sc('naive', full):.4f}  "
          f"diff {sc('model', full) - sc('naive', full):+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]")
    print("   units captured  W0 {:.3f} | model W1-3 {:.3f} {:.3f} {:.3f} | naive {:.3f} {:.3f} {:.3f}".format(
        uc[("model", 0)], *[uc[("model", W)] for W in (1, 2, 3)], *[uc[("naive", W)] for W in (1, 2, 3)]))
    print("   winners caught  W0 {:.3f} | model W1-3 {:.3f} {:.3f} {:.3f} | naive {:.3f} {:.3f} {:.3f}".format(
        wc[("model", 0)], *[wc[("model", W)] for W in (1, 2, 3)], *[wc[("naive", W)] for W in (1, 2, 3)]))
