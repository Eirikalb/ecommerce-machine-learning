"""E10 robustness + error analysis from diag_preds.py outputs (base = c6493d5 model, img = d53a95a).

Usage: python diag_e10.py <preds dir>
Same metric as eval_v2 / rolling_eval: top 10% per department (int(n * 0.1), min 1), scored departments only.
Bootstrap: 200 resamples of test articles within each department (as rolling_eval), paired: the same resample scores
both models, so the interval is on the difference.
"""
import os, sys
import numpy as np, pandas as pd

D = sys.argv[1]
ONLY_ERR = "--errors" in sys.argv
if "--log-file" in sys.argv:            # also write everything printed to this file (A/B labels: see --note)
    import builtins
    _lf = open(sys.argv[sys.argv.index("--log-file") + 1], "w")
    _print = builtins.print

    def print(*a, **k):                  # noqa: A001
        _print(*a, **k)
        _print(*a, **{**k, "file": _lf, "flush": True})
    if "--note" in sys.argv:
        print(sys.argv[sys.argv.index("--note") + 1])
WIN = ["2019-06", "2019-08", "2019-10", "2019-12", "2020-02", "2020-04", "2020-06"]
NB = 200
names = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"),
                        columns=["department_no", "department_name", "index_group_name", "index_group_no"])
dname = names.drop_duplicates("department_no").set_index("department_no")["department_name"]
ggname = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"), columns=["garment_group_no",
    "garment_group_name"]).drop_duplicates("garment_group_no").set_index("garment_group_no")["garment_group_name"]
gname = names.drop_duplicates("index_group_no").set_index("index_group_no")["index_group_name"]


def load(tag, i):
    z = np.load(os.path.join(D, f"{tag}_{i}.npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}


def picks(y, p, gidx):
    """boolean arrays: predicted top-k and true top-k per group."""
    pk = np.zeros(len(y), bool); tw = np.zeros(len(y), bool)
    for ix in gidx:
        k = max(1, int(len(ix) * 0.10))
        pk[ix[np.argsort(-p[ix], kind="stable")[:k]]] = True
        tw[ix[np.argsort(-y[ix], kind="stable")[:k]]] = True
    return pk, tw


def uc_wc(y, p, gidx):
    pk, tw = picks(y, p, gidx)
    return y[pk].sum() / max(y[tw].sum(), 1.0), (pk & tw).sum() / tw.sum()


rng = np.random.default_rng(0)
B, I = [load("base", i) for i in range(7)], [load("img", i) for i in range(7)]
prep = []
for b, im in zip(B, I):
    assert (b["ids"] == im["ids"]).all()
    sc = b["scored"].astype(bool)
    y = b["y"][sc]
    g = pd.Series(np.arange(sc.sum())).groupby(b["grp"][sc]).groups
    gidx = [np.asarray(v) for v in g.values()]
    boots = [[rng.choice(ix, len(ix), replace=True) for ix in gidx] for _ in range(NB)]
    prep.append((sc, y, gidx, boots))


def boot(fn_a, fn_b, keys):
    """per window: point and bootstrap of mean over keys of metric(b) - metric(a); fn_*: (window idx) -> {key: pred}"""
    res = []
    for w, (sc, y, gidx, boots) in enumerate(prep):
        pa, pb = fn_a(w), fn_b(w)
        pt = {k: (uc_wc(y, pa[k][sc], gidx), uc_wc(y, pb[k][sc], gidx)) for k in keys}
        bs = []
        for bt in boots:
            ix = np.concatenate(bt); st = np.cumsum([0] + [len(x) for x in bt])
            rg = [np.arange(st[j], st[j + 1]) for j in range(len(bt))]
            yy = y[ix]
            d_uc = d_wc = 0.0
            for k in keys:
                (ua, wa), (ub, wb) = uc_wc(yy, pa[k][sc][ix], rg), uc_wc(yy, pb[k][sc][ix], rg)
                d_uc += (ub - ua) / len(keys); d_wc += (wb - wa) / len(keys)
            bs.append((d_uc, d_wc))
        res.append((pt, np.array(bs)))
    return res


def report(title, res, keys):
    print(f"\n## {title}")
    print("window   | A uc   B uc   diff uc [95% CI]          | A wc   B wc   diff wc [95% CI]")
    tot = np.zeros((NB, 2)); pa_uc = pb_uc = pa_wc = pb_wc = 0
    for w, (pt, bs) in enumerate(res):
        ua = np.mean([pt[k][0][0] for k in keys]); ub = np.mean([pt[k][1][0] for k in keys])
        wa = np.mean([pt[k][0][1] for k in keys]); wb = np.mean([pt[k][1][1] for k in keys])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        print(f"{WIN[w]}  | {ua:.4f} {ub:.4f} {ub - ua:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}] | {wa:.4f} {wb:.4f}"
              f" {wb - wa:+.4f} [{lo[1]:+.4f}, {hi[1]:+.4f}]")
        tot += bs / len(res); pa_uc += ua / 7; pb_uc += ub / 7; pa_wc += wa / 7; pb_wc += wb / 7
    for name, sl in (("pre-COVID (4)", slice(0, 4)), ("COVID (3)", slice(4, 7)), ("all 7", slice(0, 7))):
        part = res[sl]; n = len(part)
        d_uc = np.mean([np.mean([p[k][1][0] - p[k][0][0] for k in keys]) for p, _ in part])
        d_wc = np.mean([np.mean([p[k][1][1] - p[k][0][1] for k in keys]) for p, _ in part])
        bb = sum(b for _, b in part) / n
        lo, hi = np.percentile(bb, [2.5, 97.5], axis=0)
        print(f"{name:14s} diff uc {d_uc:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}]  diff wc {d_wc:+.4f} [{lo[1]:+.4f}, {hi[1]:+.4f}]"
              f"  P(diff uc <= 0) {np.mean(bb[:, 0] <= 0):.3f}")
    print(f"means: A uc {pa_uc:.4f} B uc {pb_uc:.4f}  A wc {pa_wc:.4f} B wc {pb_wc:.4f}")


P = lambda S, key_map: (lambda w: {k: S[w][v] for k, v in key_map.items()})   # noqa: E731
if ONLY_ERR:
    report = boot = lambda *a, **k: None                    # noqa: E731
# 1. the score: mean units_captured over W=1..3
report("Score (W=1..3 mean): base c6493d5 (A) vs images d53a95a (B)",
       boot(P(B, {1: "p1", 2: "p2", 3: "p3"}), P(I, {1: "p1", 2: "p2", 3: "p3"}), [1, 2, 3]), [1, 2, 3])
for W in (1, 2, 3):
    report(f"W={W}: base (A) vs images (B)", boot(P(B, {W: f"p{W}"}), P(I, {W: f"p{W}"}), [W]), [W])
# 2. pre-launch
report("W=0: attributes only (A) vs image only, no attributes (B)", boot(P(B, {0: "p0"}), P(I, {0: "p0_img"}), [0]), [0])
report("W=0: attributes only (A) vs image + launch month/dow (B)", boot(P(B, {0: "p0"}), P(I, {0: "p0_imgcal"}), [0]), [0])
report("W=0: attributes only (A) vs attributes + text + images (B)", boot(P(B, {0: "p0"}), P(I, {0: "p0"}), [0]), [0])

# 3. error analysis at W=1 (and W=0): where do images gain? Pooled over the 7 windows.
rows = []
for w, (b, im) in enumerate(zip(B, I)):
    sc, y, gidx, _ = prep[w]
    for W in (0, 1, 3):
        pkb, tw = picks(y, b[f"p{W}"][sc], gidx)
        pki, _ = picks(y, im[f"p{W}"][sc], gidx)
        rows.append(pd.DataFrame({"win": w, "W": W, "y": y, "tw": tw, "pkb": pkb, "pki": pki,
                                  "dept": b["dept"][sc], "ig": b["index_group"][sc],
                                  "gg": b["garment_group"][sc], "month": (pd.Timestamp("2018-09-20") + pd.to_timedelta(b["fday"][sc], unit="D")).month,
                                  "new": b["psib_any"][sc] == 0}))
E = pd.concat(rows, ignore_index=True)
E["cap_b"] = E["y"] * E["pkb"]; E["cap_i"] = E["y"] * E["pki"]; E["den"] = E["y"] * E["tw"]
E["hit_b"] = E["pkb"] & E["tw"]; E["hit_i"] = E["pki"] & E["tw"]


def table(by, W, min_win=40, top=None):
    t = E[E["W"] == W].groupby(by).agg(winners=("tw", "sum"), hit_b=("hit_b", "sum"), hit_i=("hit_i", "sum"),
                                         cap_b=("cap_b", "sum"), cap_i=("cap_i", "sum"), den=("den", "sum"))
    t["uc_base"] = t["cap_b"] / t["den"]; t["uc_img"] = t["cap_i"] / t["den"]; t["d_uc"] = t["uc_img"] - t["uc_base"]
    t["wc_base"] = t["hit_b"] / t["winners"]; t["wc_img"] = t["hit_i"] / t["winners"]; t["d_wc"] = t["wc_img"] - t["wc_base"]
    t = t[t["winners"] >= min_win]
    return t[["winners", "uc_base", "uc_img", "d_uc", "wc_base", "wc_img", "d_wc"]].round(3)


print("\n## Error analysis (pooled over 7 windows; units captured = future units of the department's true top 10% "
      "that the model's top 10% holds, attributed to the subset)")
print("NOTE: the W=0 base model has attributes only; the W=0 image model also has TF-IDF text.")
for W in (0, 1, 3):
    t = table("new", W, 0); t.index = t.index.map({True: "new style", False: "repeat colour"})
    print(f"\n### W={W} new style vs repeat colour\n{t.to_string()}")
t = table("ig", 1, 0); t.index = t.index.map(gname); print(f"\n### W=1 by index group\n{t.to_string()}")
t = table("gg", 1, 30).sort_values("d_uc"); t.index = t.index.map(ggname)
print(f"\n### W=1 by garment group (>= 30 winners)\n{t.to_string()}")
t = table("month", 1, 0); print(f"\n### W=1 by launch month\n{t.to_string()}")
t = table("dept", 1, 25).sort_values("d_uc"); t.index = [f"{dname.get(i, i)} ({i})" for i in t.index]
print(f"\n### W=1 departments with >= 25 winners over the 7 windows: {len(t)}; d_uc > 0 in {(t['d_uc'] > 0).sum()}")
print("lowest 8:\n" + t.head(8).to_string()); print("highest 8:\n" + t.tail(8).to_string())
t = table("dept", 0, 25).sort_values("d_uc"); t.index = [f"{dname.get(i, i)} ({i})" for i in t.index]
print(f"\n### W=0 departments (>= 25 winners): d_uc > 0 in {(t['d_uc'] > 0).sum()} of {len(t)}; highest 6:\n"
      + t.tail(6).to_string())
