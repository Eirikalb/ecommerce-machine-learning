"""E16a/b (the main session's E15a/b): what product photos are worth in gross margin, on full H&M and the Villoid replica.

  dump   run the current model (a30e8be: ridge score + PCA 8 + photo/text MLP in the pre-launch and day-1..3 models)
         and the same model with every image feature removed (E10 / E10_W0 off, MLP probe off; text, history,
         price, season unchanged) on the 7 rolling windows; one subprocess per (variant, window), resumable.
         Saves per test launch: outcome, department, merged product group, index group, early units (days 1-3),
         and the W=0..3 forecasts -> .photo_value/<data>_<variant>/plan<w>.npz
  sim    E47 season simulation (as plan_sim.py on claude/early-v3-ca58e3, E77 Poisson reorders): price 1, cost 0.40,
         outlet 0.20 after week 8; each department buys exactly its weeks 2-8 demand; a share f before launch, the
         rest ordered after 2 days of sales and arriving L = 2 or 4 weeks later. Counting rule: pre-buy equal per
         launch, reorder by units sold in 2 days. Model rule: pre-buy by the W=0 forecast, reorder by the shortfall of a
         Poisson newsvendor quantity (CR 0.6) around the W=2 forecast. Gross margin as % of the best possible; each rule
         at its own best f. Photo value = (model - counting) with photos minus the same without photos.
  groups E16b: units captured (department top 10%) by product group at W=0 and W=1 with and without photos, and the
         season margin by product group.

Usage: python photo_value.py dump --data hm|villoid [--variants full,noimg] [--windows 0,...,6] [--budget 430]
       python photo_value.py sim|groups [--log-file path]
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, ".photo_value")
DATA = {"hm": "~/.cache/hm", "villoid": "~/.cache/hm_villoid"}
# E34: the four other Villoid-size replica samples (independent 2% customer draws), for five-sample margin ranges
DATA.update({f"villoid_s{k}": f"~/.cache/hm_villoid_s{k}" for k in (1, 2, 3, 4)})
NOIMG = {"E10": {"pca": 0, "score": False}, "E10_W0": {"pca": 0, "score": False}, "MLP": {"on": False}}
# E26: no photo features except one ridge score on the 13 readable photo traits of E21 (the "checklist" model)
TRAITS = {"E10": {"pca": 0, "score": False}, "E10_W0": {"pca": 0, "score": False}, "MLP": {"on": False},
          "TRAIT_SCORE": True}
# E27: no CLIP features; garment-pixel colour statistics only (photo_stats.py pixels), in W=0 and W>=1
PIXELS = {"E10": {"pca": 0, "score": False}, "E10_W0": {"pca": 0, "score": False}, "MLP": {"on": False},
          "PHOTO": {"on": True, "w1": True, "src": "pix"}}
# E31: photos as ViT-L/14 ridge + PCA 8 only, no photo + text MLP probe
NOMLP = {"MLP": {"on": False}}
VARIANT_OVR = {"full": None, "noimg": NOIMG, "traits": TRAITS, "pixels": PIXELS, "nomlp": NOMLP}
COST, SALV = 0.40, 0.20
FS = (0.3, 0.5, 0.7, 0.9, 1.0)


def child(data, variant, wi):
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    import runpy
    import early_prepare as ep
    import rolling_eval as rv
    lo, hi = rv.WINDOWS_[wi]
    ep.DATA_DIR = os.path.expanduser(DATA[data])     # before make_window_loader (it copies the module namespace)
    ep.MIN_GROUP_TEST = 30
    ep.load_split = rv.make_window_loader(ep, lo, hi)
    preds = {}
    ep.report = lambda p: preds.update(p)
    ovr = VARIANT_OVR[variant]
    g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__",
                       init_globals={"_OVERRIDE": ovr} if ovr else None)
    st = ep._STATE
    ids = st["test_ids"]
    rows = st["test_rows"]
    arts = st["articles"].reindex(ids)
    out = dict(ids=np.asarray(ids), y=st["y_test"].values.astype(float), grp=st["groups"].values.astype(str),
               scored=np.asarray(st["scored"]), dept=arts["department_no"].values,
               pgroup=st["pgroups"].values.astype(str), igroup=arts["index_group_name"].values.astype(str),
               img_cols=np.array(g["IMG_E"] + ["|"] + g["IMG_E0"]))
    for W in (0, 1, 2, 3):
        out[f"p{W}"] = np.asarray(ep._as_pred(preds[W], ids), dtype=float)
        if W:
            out[f"naive{W}"] = rows[rows["age"] < W].groupby("article_id").size().reindex(ids).fillna(0).values.astype(float)
    seed = os.environ.get("EARLY_SEED", "0")
    d = os.path.join(OUT, f"{data}_{variant}" + ("" if seed == "0" else f"_s{seed}"))
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, f"plan{wi}.npz"), **out)
    print(f"SAVED {data} {variant} seed {seed} window {wi}: {len(ids)} launches, {int(np.sum(st['scored']))} scored, "
          f"image features W>=1 {g['IMG_E']} W0 {g['IMG_E0']}", flush=True)
    os._exit(0)


def vdir(data, variant, seed=0):
    return os.path.join(OUT, f"{data}_{variant}" + ("" if int(seed) == 0 else f"_s{seed}"))


def dump(a):
    t0 = time.time()
    todo = [(s, v, w) for s in map(int, a.seeds.split(",")) for v in a.variants.split(",")
            for w in map(int, a.windows.split(",")) if not os.path.exists(os.path.join(vdir(a.data, v, s), f"plan{w}.npz"))]
    print(f"{a.data}: {len(todo)} runs to do", flush=True)
    for s, v, w in todo:
        if time.time() - t0 > a.budget:
            print("BUDGET stop; run again to resume", flush=True)
            break
        ts = time.time()
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "child", a.data, v, str(w)],
                           capture_output=True, text=True, timeout=560, env={**os.environ, "EARLY_SEED": str(s)})
        last = [x for x in r.stdout.strip().split("\n") if x.startswith("SAVED")]
        print((last[-1][:60] if last else f"FAILED {v} {w}: {r.stderr[-600:]}") + f"  ({time.time() - ts:.0f}s)",
              flush=True)


# ------------------------------------------------------------------------------------------------ season sim
def load(data, variant, seed=0):
    Z = []
    for w in range(7):
        z = dict(np.load(os.path.join(vdir(data, variant, seed), f"plan{w}.npz"), allow_pickle=True))
        s = z["scored"]
        for k in [k for k in z if isinstance(z[k], np.ndarray) and z[k].shape == s.shape and k != "scored"]:
            z[k] = z[k][s]
        z["G"] = [np.asarray(ix) for ix in pd.Series(z["grp"]).groupby(z["grp"]).groups.values()]
        Z.append(z)
    return Z


def split(total, w, n):
    w = np.clip(np.asarray(w, float), 0, None)
    return total * w / w.sum() if w.sum() > 0 else np.full(n, total / n)


def season(y, I, R, arrive):
    """per-launch profit: weeks 2-8 demand spread evenly over 7 weeks, reorder arrives in week `arrive`."""
    rem, val = I.copy(), np.zeros(len(y))
    for wk in range(1, 8):
        if wk == arrive:
            rem = rem + R
        s = np.minimum(rem, y / 7)
        val += s
        rem -= s
    return val + SALV * rem - COST * (I + R)


def run(z, f, L, rule):
    from scipy.stats import poisson
    y = z["y"]
    I, R = np.zeros(len(y)), np.zeros(len(y))
    for idx in z["G"]:
        V = y[idx].sum()
        if rule == "naive":
            I[idx] = split(f * V, np.ones(len(idx)), len(idx))
            R[idx] = split((1 - f) * V, z["naive2"][idx], len(idx))
        else:
            I[idx] = split(f * V, np.expm1(z["p0"][idx]), len(idx))
            tgt = poisson.ppf(0.6, np.maximum(split(V, np.exp(z["p2"][idx]), len(idx)), 1e-6))
            short = np.maximum(tgt - I[idx], 0)
            R[idx] = split((1 - f) * V, short if short.sum() > 0 else np.exp(z["p2"][idx]), len(idx))
    return season(y, I, R, 1 + L)


def margin(prof, y):
    return 100 * prof.sum() / ((1 - COST) * y.sum())


def sim(say):
    say("E16a: what photos are worth in the season P&L (E47 simulation, Poisson reorders, 7 windows, seed 0).")
    say("Gross margin as % of the best possible; each rule at its own best pre-buy share f; mean over windows.")
    res = {}
    for data in ("villoid", "hm"):
        Zf, Zn = load(data, "full"), load(data, "noimg")
        assert all((a["ids"] == b["ids"]).all() for a, b in zip(Zf, Zn))
        n = sum(len(z["y"]) for z in Zf)
        say(f"\n{data}: {n} scored launches over 7 windows "
            f"({'online only, 2% of customers' if data == 'villoid' else 'all customers and channels'})")
        sys.path.insert(0, HERE)
        import rolling_eval as rv
        for W in (0, 1, 2, 3):
            r = [[rv.fast_wg(z["y"], z[f"p{W}"], z["G"]) for z in Z] for Z in (Zf, Zn)]
            nv = [rv.fast_wg(z["y"], z[f"naive{W}"], z["G"]) for z in Zf] if W else None
            say(f"  W={W}: units captured with photos {np.mean([x[0] for x in r[0]]):.4f} (winners caught "
                f"{np.mean([x[1] for x in r[0]]):.3f}), without {np.mean([x[0] for x in r[1]]):.4f} "
                f"({np.mean([x[1] for x in r[1]]):.3f})" +
                (f", counting rule {np.mean([x[0] for x in nv]):.4f}" if nv else ""))
        say("| lead time | rule | " + " | ".join(f"f = {f:.0%}" for f in FS) + " | best f | margin at best | gain over counting |")
        say("|---|---|" + "---|" * len(FS) + "---|---|---|")
        for L in (2, 4):
            tab = {}
            for name, Z, rule in (("counting rule", Zf, "naive"), ("model, with photos", Zf, "model"),
                                  ("model, no photos", Zn, "model")):
                per = np.array([[margin(run(z, f, L, rule), z["y"]) for f in FS] for z in Z])   # windows x f
                v = per.mean(0)
                j = int(np.argmax(v))
                tab[name] = (FS[j], v[j], per[:, j], v)
            nb = tab["counting rule"][1]
            for name, (fb, vb, _, v) in tab.items():
                say(f"| {L} weeks | {name} | " + " | ".join(f"{x:.1f}%" for x in v) + f" | {fb:.0%} | {vb:.1f}% | "
                    + ("–" if name == "counting rule" else f"{vb - nb:+.1f}") + " |")
            gf, gn = tab["model, with photos"][1] - nb, tab["model, no photos"][1] - nb
            dw = tab["model, with photos"][2] - tab["model, no photos"][2]
            say(f"\n{data}, {L}-week lead time: gain over counting {gf:+.2f} with photos, {gn:+.2f} without -> "
                f"photos are worth **{gf - gn:+.2f} points** of the achievable gross margin "
                f"(windows with photos ahead: {int((dw > 0).sum())}/7; per window {np.round(dw, 2).tolist()})\n")
            res[(data, L)] = (gf, gn, gf - gn, int((dw > 0).sum()))
    say("summary (points of the achievable gross margin; x 0.6 = points of sales):")
    for (data, L), (gf, gn, d, up) in res.items():
        say(f"  {data:<8} {L}-week lead: model gain {gf:+.2f} with photos / {gn:+.2f} without; photos {d:+.2f} "
            f"({0.6 * d:+.2f}% of sales), {up}/7 windows")


# ------------------------------------------------------------------------------------------------ groups
PG_ORDER = ["Garment Upper body", "Garment Lower body", "Garment Full body", "Accessories", "Shoes", "Underwear",
            "Swimwear", "Socks & Tights", "Nightwear"]


def uc_by_group(z, p):
    """department top 10% (as the score); units of the predicted top 10% that fall in product group G over the units
    of the true top 10% in G, summed over departments."""
    num, den = {}, {}
    for idx in z["G"]:
        k = max(1, int(len(idx) * 0.1))
        tt = idx[np.argsort(-z["y"][idx], kind="stable")[:k]]
        pt = idx[np.argsort(-p[idx], kind="stable")[:k]]
        for i in pt:
            num[z["pgroup"][i]] = num.get(z["pgroup"][i], 0) + z["y"][i]
        for i in tt:
            den[z["pgroup"][i]] = den.get(z["pgroup"][i], 0) + z["y"][i]
    return num, den


def groups(say):
    say("E16b: where photos help - units captured (department top 10%) by product group, with and without photos.")
    for data in ("villoid", "hm"):
        Zf, Zn = load(data, "full"), load(data, "noimg")
        pg = pd.Series(np.concatenate([z["pgroup"] for z in Zf])).value_counts()
        say(f"\n{data}: launches by product group: {pg.to_dict()}")
        say("| product group | true top-10% units | W=0 with | W=0 without | W=0 photo gain | windows up | "
            "W=1 with | W=1 without | W=1 photo gain | windows up |")
        say("|---|---|---|---|---|---|---|---|---|---|")
        stats = {}
        for W in (0, 1):
            for name, Z in (("with", Zf), ("without", Zn)):
                for wi, z in enumerate(Z):
                    nm, dn = uc_by_group(z, z[f"p{W}"])
                    for gname in dn:
                        stats.setdefault((gname, W, name), []).append((nm.get(gname, 0.0), dn[gname]))
        groups_ = [g for g in PG_ORDER if (g, 0, "with") in stats] + \
                  sorted({k[0] for k in stats} - set(PG_ORDER))
        for gname in groups_:
            cells = []
            den_total = sum(d for _, d in stats[(gname, 0, "with")])
            for W in (0, 1):
                a = stats[(gname, W, "with")]
                b = stats[(gname, W, "without")]
                ua = sum(x for x, _ in a) / sum(d for _, d in a)
                ub = sum(x for x, _ in b) / sum(d for _, d in b)
                up = sum((x1 / max(d1, 1e-9)) > (x2 / max(d2, 1e-9)) for (x1, d1), (x2, d2) in zip(a, b))
                cells += [f"{ua:.3f}", f"{ub:.3f}", f"{ua - ub:+.3f}", f"{up}/{len(a)}"]
            say(f"| {gname} | {den_total:,.0f} | " + " | ".join(cells) + " |")
        # season margin by product group (2-week lead, each rule at its own overall best f, as in the sim)
        def best_f(Z, rule):
            return FS[int(np.argmax([np.mean([margin(run(z, f, 2, rule), z["y"]) for z in Z]) for f in FS]))]
        fn_, ff_, fnn_ = best_f(Zf, "naive"), best_f(Zf, "model"), best_f(Zn, "model")
        say(f"\n{data}: season gross margin by product group (2-week lead time; pre-buy share at each rule's overall "
            f"best: counting {fn_:.0%}, with photos {ff_:.0%}, without {fnn_:.0%}; % of the group's best possible; "
            f"share = the group's part of the total photo value in margin)")
        say("| product group | true winners | counting | model with photos | model without | photo value (points) | "
            "share of photo value |")
        say("|---|---|---|---|---|---|---|")
        acc, nwin = {}, {}
        for z_f, z_n in zip(Zf, Zn):
            pn, pf_, pnn = run(z_f, fn_, 2, "naive"), run(z_f, ff_, 2, "model"), run(z_n, fnn_, 2, "model")
            for idx in z_f["G"]:
                k = max(1, int(len(idx) * 0.1))
                for i in idx[np.argsort(-z_f["y"][idx], kind="stable")[:k]]:
                    nwin[z_f["pgroup"][i]] = nwin.get(z_f["pgroup"][i], 0) + 1
            for gname in np.unique(z_f["pgroup"]):
                m = z_f["pgroup"] == gname
                a = acc.setdefault(gname, np.zeros(4))
                a += [pn[m].sum(), pf_[m].sum(), pnn[m].sum(), (1 - COST) * z_f["y"][m].sum()]
        tot = sum(a[1] - a[2] for a in acc.values())
        for gname in [g for g in PG_ORDER if g in acc] + sorted(set(acc) - set(PG_ORDER)):
            a = acc[gname]
            say(f"| {gname} | {nwin.get(gname, 0)} | {100 * a[0] / a[3]:.1f}% | {100 * a[1] / a[3]:.1f}% | "
                f"{100 * a[2] / a[3]:.1f}% | {100 * (a[1] - a[2]) / a[3]:+.1f} | {100 * (a[1] - a[2]) / tot:.0f}% |")


def buckets(say):
    """E20: does the photo score help most for launches with zero or one early sale? Department top 10% as usual;
    per early-sales bucket: units of the predicted top 10% falling in the bucket / units of the true top 10% in it
    (summed over departments and windows), and the within-bucket ranking accuracy (Spearman of forecast vs outcome
    inside department x bucket cells with >= 10 launches, launch-weighted) - the part counting sales cannot do."""
    say("E20: photo value by early-sales bucket. A launch is first seen through its first sale, so every launch has "
        "sold >= 1 unit by day 1: there is no zero bucket in this data. Within department x bucket cells (>= 10 "
        "launches): units captured by the cell's predicted top 10% over its true top 10%, and Spearman of forecast vs "
        "outcome (launch-weighted). Inside a cell every launch has the same early units, so counting sales is random "
        "there.")
    for data in ("villoid", "hm"):
        Zf, Zn = load(data, "full"), load(data, "noimg")
        for W, edges, labels in ((1, [1, 2], ["1 sold on day 1", "2+ sold"]),
                                 (2, [1, 2, 3], ["1 sold in 2 days", "2 sold", "3+ sold"])):
            say(f"\n| {data}, W={W} | launches | share of launches | share of winner units (dept top 10%) | "
                f"cells | units captured in cell, with / without photos | gain (windows up) | Spearman with / without |")
            say("|---|---|---|---|---|---|---|---|")
            stats = {}
            n_all = sum(len(z["y"]) for z in Zf)
            for z_f, z_n in zip(Zf, Zn):
                e = z_f[f"naive{W}"]
                b = np.clip(np.digitize(e, edges[1:]), 0, len(edges) - 1)
                win = np.zeros(len(e), bool)
                for idx in z_f["G"]:
                    win[idx[np.argsort(-z_f["y"][idx], kind="stable")[:max(1, int(len(idx) * 0.1))]]] = True
                for j in range(len(edges)):
                    st = stats.setdefault(j, {"n": 0, "win": 0.0, "cells": 0, "up": 0, "nwin": 0,
                                              "uc": {"with": np.zeros(2), "without": np.zeros(2)},
                                              "rho": {"with": [], "without": []}})
                    st["n"] += int((b == j).sum())
                    st["win"] += z_f["y"][win & (b == j)].sum()
                    wsum = {"with": np.zeros(2), "without": np.zeros(2)}
                    for idx in z_f["G"]:
                        ix = idx[b[idx] == j]
                        if len(ix) < 10:
                            continue
                        st["cells"] += 1
                        k = max(1, int(len(ix) * 0.1))
                        tt = ix[np.argsort(-z_f["y"][ix], kind="stable")[:k]]
                        for name, p in (("with", z_f[f"p{W}"]), ("without", z_n[f"p{W}"])):
                            pt = ix[np.argsort(-p[ix], kind="stable")[:k]]
                            wsum[name] += [z_f["y"][pt].sum(), z_f["y"][tt].sum()]
                            if np.std(z_f["y"][ix]) > 0:
                                st["rho"][name].append((pd.Series(p[ix]).rank().corr(pd.Series(z_f["y"][ix]).rank()),
                                                        len(ix)))
                    for name in ("with", "without"):
                        st["uc"][name] += wsum[name]
                    if wsum["with"][1] > 0:
                        st["nwin"] += 1
                        st["up"] += int(wsum["with"][0] > wsum["without"][0])
            tot_win = sum(st["win"] for st in stats.values())
            for j, lab in enumerate(labels):
                st = stats[j]
                u = {k: st["uc"][k][0] / st["uc"][k][1] if st["uc"][k][1] > 0 else np.nan for k in ("with", "without")}
                rh = {k: (sum(r * n for r, n in st["rho"][k] if np.isfinite(r)) /
                          max(sum(n for r, n in st["rho"][k] if np.isfinite(r)), 1)) for k in ("with", "without")}
                say(f"| {lab} | {st['n']} | {st['n'] / n_all:.1%} | {st['win'] / tot_win:.1%} | {st['cells']} | "
                    f"{u['with']:.3f} / {u['without']:.3f} | {u['with'] - u['without']:+.3f} ({st['up']}/{st['nwin']}) | "
                    f"{rh['with']:.3f} / {rh['without']:.3f} |")


def substitute(say, var):
    """E26 / E27: how much of the photo features' value a cheaper substitute recovers."""
    sys.path.insert(0, HERE)
    import rolling_eval as rv
    lab = {"traits": "13-trait checklist", "pixels": "garment-pixel colour stats",
           "nomlp": "photos without the MLP probe"}[var]
    if var == "nomlp":
        say("E31: photo value without the photo + text MLP probe (photos as ViT-L/14 ridge score + 8 PCA dims only), "
            "the conservative figure if the probe's window gain is not trusted out of sample (E30).")
    elif var == "traits":
        say("E26: the photo checklist. The 'traits' model has no photo features except one out-of-fold ridge score on "
            "the 13 readable traits of E21 (zero-shot prompt pairs on the ViT-L/14 photo).")
    else:
        say("E27: pixel colour statistics, no CLIP. The 'pixels' model has no CLIP features; instead 16 colour statistics "
            "of the garment pixels (background excluded): brightness, contrast, saturation, garment area, dominant colour "
            "(RGB, saturation, value, share), colourfulness, neutral / dark / light shares, circular hue.")
    say("Recovery = (substitute - no photos) / (photos - no photos). Margin: E47 season simulation as E16a, each rule at "
        "its own best pre-buy share; windows = windows where the substitute beats no photos (units captured).")
    for data in ("villoid", "hm"):
        Z = {v: load(data, v) for v in ("full", "noimg", var)}
        say(f"\n{data}:")
        say(f"| measure | photos (current model) | no photos | {lab} | share of the photo value recovered |")
        say("|---|---|---|---|---|")
        for W in (0, 1):
            per = {v: [rv.fast_wg(z["y"], z[f"p{W}"], z["G"])[0] for z in Z[v]] for v in Z}
            u = {v: np.mean(per[v]) for v in Z}
            up = sum(a > b for a, b in zip(per[var], per["noimg"]))
            say(f"| units captured W={W} | {u['full']:.4f} | {u['noimg']:.4f} | {u[var]:.4f} ({up}/7 above none) | "
                f"{(u[var] - u['noimg']) / (u['full'] - u['noimg']):.0%} |")
        for L in (2, 4):
            nb = max(np.mean([margin(run(z, f, L, "naive"), z["y"]) for z in Z["full"]]) for f in FS)
            m = {v: max(np.mean([margin(run(z, f, L, "model"), z["y"]) for z in Z[v]]) for f in FS) for v in Z}
            say(f"| margin gain over counting, {L}-week lead (points) | {m['full'] - nb:+.2f} | {m['noimg'] - nb:+.2f} | "
                f"{m[var] - nb:+.2f} | {(m[var] - m['noimg']) / (m['full'] - m['noimg']):.0%} |")


def places(say, seeds=(0, 1, 2, 3, 4)):
    """E28: where photos matter most. Per product group and per department, over 5 seeds (LightGBM bags and the photo
    network retrained per seed; the spread is model randomness, not sampling error): the photo value in season margin
    points on the replica (2-week lead, each variant at its own best pre-buy share) and in units captured (department
    top 10%, W=0 and W=1, pooled over the 7 windows) on full H&M."""
    art = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"),
                          columns=["department_no", "department_name"]).drop_duplicates("department_no")
    dname = dict(zip(art["department_no"].astype(str), art["department_name"]))

    def margins(data, s):
        Zf, Zn = load(data, "full", s), load(data, "noimg", s)
        best = {}
        for v, Z in (("full", Zf), ("noimg", Zn)):
            best[v] = FS[int(np.argmax([np.mean([margin(run(z, f, 2, "model"), z["y"]) for z in Z]) for f in FS]))]
        acc = {}
        for zf, zn in zip(Zf, Zn):
            pf, pn = run(zf, best["full"], 2, "model"), run(zn, best["noimg"], 2, "model")
            for key, lab in ((zf["pgroup"], "pg"), (zf["grp"], "dep")):
                for k in np.unique(key):
                    m = key == k
                    a = acc.setdefault((lab, k), np.zeros(4))
                    a += [pf[m].sum(), pn[m].sum(), (1 - COST) * zf["y"][m].sum(), m.sum()]
        return acc

    def units(data, s):
        Zf, Zn = load(data, "full", s), load(data, "noimg", s)
        acc = {}
        for zf, zn in zip(Zf, Zn):
            for W in (0, 1):
                for v, z in (("full", zf), ("noimg", zn)):
                    nm, dn = uc_by_group(z, z[f"p{W}"])          # by product group
                    for g in dn:
                        a = acc.setdefault(("pg", g, W, v), np.zeros(2))
                        a += [nm.get(g, 0.0), dn[g]]
                    for idx in z["G"]:                           # by department
                        k = max(1, int(len(idx) * 0.1))
                        d = z["grp"][idx[0]]
                        a = acc.setdefault(("dep", d, W, v), np.zeros(3))
                        a += [z["y"][idx[np.argsort(-z[f"p{W}"][idx], kind="stable")[:k]]].sum(),
                              z["y"][idx[np.argsort(-z["y"][idx], kind="stable")[:k]]].sum(), len(idx)]
        return acc
    M = [margins("villoid", s) for s in seeds]
    U = [units("hm", s) for s in seeds]

    def rng(v):
        v = np.asarray(v, float)
        return f"{v.mean():+.2f} [{v.min():+.2f}, {v.max():+.2f}]"

    def rng3(v):
        v = np.asarray(v, float)
        return f"{v.mean():+.3f} [{v.min():+.3f}, {v.max():+.3f}]"
    say(f"E28: where photos matter most - photo value (current model minus the same model without photo features), mean "
        f"and [min, max] over {len(seeds)} seeds. Replica = Villoid-size margin points (2-week reorder lead); H&M = "
        f"units captured gain, department top 10%, pooled over the 7 windows.")
    say("\n| Product group | replica launches | replica margin value (points of the group's achievable margin) | "
        "share of the replica's total photo value | H&M units captured gain, before launch | after day 1 |")
    say("|---|---|---|---|---|---|")
    pgs = [g for g in PG_ORDER if ("pg", g) in M[0]]
    tot = [sum(a[0] - a[1] for k, a in m.items() if k[0] == "pg") for m in M]
    for g in pgs:
        mv = [100 * (m[("pg", g)][0] - m[("pg", g)][1]) / m[("pg", g)][2] for m in M]
        sh = [100 * (m[("pg", g)][0] - m[("pg", g)][1]) / t for m, t in zip(M, tot)]
        ug = {W: [u[("pg", g, W, "full")][0] / u[("pg", g, W, "full")][1] - u[("pg", g, W, "noimg")][0] /
                  u[("pg", g, W, "noimg")][1] for u in U] for W in (0, 1)}
        say(f"| {g} | {int(M[0][('pg', g)][3] / 1)} | {rng(mv)} | {np.mean(sh):.0f}% | {rng3(ug[0])} | {rng3(ug[1])} |")
    # departments on full H&M (units captured), with the replica margin where the department has >= 300 replica launches
    rows = []
    for key in [k for k in U[0] if k[0] == "dep" and k[2] == 0 and k[3] == "full"]:
        d = key[1]
        n = U[0][key][2]
        if n < 150:
            continue
        g0 = [u[("dep", d, 0, "full")][0] / u[("dep", d, 0, "full")][1] - u[("dep", d, 0, "noimg")][0] /
              u[("dep", d, 0, "noimg")][1] for u in U]
        g1 = [u[("dep", d, 1, "full")][0] / u[("dep", d, 1, "full")][1] - u[("dep", d, 1, "noimg")][0] /
              u[("dep", d, 1, "noimg")][1] for u in U]
        mm = [100 * (m[("dep", d)][0] - m[("dep", d)][1]) / m[("dep", d)][2] for m in M] \
            if ("dep", d) in M[0] and M[0][("dep", d)][3] >= 300 else None
        rows.append((d, dname.get(d, d), int(n), g0, g1, mm))
    rows.sort(key=lambda r: -np.mean(r[3]))
    say(f"\nDepartments on full H&M with >= 150 scored launches over the 7 windows ({len(rows)}): units captured gain "
        f"from photos. 'All 5' = positive on every seed. Replica margin shown where the department has >= 300 replica "
        f"launches.")
    say("\n| Department | launches | gain before launch | seeds > 0 | gain after day 1 | seeds > 0 | replica margin value |")
    say("|---|---|---|---|---|---|---|")
    for r in rows[:15] + [None] + rows[-12:]:
        if r is None:
            say("| ... | | | | | | |")
            continue
        say(f"| {r[1]} | {r[2]} | {rng3(r[3])} | {sum(x > 0 for x in r[3])}/5 | {rng3(r[4])} | "
            f"{sum(x > 0 for x in r[4])}/5 | {rng(r[5]) if r[5] else '-'} |")
    pos = [r for r in rows if all(x > 0 for x in r[3]) and all(x > 0 for x in r[4])]
    neg = [r for r in rows if np.mean(r[3]) <= 0 and np.mean(r[4]) <= 0]
    say(f"\nPhotos help in every seed before launch and after day 1 in {len(pos)} of {len(rows)} departments; they "
        f"don't help on average at either point in {len(neg)}: " + ", ".join(r[1] for r in neg) + ".")
    R = pd.DataFrame([(r[0], r[1], r[2], np.mean(r[3]), np.min(r[3]), np.max(r[3]), np.mean(r[4]), np.min(r[4]),
                       np.max(r[4]), np.mean(r[5]) if r[5] else np.nan) for r in rows],
                     columns=["department_no", "department", "launches", "w0_gain", "w0_min", "w0_max", "w1_gain",
                              "w1_min", "w1_max", "replica_margin_points"])
    R.to_csv(os.path.join(HERE, "photo_places_departments.csv"), index=False)


SAMPLES = ("villoid", "villoid_s1", "villoid_s2", "villoid_s3", "villoid_s4")


def _best(Z, L, rule):
    """margin (% of achievable) at the rule's own best pre-buy share, mean over windows; per-window margins at it."""
    per = np.array([[margin(run(z, f, L, rule), z["y"]) for f in FS] for z in Z])
    j = int(np.argmax(per.mean(0)))
    return per.mean(0)[j], per[:, j], FS[j]


def shipvalue(say):
    """E34: the margin value of the shipped default (photos as ridge + PCA 8, no network) on the five Villoid-size
    replica samples (independent 2% customer draws), seed 0, 7 windows; the full model (with the network) on sample 0
    for reference."""
    sys.path.insert(0, HERE)
    import rolling_eval as rv
    say("E34: what the shipped default is worth at Villoid's size - season gross margin (E47 simulation, as E16a) of "
        "the frozen default (photos as ViT-L/14 ridge + PCA 8, no photo + text network) minus the same model without "
        "photo features, on five independent replica samples (2% of customers each, online), 7 rolling windows, seed "
        "0. Each rule at its own best pre-buy share.")
    say("\n| sample | scored launches | W=0 units captured with / without | W=1 with / without | margin value, 2-week "
        "lead | windows ahead | 4-week lead | windows ahead |")
    say("|---|---|---|---|---|---|---|---|")
    V = {2: [], 4: []}
    for data in SAMPLES:
        Zs, Zn = load(data, "nomlp"), load(data, "noimg")
        assert all((a["ids"] == b["ids"]).all() for a, b in zip(Zs, Zn))
        u = {W: [np.mean([rv.fast_wg(z["y"], z[f"p{W}"], z["G"])[0] for z in Z]) for Z in (Zs, Zn)] for W in (0, 1)}
        cells = []
        for L in (2, 4):
            ms, ps, _ = _best(Zs, L, "model")
            mn, pn, _ = _best(Zn, L, "model")
            V[L].append(ms - mn)
            cells += [f"{ms - mn:+.2f}", f"{int(((ps - pn) > 0).sum())}/7"]
        say(f"| {data} | {sum(len(z['y']) for z in Zs)} | {u[0][0]:.4f} / {u[0][1]:.4f} | {u[1][0]:.4f} / "
            f"{u[1][1]:.4f} | " + " | ".join(cells) + " |")
    for L in (2, 4):
        v = np.array(V[L])
        say(f"\n{L}-week reorder lead: photo value of the shipped default {v.mean():+.2f} points of the achievable gross "
            f"margin, range {v.min():+.2f} .. {v.max():+.2f} over the five samples ({0.6 * v.mean():+.2f}% of sales, "
            f"{0.6 * v.min():+.2f} .. {0.6 * v.max():+.2f})")
    Zf, Zn = load("villoid", "full"), load("villoid", "noimg")
    say(f"\nFor reference, sample 0 with the network (a30e8be): " + ", ".join(
        f"{L}-week lead {(_best(Zf, L, 'model')[0] - _best(Zn, L, 'model')[0]):+.2f}" for L in (2, 4)) + " points.")
    return V


def deptselect(say):
    """E35: which departments' pre-launch ranking is worth the photo embeddings, with the no-network model. Product
    groups: replica margin value over the five samples and H&M units captured (seed 0). Department selection: rank H&M
    departments by the pre-launch photo gain on the design windows 0-3, then on the confirmation windows 4-6 use photos
    only in the top-k departments (the other departments keep the no-photo forecasts) and count how much of the
    all-photos margin value (replica, five samples) and pre-launch units gain (H&M) that keeps."""
    sys.path.insert(0, HERE)
    import rolling_eval as rv
    art = pd.read_parquet(os.path.expanduser("~/.cache/hm/articles.parquet"),
                          columns=["department_no", "department_name"]).drop_duplicates("department_no")
    dname = dict(zip(art["department_no"].astype(str), art["department_name"]))
    Hs, Hn = load("hm", "nomlp"), load("hm", "noimg")
    R = {d: (load(d, "nomlp"), load(d, "noimg")) for d in SAMPLES}
    say("E35: where the shipped default's photos pay (photos as ridge + PCA 8, no network, vs no photo features).")
    # --- product groups
    say("\n| Product group | H&M launches (7 windows) | H&M gain before launch (units captured) | after day 1 | replica "
        "margin value, points of the group's achievable margin (mean [min, max], 5 samples) | share of the photo value |")
    say("|---|---|---|---|---|---|")

    def group_margin(Zs, Zn, key):
        fs_, fn_ = _best(Zs, 2, "model")[2], _best(Zn, 2, "model")[2]
        acc = {}
        for zs, zn in zip(Zs, Zn):
            ps, pn = run(zs, fs_, 2, "model"), run(zn, fn_, 2, "model")
            for k in np.unique(zs[key]):
                m = zs[key] == k
                a = acc.setdefault(k, np.zeros(3))
                a += [ps[m].sum(), pn[m].sum(), (1 - COST) * zs["y"][m].sum()]
        return acc
    GM = [group_margin(*R[d], "pgroup") for d in SAMPLES]
    tot = [sum(a[0] - a[1] for a in g.values()) for g in GM]
    for g in [x for x in PG_ORDER if x in GM[0]]:
        ug = []
        for W in (0, 1):
            s = [uc_by_group(z, z[f"p{W}"]) for z in Hs]
            n = [uc_by_group(z, z[f"p{W}"]) for z in Hn]
            ug.append(sum(x[0].get(g, 0) for x in s) / sum(x[1].get(g, 0) for x in s)
                      - sum(x[0].get(g, 0) for x in n) / sum(x[1].get(g, 0) for x in n))
        mv = np.array([100 * (m[g][0] - m[g][1]) / m[g][2] for m in GM if g in m and m[g][2] > 0])
        sh = np.mean([100 * (m[g][0] - m[g][1]) / t for m, t in zip(GM, tot) if g in m])
        cell = (f"{mv.mean():+.2f} [{mv.min():+.2f}, {mv.max():+.2f}]" + (f" ({len(mv)} samples with sales)"
                if len(mv) < len(GM) else "")) if len(mv) else "-"
        say(f"| {g} | {sum(int((z['pgroup'] == g).sum()) for z in Hs)} | {ug[0]:+.3f} | {ug[1]:+.3f} | "
            f"{cell} | {sh:.0f}% |")
    # --- department selection: rank on windows 0-3 (H&M, before launch), confirm on windows 4-6
    DES, CON = (0, 1, 2, 3), (4, 5, 6)
    gain = {}
    for wi in DES:
        zs, zn = Hs[wi], Hn[wi]
        for idx in zs["G"]:
            d = zs["grp"][idx[0]]
            k = max(1, int(len(idx) * 0.1))
            best = zs["y"][idx[np.argsort(-zs["y"][idx], kind="stable")[:k]]].sum()
            a = gain.setdefault(d, np.zeros(4))
            a += [zs["y"][idx[np.argsort(-zs["p0"][idx], kind="stable")[:k]]].sum(),
                  zs["y"][idx[np.argsort(-zn["p0"][idx], kind="stable")[:k]]].sum(), best, len(idx)]
    # rank by weeks 2-8 units the photo picks gain per launch (value per embedded photo), not by the relative gain,
    # which favours small, noisy departments
    order = sorted(gain, key=lambda d: -(gain[d][0] - gain[d][1]) / gain[d][3])
    n_launch = {}
    for z in R["villoid"][0]:
        for d in z["grp"]:
            n_launch[d] = n_launch.get(d, 0) + 1
    say(f"\nDepartment selection. Departments ranked by the pre-launch photo gain on H&M windows 0-3 (extra weeks 2-8 "
        f"units in the department's top 10% per launch) "
        f"({len(order)} departments scored there); on windows 4-6 photos are used only in the top k departments, the "
        f"rest keep the no-photo forecasts. Kept = share of the all-photos value on windows 4-6: replica season margin "
        f"(2-week lead, each sample's own best pre-buy share from the all-photos and no-photo runs), H&M pre-launch "
        f"units captured.")

    def hybrid(Zs, Zn, sel, wis):
        out = []
        for wi in wis:
            z = dict(Zs[wi])
            m = np.ones(len(z["grp"]), bool) if sel is None else np.isin(z["grp"], list(sel))
            for W in (0, 1, 2, 3):
                z[f"p{W}"] = np.where(m, Zs[wi][f"p{W}"], Zn[wi][f"p{W}"])
            out.append(z)
        return out
    say("\n| top k departments | share of replica launches with a photo embedded | replica margin value, points (mean "
        "[min, max], 5 samples) | share of the all-photos margin value (pooled) | H&M pre-launch units gain | share of "
        "the all-photos gain |")
    say("|---|---|---|---|---|---|")
    full_m = {}
    for d in SAMPLES:
        Zs, Zn = R[d]
        fs_, fn_ = _best(Zs, 2, "model")[2], _best(Zn, 2, "model")[2]
        full_m[d] = (fs_, fn_, np.mean([margin(run(Zs[w], fs_, 2, "model"), Zs[w]["y"]) for w in CON]),
                     np.mean([margin(run(Zn[w], fn_, 2, "model"), Zn[w]["y"]) for w in CON]))
    hs = np.mean([rv.fast_wg(Hs[w]["y"], Hs[w]["p0"], Hs[w]["G"])[0] for w in CON])
    hn = np.mean([rv.fast_wg(Hn[w]["y"], Hn[w]["p0"], Hn[w]["G"])[0] for w in CON])
    rows = []
    tot_l = sum(n_launch.values())
    full_pts = np.array([full_m[d][2] - full_m[d][3] for d in SAMPLES])
    say(f"| none | 0% | +0.00 | 0% | +0.000 | 0% |")
    for k in (3, 5, 10, 15, 20, 30, 40, len(order)):
        sel = set(order[:k]) if k < len(order) else None      # the last row: every department
        pts = []
        for d in SAMPLES:
            Zs, Zn = R[d]
            fs_, fn_, ms, mn = full_m[d]
            Zh = hybrid(Zs, Zn, sel, CON)
            pts.append(np.mean([margin(run(z, fs_, 2, "model"), z["y"]) for z in Zh]) - mn)
        Hh = hybrid(Hs, Hn, sel, CON)
        hh = np.mean([rv.fast_wg(z["y"], z["p0"], z["G"])[0] for z in Hh])
        share = 1.0 if sel is None else sum(n_launch.get(x, 0) for x in sel) / tot_l
        pts = np.array(pts)
        rows.append((k, share, pts.mean(), pts.min(), pts.max(), pts.sum() / full_pts.sum(), hh - hn,
                     (hh - hn) / (hs - hn)))
        say(f"| {k}{' (all)' if k == len(order) else ''} | {share:.0%} | {pts.mean():+.2f} [{pts.min():+.2f}, "
            f"{pts.max():+.2f}] | {pts.sum() / full_pts.sum():.0%} | {hh - hn:+.3f} | {(hh - hn) / (hs - hn):.0%} |")
    say(f"\nAll photos on windows 4-6: replica {full_pts.mean():+.2f} points [{full_pts.min():+.2f}, {full_pts.max():+.2f}] "
        f"over the five samples; H&M pre-launch units captured {hs:.4f} vs {hn:.4f} without photos ({hs - hn:+.4f}).")
    say("\nTop departments on windows 0-3 (H&M before launch: extra units per launch, units captured gain, launches):")
    for d in order[:12]:
        g = gain[d]
        say(f"  {dname.get(d, d)}: {(g[0] - g[1]) / g[3]:+.2f} units per launch, {(g[0] - g[1]) / g[2]:+.3f} units "
            f"captured, {int(g[3])} H&M launches ({n_launch.get(d, 0)} replica launches over 7 windows)")
    return rows


def traits(say):
    """E26: how much of the photo features' value a 13-trait checklist recovers (photo_traits.py, E21)."""
    substitute(say, "traits")
    # the checklist itself: ridge of department-relative log units on the standardised traits, all launches complete
    # before the last window (Jun 2020)
    CACHE = os.path.expanduser("~/.cache/hm")
    tr = pd.read_parquet(os.path.join(CACHE, "photo_traits.parquet")).set_index("article_id")
    fr = pd.read_parquet(os.path.join(CACHE, "content_frame.parquet"), columns=["article_id", "launch", "department_no",
                                                                               "units"])
    fr = fr[(fr["launch"] < pd.Timestamp("2020-06-01") - pd.Timedelta(days=56)) & fr["article_id"].isin(tr.index)]
    yv = np.log1p(fr["units"].values)
    yv = yv - pd.Series(yv).groupby(fr["department_no"].values).transform("mean").values
    X = tr.reindex(fr["article_id"].values).values.astype(np.float64)
    X = X - pd.DataFrame(X).groupby(fr["department_no"].values).transform("mean").values   # within department
    X = X / X.std(0)
    b = np.linalg.solve(X.T @ X + 10.0 * np.eye(X.shape[1]), X.T @ yv)
    r2 = 1 - ((yv - X @ b) ** 2).sum() / (yv ** 2).sum()
    say(f"\nThe checklist (ridge on the 13 traits, within department, {len(fr)} launches Nov 2018 - Apr 2020; "
        f"R^2 {r2:.3f}): % weeks 2-8 units per +1 SD of the trait, other traits held equal:")
    for name, coef in sorted(zip(tr.columns, b), key=lambda t: -t[1]):
        say(f"  {name.replace('tr_', ''):<12} {100 * (np.exp(coef) - 1):+5.1f}%")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["dump", "sim", "groups", "buckets", "traits", "pixels", "places", "nomlp",
                                     "shipvalue", "deptselect"])
    ap.add_argument("--data", default="villoid", choices=list(DATA))
    ap.add_argument("--variants", default="full,noimg")
    ap.add_argument("--windows", default="0,1,2,3,4,5,6")
    ap.add_argument("--seeds", default="0", help="dump: EARLY_SEED values (E28: 0,1,2,3,4)")
    ap.add_argument("--budget", type=float, default=430)
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
            out.flush()
    if a.what == "dump":
        dump(a)
    elif a.what == "sim":
        sim(say)
    elif a.what == "buckets":
        buckets(say)
    elif a.what == "traits":
        traits(say)
    elif a.what == "pixels":
        substitute(say, "pixels")
    elif a.what == "places":
        places(say)
    elif a.what == "nomlp":
        substitute(say, "nomlp")
    elif a.what == "shipvalue":
        shipvalue(say)
    elif a.what == "deptselect":
        deptselect(say)
    else:
        groups(say)
    os._exit(0)
