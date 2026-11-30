"""E23: visual neighbours as an explainable photo feature.

For each test launch of the 7 rolling windows: its k most similar earlier launches by photo (cosine of the stored
ViT-L/14 embeddings), same department, other products only (other colours of the same product are the sibling-history
feature already), and only launches whose weeks 2-8 had ended before the window opened. Neighbour score = mean (or
similarity-weighted mean) of their department-relative log1p(units weeks 2-8).

  eval     standalone comparison on the scored test launches (from the photo_value.py dumps of the current model):
           within-department Spearman with log units and units captured (department top 10%), for the kNN score at
           k = 5 / 20 / 50, the image-only ridge probe (time-respecting, as photo_traits.py), and a blend of the two
           (average of within-department ranks); per-window wins. (As a model feature this was E11a: k = 5/20/50 lost
           0.002-0.006 pre-launch units and added +0.0007 to the day-1-3 score; not kept.)
  example  buyer-facing format for a few launches of one window -> neighbours_example.md

Usage: python visual_neighbours.py eval [--log-file path] | example --window 2 [--out path]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/hm")
sys.path.insert(0, HERE)


def l14(ids):
    import pyarrow.parquet as pq
    tab = pq.read_table(os.path.join(CACHE, "clip_vitl14.parquet"))
    aid = tab.column("article_id").to_numpy()
    pos = pd.Series(np.arange(len(aid)), index=aid).reindex(ids).values
    ok = np.isfinite(pos)
    E = np.zeros((len(ids), 768), np.float32)
    p = pos[ok].astype(int)
    for j in range(768):
        E[ok, j] = tab.column(f"e{j}").to_numpy()[p]
    return E, ok


def window_data(w):
    import rolling_eval as rv
    lo = pd.Timestamp(rv.WINDOWS_[w][0])
    z = np.load(os.path.join(HERE, ".photo_value", "hm_full", f"plan{w}.npz"), allow_pickle=True)
    s = z["scored"]
    te = pd.DataFrame({"article_id": z["ids"][s].astype(np.int64), "y": z["y"][s], "dept": z["dept"][s],
                       "grp": z["grp"][s], "p0": z["p0"][s]})
    fr = pd.read_parquet(os.path.join(CACHE, "content_frame.parquet"),
                         columns=["article_id", "launch", "department_no", "product_code", "units"])
    pool = fr[fr["launch"] < lo - pd.Timedelta(days=56)].copy()
    pool["rel"] = np.log1p(pool["units"]) - pool.groupby("department_no")["units"].transform(lambda u: np.log1p(u).mean())
    art = pd.read_parquet(os.path.join(CACHE, "articles.parquet"), columns=["article_id", "product_code"])
    te["pc"] = art.set_index("article_id")["product_code"].reindex(te["article_id"].values).values
    return lo, te, pool


def knn_scores(te, pool, ks=(5, 20, 50), keep_nb=False):
    """per test launch: kNN means for each k (plain and similarity-weighted); optionally the neighbour indices."""
    Et, okt = l14(te["article_id"].values)
    Ep, okp = l14(pool["article_id"].values)
    pool = pool[okp].reset_index(drop=True)
    Ep = Ep[okp]
    out = {f"knn{k}": np.full(len(te), np.nan) for k in ks}
    out.update({f"knnw{k}": np.full(len(te), np.nan) for k in ks})
    nbs = {}
    for d, ix in te.groupby("dept").indices.items():
        pm = np.where(pool["department_no"].values == d)[0]
        ix = ix[okt[ix]]
        if len(pm) < max(ks) or len(ix) == 0:
            continue
        S = Et[ix] @ Ep[pm].T                                        # cosine (unit vectors)
        S[te["pc"].values[ix][:, None] == pool["product_code"].values[pm][None, :]] = -2   # other products only
        order = np.argsort(-S, axis=1)[:, :max(ks)]
        rel = pool["rel"].values[pm][order]
        sim = np.take_along_axis(S, order, 1)
        for k in ks:
            out[f"knn{k}"][ix] = rel[:, :k].mean(1)
            wts = np.maximum(sim[:, :k], 0) ** 4
            out[f"knnw{k}"][ix] = (rel[:, :k] * wts).sum(1) / np.maximum(wts.sum(1), 1e-9)
        if keep_nb:   # for display: the 5 most similar past products (one colour each, the most similar)
            pcs = pool["product_code"].values[pm]
            for r, i in enumerate(ix):
                seen, pick, ps = set(), [], []
                for c in range(order.shape[1]):
                    j = order[r, c]
                    if pcs[j] in seen:
                        continue
                    seen.add(pcs[j])
                    pick.append(pm[j])
                    ps.append(sim[r, c])
                    if len(pick) == 5:
                        break
                nbs[i] = (np.array(pick), np.array(ps))
    return out, (nbs, pool) if keep_nb else None


def ridge_score(te, pool):
    E, ok = l14(pool["article_id"].values)
    E, yt = E[ok].astype(np.float64), pool["rel"].values[ok]
    mu = E.mean(0)
    X = E - mu
    w = np.linalg.solve(X.T @ X + 10.0 * np.eye(768), X.T @ (yt - yt.mean()))
    Et, okt = l14(te["article_id"].values)
    return np.where(okt, (Et.astype(np.float64) - mu) @ w, np.nan)


def mlp_score(te, pool):
    """the production-style photo network (E10n settings, one bag, image only + department code), trained on the pool."""
    import style_robust as sr
    E, ok = l14(pool["article_id"].values)
    Et, okt = l14(te["article_id"].values)
    codes_, uniq = pd.factorize(np.concatenate([pool["department_no"].values[ok], te["dept"].values]))
    n = int(ok.sum())
    out, _ = sr.mlp_scores(E[ok], None, pool["rel"].values[ok].astype(np.float32), codes_[:n], [Et], None, codes_[n:],
                           len(uniq), False)
    return np.where(okt, out[0], np.nan)


def metrics(te, p):
    """within-department Spearman with log units (launch-weighted) and department top-10% units captured."""
    rs = n = 0.0
    num = den = 0.0
    for _, ix in te.groupby("grp").indices.items():
        v, y = p[ix], te["y"].values[ix]
        m = np.isfinite(v)
        if m.sum() >= 10:
            r = pd.Series(v[m]).rank().corr(pd.Series(y[m]).rank())
            if np.isfinite(r):
                rs += r * m.sum()
                n += m.sum()
        vv = np.where(m, v, -1e9)
        k = max(1, int(len(ix) * 0.1))
        num += y[np.argsort(-vv, kind="stable")[:k]].sum()
        den += y[np.argsort(-y, kind="stable")[:k]].sum()
    return rs / max(n, 1), num / den


def evaluate(say, windows):
    say("E23: visual neighbours vs the ridge probe and the photo network, standalone, on the scored test launches of "
        "the 7 windows (time-respecting: neighbours and probes only see launches whose weeks 2-8 had ended before the "
        "window). Blends = average of within-department ranks.")
    path = os.path.join(HERE, "visual_neighbours.csv")
    old = pd.read_csv(path) if os.path.exists(path) else None
    if old is not None:   # keep only finished windows of this version (with the network rows)
        old = old[old["window"].isin(old.loc[old["score"] == "photo network", "window"].unique())]
    rows = []
    for w in windows:
        lo, te, pool = window_data(w)
        sc, _ = knn_scores(te, pool)
        sc["ridge"] = ridge_score(te, pool)
        sc["photo network"] = mlp_score(te, pool)
        g = te["grp"].values

        def rk(v):
            return pd.Series(np.nan_to_num(v, nan=-9)).groupby(g).rank(pct=True).values
        sc["ridge + knnw20 (rank blend)"] = (rk(sc["ridge"]) + rk(sc["knnw20"])) / 2
        sc["network + knnw20 (rank blend)"] = (rk(sc["photo network"]) + rk(sc["knnw20"])) / 2
        sc["network + ridge (rank blend)"] = (rk(sc["photo network"]) + rk(sc["ridge"])) / 2
        for name, v in sc.items():
            r, uc = metrics(te, np.asarray(v, float))
            rows.append((w, name, r, uc))
        say(f"  window {w} ({lo.date()}): {len(te)} launches, pool {len(pool)}; ridge rho {metrics(te, sc['ridge'])[0]:.3f}"
            f", network {metrics(te, sc['photo network'])[0]:.3f}, knnw20 {metrics(te, sc['knnw20'])[0]:.3f}")
    R = pd.DataFrame(rows, columns=["window", "score", "spearman", "units_captured"])
    if old is not None:
        R = pd.concat([old[~old["window"].isin(windows)], R], ignore_index=True)
    R.to_csv(path, index=False)
    if R["window"].nunique() < 7:
        say(f"{R['window'].nunique()}/7 windows done; run the rest")
        return R
    base = R[R["score"] == "ridge"].set_index("window")
    net = R[R["score"] == "photo network"].set_index("window")
    say("\n| Photo score (standalone) | within-dept Spearman with units | units captured (dept top 10%) | "
        "windows ahead of the ridge / of the network (units captured) |")
    say("|---|---|---|---|")
    for name, d in R.groupby("score", sort=False):
        d = d.set_index("window").sort_index()
        up = int((d["units_captured"] > base["units_captured"]).sum())
        upn = int((d["units_captured"] > net["units_captured"]).sum())
        say(f"| {name} | {d['spearman'].mean():.3f} | {d['units_captured'].mean():.3f} | {up}/7 / {upn}/7 |")
    return R


def example(w, out_path):
    art = pd.read_parquet(os.path.join(CACHE, "articles.parquet"),
                          columns=["article_id", "prod_name", "colour_group_name", "department_name"]).set_index("article_id")
    lo, te, pool = window_data(w)
    sc, (nbs, poolr) = knn_scores(te, pool, ks=(5, 50), keep_nb=True)
    te["knn5"] = sc["knn5"]
    dep_med = poolr.groupby("department_no")["units"].median()
    # three examples from one department with many launches: the highest, a middle and the lowest neighbour score
    d = te["dept"].value_counts().index[0]
    sub = te[(te["dept"] == d) & te["knn5"].notna()].sort_values("knn5")
    picks = [sub.index[-1], sub.index[len(sub) // 2], sub.index[0]]
    L = ["# Visual neighbours: buyer-facing format (E23)", "",
         "For each new launch, the five most similar earlier launches by photo (same department, other products, "
         "outcome complete before the forecast date) and how they sold. It explains the photo part of the forecast "
         "in the buyer's own terms. Example from the public H&M data, window starting "
         f"{lo.date()}, department {art.loc[te.loc[picks[0], 'article_id'], 'department_name']}; the new launch's actual "
         "sales are shown because this is a backtest.", ""]
    for i in picks:
        a = int(te.loc[i, "article_id"])
        idx, sims = nbs[i]
        rows = poolr.iloc[idx]
        u = rows["units"].values
        med = dep_med.get(te.loc[i, "dept"], np.nan)
        L += [f"## {art.loc[a, 'prod_name']} ({art.loc[a, 'colour_group_name']})", "",
              f"**Looks like these five past launches, which sold a median of {np.median(u):.0f} units in weeks 2-8** "
              f"(department median {med:.0f}; neighbour score {rows['rel'].mean():+.2f}: their mean log sales vs the "
              f"department). "
              f"Actual: {te.loc[i, 'y']:.0f} units.", "",
              "| Past launch | Colour | Launched | Units weeks 2-8 | Photo similarity |", "|---|---|---|---|---|"]
        for (_, r), s in zip(rows.iterrows(), sims):
            aa = int(r["article_id"])
            L.append(f"| {art.loc[aa, 'prod_name']} | {art.loc[aa, 'colour_group_name']} | "
                     f"{pd.Timestamp(r['launch']).strftime('%b %Y')} | {r['units']:.0f} | {s:.2f} |")
        L.append("")
    L += ["**How to read it.** Higher neighbour sales suggest a safer bet. A spread-out set of neighbours (one hit, four "
          "misses) says the look is uncertain. Each past product appears once, in its most similar colour.", "",
          "**What it is for.** On its own the neighbour score ranks about as well as the ridge photo score and below "
          "the photo network. It adds to the network when the two are blended (E23), but inside the full model, which "
          "also knows the earlier colours, the text and the price, it added nothing (E11a). So show the neighbours "
          "next to the forecast as its explanation, not as a second forecast."]
    open(out_path, "w").write("\n".join(L) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["eval", "example"])
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--windows", default="0,1,2,3,4,5,6")
    ap.add_argument("--out", default=os.path.join(HERE, "neighbours_example.md"))
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
            out.flush()
    if a.what == "eval":
        evaluate(say, [int(x) for x in a.windows.split(",")])
    else:
        example(a.window, a.out)
    os._exit(0)
