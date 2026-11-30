"""E21: what a winning photo looks like, in words. Zero-shot readable traits from the stored ViT-L/14 photo embeddings.

  score    each trait = cosine(photo, positive prompt) - cosine(photo, negative prompt), ViT-L/14 text tower
           -> ~/.cache/hm/photo_traits.parquet
  analyse  test launches of the 7 rolling windows (scored departments, from the photo_value.py dumps of the current
           model): within each window x department, quintiles of each trait; best-seller rate (department top 10% by
           weeks 2-8 units) per quintile, Q5 - Q1 with a cluster bootstrap over products (1000 draws), windows where
           Q5 > Q1; within-department Spearman with units. Which traits the photo score loads on: within-department
           Spearman of each trait with an image-only ridge score (time-respecting per window) and with the model's
           pre-launch forecast, and the share of the photo score's within-department variance the traits explain
           together (OLS on within-department demeaned traits). Aggregates only.

Caveat from E14: H&M photos are one packshot convention; 'worn by a model', 'styled outfit' and 'full body vs close-up'
mostly pick up product type. Within-department quintiles remove much, not all, of that.

Usage: python photo_traits.py score | analyse [--log-file path]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/hm")
OUT = os.path.join(CACHE, "photo_traits.parquet")
RNG = np.random.default_rng(0)
TRAITS = {   # name: (positive prompt, negative prompt, readable label)
    "model": ("a photo of a person wearing the clothes", "a product photo of clothes laid flat with no person",
              "'worn by a model' (vs flat lay) - category proxy, no model shots exist (E14)"),
    "fullview": ("a photo showing the whole garment", "a close-up photo of a detail of a garment",
                 "'whole garment' (vs close-up) - category proxy (E14)"),
    "printed": ("a garment with a printed pattern", "a plain solid-colour garment", "printed (vs plain)"),
    "bright": ("a garment in bright vivid colours", "a garment in muted dull colours", "bright colour (vs muted)"),
    "lightbg": ("a product photo on a light background", "a product photo on a dark background",
                "pale garment ('light background' prompt; audited: backgrounds don't vary, it picks pale garments)"),
    "styled": ("a styled outfit with several items", "a single clothing item on its own",
               "'styled outfit' (vs single item) - picks sets and multipacks (E14)"),
    "dark": ("a black or dark garment", "a white or light garment", "dark garment (vs light)"),
    "neutral": ("a garment in a neutral colour such as black, white, grey or beige", "a colourful garment",
                "neutral colour (vs colourful)"),
    "embellished": ("a garment with lace, embroidery, sequins or ruffles", "a simple minimal garment",
                    "embellished: lace, ruffles, sequins (vs minimal; audited)"),
    "loose": ("a loose oversized garment", "a tight fitted garment", "loose (vs fitted)"),
    "party": ("an elegant party outfit", "a casual everyday outfit", "party (vs everyday)"),
    "sporty": ("a sporty athletic garment", "a dressy smart garment", "sporty (vs dressy)"),
    "trendy": ("a trendy fashion-forward piece", "a classic basic wardrobe staple",
               "statement piece, bold print ('trendy' prompt; audited) vs classic basic"),
}


def l14(ids=None):
    import pyarrow.parquet as pq
    tab = pq.read_table(os.path.join(CACHE, "clip_vitl14.parquet"))
    aid = tab.column("article_id").to_numpy()
    if ids is None:
        E = np.empty((len(aid), 768), np.float32)
        for j in range(768):
            E[:, j] = tab.column(f"e{j}").to_numpy()
        return aid, E
    pos = pd.Series(np.arange(len(aid)), index=aid).reindex(ids).values
    ok = np.isfinite(pos)
    E = np.zeros((len(ids), 768), np.float32)
    p = pos[ok].astype(int)
    for j in range(768):
        E[ok, j] = tab.column(f"e{j}").to_numpy()[p]
    return E, ok


def score():
    import torch
    sys.path.insert(0, HERE)
    import clip_embed as ce
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    txt, tok = ce.load_l14_text(dev)
    prompts = [p for v in TRAITS.values() for p in v[:2]]
    with torch.no_grad():
        T = txt(tok(prompts).to(dev)).float()
        T = (T / T.norm(dim=-1, keepdim=True)).cpu().numpy()
    del txt
    aid, E = l14()
    S = E @ T.T
    df = pd.DataFrame({"article_id": aid.astype(np.int32)})
    for k, name in enumerate(TRAITS):
        df[f"tr_{name}"] = (S[:, 2 * k] - S[:, 2 * k + 1]).astype(np.float32)
    df.to_parquet(OUT, index=False)
    print(f"{OUT}: {len(df)} photos, {len(TRAITS)} traits")
    print(df.drop(columns="article_id").describe().round(4).to_string(), flush=True)


def analyse(say):
    from scipy.stats import norm   # noqa: F401
    tr = pd.read_parquet(OUT).set_index("article_id")
    art = pd.read_parquet(os.path.join(CACHE, "articles.parquet"), columns=["article_id", "product_code"]
                          ).set_index("article_id")["product_code"]
    fr = pd.read_parquet(os.path.join(CACHE, "content_frame.parquet"),
                         columns=["article_id", "launch", "department_no", "units"])
    rows = []
    for w in range(7):
        z = np.load(os.path.join(HERE, ".photo_value", "hm_full", f"plan{w}.npz"), allow_pickle=True)
        s = z["scored"]
        d = pd.DataFrame({"article_id": z["ids"][s], "y": z["y"][s], "dept": z["grp"][s], "p0": z["p0"][s]})
        d["window"] = w
        d["win"] = False
        for _, ix in d.groupby("dept").groups.items():
            k = max(1, int(len(ix) * 0.1))
            d.loc[d.loc[ix, "y"].sort_values(ascending=False, kind="stable").index[:k], "win"] = True
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    D = D[D["article_id"].isin(tr.index)].reset_index(drop=True)
    D = D.join(tr, on="article_id")
    D["pc"] = art.reindex(D["article_id"].values).values
    # image-only ridge score, time-respecting per window (as content_analysis.py misses)
    import rolling_eval as rv
    D["img_ridge"] = np.nan
    for w in range(7):
        lo = pd.Timestamp(rv.WINDOWS_[w][0])
        trn = fr[fr["launch"] < lo - pd.Timedelta(days=56)]
        yt = np.log1p(trn["units"].values)
        yt = yt - pd.Series(yt).groupby(trn["department_no"].values).transform("mean").values
        E, ok = l14(trn["article_id"].values)
        E, yt = E[ok].astype(np.float64), yt[ok]
        mu = E.mean(0)
        X = E - mu
        wv = np.linalg.solve(X.T @ X + 10.0 * np.eye(768), X.T @ (yt - yt.mean()))
        m = (D["window"] == w).values
        Et, okt = l14(D.loc[m, "article_id"].values)
        D.loc[m, "img_ridge"] = np.where(okt, (Et.astype(np.float64) - mu) @ wv, np.nan)
        del E, X
    cell = D["window"].astype(str) + "_" + D["dept"].astype(str)
    say(f"E21: {len(D)} scored test launches with a photo, 7 windows (Jun 2019 - Jul 2020), {cell.nunique()} "
        f"window x department cells; best-seller = department top 10% (base rate {D['win'].mean():.1%}).")
    say("Trait = cosine to the positive prompt minus cosine to the negative one (ViT-L/14). Quintiles within window x "
        "department. Q5 - Q1 interval: cluster bootstrap over products (1000 draws).")
    say("\n| Trait (high = first prompt) | best-seller rate Q1 / Q2 / Q3 / Q4 / Q5 | Q5 - Q1 [95% CI] | windows Q5 > Q1 | "
        "Spearman with units | loading on photo score (Spearman with image ridge / with pre-launch forecast) |")
    say("|---|---|---|---|---|---|")
    pcode = pd.factorize(D["pc"].values)[0]
    nc = pcode.max() + 1
    res = []
    for name, (_, _, lab) in TRAITS.items():
        col = f"tr_{name}"
        q = D.groupby(cell)[col].rank(pct=True, method="first")
        qi = np.ceil(q * 5).clip(1, 5).astype(int).values
        rates = [D["win"].values[qi == k].mean() for k in range(1, 6)]
        win = D["win"].values.astype(float)
        a5, n5 = np.bincount(pcode, win * (qi == 5), nc), np.bincount(pcode, (qi == 5).astype(float), nc)
        a1, n1 = np.bincount(pcode, win * (qi == 1), nc), np.bincount(pcode, (qi == 1).astype(float), nc)
        W = RNG.poisson(1.0, size=(1000, nc)).astype(np.float32)
        diff = (W @ a5) / (W @ n5) - (W @ a1) / (W @ n1)
        lo_, hi_ = np.percentile(diff, [2.5, 97.5])
        up = sum((D["win"].values[(qi == 5) & (D["window"].values == w)].mean() >
                  D["win"].values[(qi == 1) & (D["window"].values == w)].mean()) for w in range(7))

        def wsp(a, b):
            out, n = 0.0, 0
            for _, ix in D.groupby(cell).indices.items():
                if len(ix) < 10:
                    continue
                r = pd.Series(a[ix]).rank().corr(pd.Series(b[ix]).rank())
                if np.isfinite(r):
                    out += r * len(ix)
                    n += len(ix)
            return out / max(n, 1)
        rho_y = wsp(D[col].values, D["y"].values)
        rho_r = wsp(D[col].values, D["img_ridge"].values)
        rho_p = wsp(D[col].values, D["p0"].values)
        flag = " *" if (lo_ > 0 or hi_ < 0) else ""
        say(f"| {lab} | " + " / ".join(f"{r:.1%}" for r in rates) + f" | {100 * (rates[4] - rates[0]):+.1f} pts "
            f"[{100 * lo_:+.1f}, {100 * hi_:+.1f}]{flag} | {up}/7 | {rho_y:+.3f} | {rho_r:+.2f} / {rho_p:+.2f} |")
        res.append((name, rates[4] - rates[0], lo_, hi_, up, rho_y, rho_r, rho_p))
    # how much of the photo score the traits explain together (within-cell demeaned OLS)
    cols = [f"tr_{n}" for n in TRAITS]
    Xc = D[cols].values - D.groupby(cell)[cols].transform("mean").values
    for target, lab in (("img_ridge", "image ridge score"), ("p0", "pre-launch forecast"), ("y_log", "log units")):
        yv = np.log1p(D["y"].values) if target == "y_log" else D[target].values
        yc = yv - pd.Series(yv).groupby(cell.values).transform("mean").values
        m = np.isfinite(yc) & np.isfinite(Xc).all(1)
        Xs = (Xc[m] - Xc[m].mean(0)) / Xc[m].std(0)
        beta, *_ = np.linalg.lstsq(Xs, yc[m], rcond=None)
        r2 = 1 - ((yc[m] - Xs @ beta) ** 2).sum() / (yc[m] ** 2).sum()
        top = sorted(zip(TRAITS, beta / yc[m].std()), key=lambda t: -abs(t[1]))[:5]
        say(f"\nAll {len(TRAITS)} traits together explain {r2:.1%} of the within-department variance of the {lab}; "
            f"largest standardised weights: " + ", ".join(f"{n} {b:+.2f}" for n, b in top))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["score", "analyse"])
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
            out.flush()
    sys.path.insert(0, HERE)
    if a.what == "score":
        score()
    else:
        analyse(say)
    os._exit(0)
