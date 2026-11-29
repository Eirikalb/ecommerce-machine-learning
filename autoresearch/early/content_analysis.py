"""E14: what a content team can act on. Photo style, product descriptions and sales (correlational).

  build    one pass over the transactions: every launch (first sale >= 56 days after the data starts and >= 56 days
           before it ends) with units sold at age 7..55 (weeks 2-8), a launch price index (median at age 0..6 of the
           price over its product type x sales channel median, so the store/online mix does not leak in) and its
           tercile within the product type -> ~/.cache/hm/content_frame.parquet
  photo    E14a: weeks 2-8 units across photo styles (zero-shot ViT-L-14 prompts + pixel stats from photo_stats.py)
           within product type x price band x launch quarter cells plus department (two-way fixed effects by
           alternating demeaning), and a matched comparison between colours of the same product photographed
           differently (product + colour group + late-colour fixed effects)
  desc     E14b: the same for the product description (detail_desc): length, material and fit words, sustainability
           and occasion mentions
  misses   E14c: where the pre-launch model and the outcome disagree most (7 rolling windows Jun 2019 - Jul 2020):
           which photo / description attributes are over-represented among "busts" (scored top 25% of the
           department, sold in the bottom half) vs "hits" (scored top 25%, sold top 25%), for the full W=0 model
           (predictions/winners_*_W0.csv) and an image-only ridge score (time-respecting, L-14 photo embedding)

Effects are on log1p(units weeks 2-8), shown as % (exp(b) - 1); 95% intervals from a Poisson cluster bootstrap over
product codes (1000 draws), which keeps all colours of a product together. Fixed effects are estimated once on the
full sample. Every number here is an association, not the effect of changing a photo.

Usage: python content_analysis.py build|photo|desc|misses [--log-file path]
"""
import argparse
import glob
import os
import re
import resource
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/hm")
FRAME = os.path.join(CACHE, "content_frame.parquet")
B = 1000
RNG = np.random.default_rng(0)

MATERIAL = ["cotton", "organic", "recycled", "polyester", "viscose", "wool", "linen", "denim", "jersey", "satin",
            "silk", "lyocell", "tencel", "lace", "mesh", "velvet", "cashmere", "leather", "suede", "fleece", "rib",
            "ribbed", "knit", "knitted", "chiffon", "crepe", "sequins", "sequined", "faux", "modal", "elastane",
            "corduroy", "twill", "canvas", "nylon", "merino", "mohair", "alpaca", "chambray", "poplin", "terry",
            "pile", "woven", "sweatshirt", "imitation", "lurex", "glitter", "tulle", "organza", "lyocell-blend",
            "flannel", "seersucker", "broderie", "anglaise", "crochet", "pointelle", "fur", "shearling", "teddy",
            "plush", "quilted", "padded", "waxed", "coated", "stretch", "cupro", "acrylic", "metallic"]
FIT = ["fitted", "slim", "regular", "relaxed", "loose", "oversized", "straight", "wide", "skinny", "tapered", "boxy",
       "flared", "cropped", "high", "low", "waist", "fit", "elasticated", "adjustable", "longer", "short", "long",
       "narrow", "generous", "baggy", "bootcut", "mom", "push-up", "wrap", "a-line", "flare", "waisted", "length"]
SUSTAIN = ["recycled", "organic", "sustainable", "sustainably", "sustainability", "conscious", "tencel"]
OCCASION = ["party", "festive", "evening", "wedding", "occasion", "office", "work", "everyday", "casual", "beach",
            "holiday", "sports", "sport", "running", "training", "yoga", "gym", "lounge", "lounging", "travel",
            "outdoor", "outdoors", "hiking", "festival", "christmas", "school", "dressy", "formal", "smart"]


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on macOS


# ----------------------------------------------------------------------------------------------------- build
def build(say):
    pf = pq.ParquetFile(os.path.join(CACHE, "transactions.parquet"))
    cols = ["t_dat", "article_id", "price", "sales_channel_id"]
    t0 = pf.read_row_group(0, columns=["t_dat"])["t_dat"]
    data_start = pd.Timestamp(pc.min(t0).as_py()).normalize()
    start_us = int(data_start.value // 1000)
    n = pf.metadata.num_rows
    day = np.empty(n, np.int16)
    aid = np.empty(n, np.int32)
    price = np.empty(n, np.float32)
    ch = np.empty(n, np.int8)
    o = 0
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=cols)
        k = rg.num_rows
        d = pc.divide(pc.subtract(pc.cast(rg["t_dat"], pa.int64()), start_us), 86_400_000_000)
        day[o:o + k] = pc.cast(d, pa.int16()).to_numpy()
        aid[o:o + k] = rg["article_id"].to_numpy()
        price[o:o + k] = rg["price"].to_numpy()
        ch[o:o + k] = rg["sales_channel_id"].to_numpy()
        o += k
    art = pd.read_parquet(os.path.join(CACHE, "articles.parquet"))
    art = art.sort_values("article_id").reset_index(drop=True)
    ids = art["article_id"].values.astype(np.int32)
    ai = np.searchsorted(ids, aid)
    del aid
    fd = np.full(len(ids), np.iinfo(np.int16).max, np.int16)
    np.minimum.at(fd, ai, day)
    age = day - fd[ai]
    tgt = (age >= 7) & (age < 56)
    units = np.bincount(ai[tgt], minlength=len(ids)).astype(np.float64)
    wk1 = age < 7
    l = pd.DataFrame({"ai": ai[wk1], "ch": ch[wk1], "price": price[wk1]})
    l["pt"] = art["product_type_no"].values[l["ai"].values]
    l["rel"] = l["price"] / l.groupby(["pt", "ch"])["price"].transform("median")
    pidx = l.groupby("ai")["rel"].median()
    online = (l["ch"] == 2).groupby(l["ai"]).mean()
    data_end = int(day.max())
    del day, price, ch, ai, age, tgt, wk1, l
    sold = fd < np.iinfo(np.int16).max
    el = sold & (fd >= 56) & (fd <= data_end - 56)
    f = art.loc[el, ["article_id", "product_code", "department_no", "product_type_no", "index_group_no",
                     "colour_group_code", "perceived_colour_master_id", "garment_group_no",
                     "graphical_appearance_no"]].copy()
    f["first_day"] = fd[el]
    f["launch"] = data_start + pd.to_timedelta(f["first_day"].astype("int64"), unit="D")
    f["units"] = units[el]
    f["price_idx"] = pidx.reindex(np.flatnonzero(el)).values
    f["online0"] = online.reindex(np.flatnonzero(el)).values
    f["quarter"] = f["launch"].dt.to_period("Q").astype(str)
    f["band"] = f.groupby("product_type_no")["price_idx"].transform(
        lambda s: np.ceil(s.rank(pct=True) * 3).clip(1, 3) if s.notna().sum() >= 3 else pd.Series(2.0, s.index))
    f["band"] = f["band"].fillna(2).astype(int)
    first = f.groupby("product_code")["first_day"].transform("min")
    f["late_colour"] = (f["first_day"] - first > 14).astype(int)
    f["n_colours"] = f.groupby("product_code")["article_id"].transform("size")
    f.to_parquet(FRAME, index=False)
    say(f"content_frame: {len(f)} launches {f['launch'].min().date()}..{f['launch'].max().date()}, "
        f"units weeks 2-8 median {f['units'].median():.0f}, price index missing {int(f['price_idx'].isna().sum())}, "
        f"rss_peak {rss():.2f} GB")


# ------------------------------------------------------------------------------------------- attributes
FROM = "2019-03-01"   # launches before this are mostly old catalogue stragglers (first seen in the data, not new)


def load_frame():
    f = pd.read_parquet(FRAME)
    f = f[f["launch"] >= pd.Timestamp(FROM)].reset_index(drop=True)
    pt = pd.read_parquet(os.path.join(CACHE, "photo_type.parquet"))
    px = pd.read_parquet(os.path.join(CACHE, "photo_pix.parquet"))
    f = f.merge(pt, on="article_id", how="left").merge(px, on="article_id", how="left")
    if os.path.exists(os.path.join(CACHE, "photo_traits.parquet")):     # E21 readable traits (photo_traits.py)
        f = f.merge(pd.read_parquet(os.path.join(CACHE, "photo_traits.parquet")), on="article_id", how="left")
    art = pd.read_parquet(os.path.join(CACHE, "articles.parquet"), columns=["article_id", "detail_desc"])
    f = f.merge(art, on="article_id", how="left")
    f["y"] = np.log1p(f["units"])
    f["has_img"] = f["pt_flat"].notna()
    # product-code age: decile of the code within the launch quarter (codes are roughly sequential; old codes are
    # relaunched basics or old-stock stragglers) - known before launch, used as a control
    f["code_age"] = f.groupby("quarter")["product_code"].rank(pct=True).mul(10).apply(np.ceil).clip(1, 10).astype(int)
    # pure-white photo background = H&M's pre-2018 photo convention: old catalogue items, ~0 sales (see `profile`)
    f["white_bg"] = (f[["px_bg_r", "px_bg_g", "px_bg_b"]].min(1) >= 0.97) & f["has_img"]
    return f


def photo_attrs(f):
    """binary photo attributes (NaN where not defined). Returns dict name -> (series, description)."""
    shot = np.array(["model", "flat", "hanger", "detail"])[
        np.nan_to_num(f[["pt_model", "pt_flat", "pt_hanger", "pt_detail"]].values, nan=-1).argmax(1)]
    shot = pd.Series(shot, index=f.index).where(f["has_img"])
    # AUDIT (contact sheets in sheets/): H&M's photos are one packshot convention (light grey, garment laid flat or
    # hung, no models, no scenes). The zero-shot labels below pick up product category, not photo style: 'on a model'
    # = flat lays of kids' wear and tops, 'hanger' = strappy lingerie / camis, 'close-up' = small accessories.
    A = {}
    for s, desc in (("model", "zero-shot 'on a model' label (audit: flat lays, category proxy)"),
                    ("hanger", "zero-shot 'hanger' label (audit: strappy lingerie/camis, category proxy)"),
                    ("detail", "zero-shot 'fabric close-up' label")):
        A[f"shot_{s}"] = ((shot == s).astype(float).where(shot.isin([s, "flat"])), desc)
    A["frame_close"] = ((f["pt_frame_close"] > 0.5).astype(float).where(f["has_img"]),
                        "zero-shot 'cropped close-up' label (audit: mostly small accessories)")
    A["body_full"] = ((f["pt_body_full"] > 0.5).astype(float).where(shot == "model"),
                      "zero-shot 'full body' within 'on a model' (audit: kids' trousers/sets laid flat)")
    sc = f["pt_bg_scene"]
    A["bg_scene_top5"] = ((sc >= sc.quantile(0.95)).astype(float).where(f["has_img"]),
                          "most 'styled scene'-like 5% (no real scenes exist; category proxy)")
    r, g, b = f["px_bg_r"], f["px_bg_g"], f["px_bg_b"]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    bgc = pd.Series("grey", index=f.index)
    bgc[mn >= 0.97] = "white"
    bgc[(mx - mn) > 0.06] = "coloured"
    bgc[mx < 0.6] = "dark"
    bgc = bgc.where(f["has_img"])
    for c, desc in (("white", "pure white background (vs H&M's light grey)"),
                    ("coloured", "tinted / coloured background (vs light grey)"),
                    ("dark", "dark background (vs light grey)")):
        A[f"bg_{c}"] = ((bgc == c).astype(float).where(bgc.isin([c, "grey"])), desc)
    fill = 1 - f["px_bg"]
    q = fill.groupby(f["product_type_no"]).rank(pct=True)
    A["fill_large"] = ((q > 2 / 3).astype(float).where((q > 2 / 3) | (q <= 1 / 3)),
                       "garment fills the frame: top vs bottom third of garment area within product type")
    qb = f["px_bright"].groupby(f["product_type_no"]).rank(pct=True)
    A["bright_top"] = ((qb > 2 / 3).astype(float).where((qb > 2 / 3) | (qb <= 1 / 3)),
                       "light garment in the photo: top vs bottom third of brightness within product type")
    return A, shot, bgc


def desc_feats(f):
    t = f["detail_desc"].fillna("").str.lower()
    words = t.str.findall(r"[a-z][a-z\-]*")
    F = pd.DataFrame(index=f.index)
    F["n_words"] = words.str.len()
    for name, lex in (("n_material", MATERIAL), ("n_fit", FIT), ("n_sustain", SUSTAIN), ("n_occasion", OCCASION)):
        s = set(lex)
        F[name] = words.apply(lambda w: sum(x in s for x in w))
    return F, words


def desc_attrs(f):
    F, words = desc_feats(f)
    q = F["n_words"].groupby(f["product_type_no"]).rank(pct=True)
    A = {"long_desc": ((q > 2 / 3).astype(float).where((q > 2 / 3) | (q <= 1 / 3)),
                       "long description: top vs bottom third of word count within product type"),
         "material_2plus": ((F["n_material"] >= 2).astype(float), "names 2+ materials / fabric words (vs 0-1)"),
         "material_any": ((F["n_material"] >= 1).astype(float), "names any material / fabric word (vs none)"),
         "fit_2plus": ((F["n_fit"] >= 2).astype(float), "2+ fit / cut words (vs 0-1)"),
         "fit_any": ((F["n_fit"] >= 1).astype(float), "any fit / cut word (vs none)"),
         "sustain": ((F["n_sustain"] >= 1).astype(float), "mentions recycled / organic / sustainable / Tencel"),
         "occasion": ((F["n_occasion"] >= 1).astype(float), "mentions an occasion or use (party, sport, beach, ...)")}
    for w in ("recycled", "organic", "party", "sports", "festive", "beach", "everyday", "lounge"):
        A[f"word_{w}"] = (words.apply(lambda ws, w=w: float(w in ws)), f"mentions '{w}'")
    return A, F


# ---------------------------------------------------------------------------------------------- estimation
def demean(vals, fes, iters=30):
    """alternating projections: residualise every column of vals (n x k) on the fixed effects (list of int codes)."""
    V = vals.astype(np.float64).copy()
    cnt = [np.bincount(g).astype(np.float64) for g in fes]
    for _ in range(iters):
        for g, c in zip(fes, cnt):
            for j in range(V.shape[1]):
                V[:, j] -= (np.bincount(g, V[:, j], minlength=len(c)) / np.maximum(c, 1))[g]
    return V


def codes(*cols):
    return pd.MultiIndex.from_arrays(cols).factorize()[0] if len(cols) > 1 else pd.factorize(cols[0])[0]


def effect(x, y, fes, cl):
    """within-FE OLS slope of y on x with a Poisson cluster bootstrap. Returns (b, lo, hi, n, n1, n_clusters_var)."""
    m = np.isfinite(x) & np.isfinite(y)
    x, y, cl = x[m], y[m], cl[m]
    fes = [pd.factorize(g[m])[0] for g in fes]
    R = demean(np.column_stack([x, y]), fes)
    xt, yt = R[:, 0], R[:, 1]
    c = pd.factorize(cl)[0]
    nc = c.max() + 1
    sxy = np.bincount(c, xt * yt, minlength=nc)
    sxx = np.bincount(c, xt * xt, minlength=nc)
    b = sxy.sum() / sxx.sum()
    bs = []
    for _ in range(B // 250):
        W = RNG.poisson(1.0, size=(250, nc)).astype(np.float32)
        bs.append((W @ sxy) / (W @ sxx))
    bs = np.concatenate(bs)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # clusters where x varies after the fixed effects matter (for the matched design: products with both kinds)
    nvar = int((pd.Series(x).groupby(c).nunique() > 1).sum())
    return b, lo, hi, int(m.sum()), int((x > 0.5).sum()), nvar


def pct(b):
    return 100 * (np.exp(b) - 1)


def fmt(name, desc, r, raw=None):
    b, lo, hi, n, n1, nvar = r
    s = f"  {name:<16} {pct(b):+6.1f}% [{pct(lo):+6.1f}, {pct(hi):+6.1f}]  n {n:>6} (with {n1:>5})"
    if raw is not None:
        s += f"  raw {pct(raw):+6.1f}%"
    return s + f"  {desc}"


def main_fes(f):
    return [codes(f["product_type_no"].values, f["band"].values, f["quarter"].values),
            codes(f["department_no"].values), codes(f["code_age"].values, f["quarter"].values)]


def run_block(say, f, A, title, matched=True):
    dep_rel = f["y"] - f.groupby("department_no")["y"].transform("mean")
    fes = main_fes(f)
    pc_ = f["product_code"].values
    say(f"\n{title}: within product type x price band x launch quarter + department + product-code age decile "
        f"(% difference in weeks 2-8 units, 95% cluster-bootstrap interval; raw = department-relative only)")
    out = {}
    for name, (x, desc) in A.items():
        xv = x.values.astype(float)
        m = np.isfinite(xv)
        if (xv[m] > 0.5).sum() < 30:
            say(f"  {name:<16} only {int((xv[m] > 0.5).sum())} launches, skipped  {desc}")
            continue
        raw = dep_rel[m & (xv == 1)].mean() - dep_rel[m & (xv == 0)].mean()
        r = effect(xv, f["y"].values, fes, pc_)
        out[name] = r
        say(fmt(name, desc, r, raw))
    if matched:
        say(f"\n{title}, matched: colours of the same product photographed differently (product + colour group + "
            f"late-colour fixed effects; 'products' = products whose colours differ on the attribute)")
        prod = codes(pc_)
        col = codes(f["colour_group_code"].values)
        late = codes(f["late_colour"].values, f["quarter"].values)
        for name, (x, desc) in A.items():
            xv = x.values.astype(float)
            r = effect(xv, f["y"].values, [prod, col, late], pc_)
            b, lo, hi, n, n1, nvar = r
            if nvar < 30:
                say(f"  {name:<16} too few products with both kinds ({nvar})")
                continue
            say(f"  {name:<16} {pct(b):+6.1f}% [{pct(lo):+6.1f}, {pct(hi):+6.1f}]  products {nvar:>5}  {desc}")
            out[name + "_matched"] = r
    return out


def by_group(say, f, x, label):
    fes = main_fes(f)
    prod, col = codes(f["product_code"].values), codes(f["colour_group_code"].values)
    late = codes(f["late_colour"].values, f["quarter"].values)
    say(f"\n{label} by index group (1 Ladieswear, 2 Divided, 3 Menswear, 4 Baby/Children, 26 Sport): "
        f"cells design | matched within product")
    for g, sub in f.groupby("index_group_no"):
        ix = sub.index.values
        xv, yv, cl = x.values[ix].astype(float), f["y"].values[ix], f["product_code"].values[ix]
        r = effect(xv, yv, [e[ix] for e in fes], cl)
        if r[4] < 50:
            continue
        rm = effect(xv, yv, [prod[ix], col[ix], late[ix]], cl)
        say(f"  group {g:<3} {pct(r[0]):+6.1f}% [{pct(r[1]):+6.1f}, {pct(r[2]):+6.1f}] (with {r[4]:>4}) | "
            f"{pct(rm[0]):+6.1f}% [{pct(rm[1]):+6.1f}, {pct(rm[2]):+6.1f}] products {rm[5]}")


def photo(say):
    f = load_frame()
    f = f[f["has_img"]].reset_index(drop=True)
    say(f"E14a photo style and sales: launches from {FROM} with a photo. Correlational: photo style is chosen by "
        f"H&M per product and may track things we cannot see (range role, marketing push, stock depth).")
    w = f["white_bg"]
    say(f"pure-white background (old photo convention): {int(w.sum())} launches, median product code "
        f"{f.loc[w, 'product_code'].median():.0f} vs {f.loc[~w, 'product_code'].median():.0f}, median units weeks 2-8 "
        f"{f.loc[w, 'units'].median():.0f} vs {f.loc[~w, 'units'].median():.0f}, colours per product "
        f"{f.loc[w, 'n_colours'].median():.0f} vs {f.loc[~w, 'n_colours'].median():.0f}: old-stock stragglers, not "
        f"launches. Dropped from everything below.")
    f = f[~w].reset_index(drop=True)
    A, shot, bgc = photo_attrs(f)
    A.pop("bg_white")
    say(f"{len(f)} launches {f['launch'].min().date()}..{f['launch'].max().date()}")
    say("shot type (zero-shot ViT-L-14, argmax): " + str(shot.value_counts(normalize=True).round(3).to_dict()))
    say("background colour (border median): " + str(bgc.value_counts(normalize=True).round(3).to_dict()))
    say(f"frame close-up share {float((f['pt_frame_close'] > 0.5).mean()):.3f}; styled-scene prob > 0.5: "
        f"{float((f['pt_bg_scene'] > 0.5).mean()):.4f} (so 'plain vs styled background' cannot be tested here)")
    sh = pd.crosstab(f["index_group_no"], shot, normalize="index").round(3)
    say("shot type by index group (1 Ladieswear, 2 Divided, 3 Menswear, 4 Baby/Children, 26 Sport):\n" + sh.to_string())
    run_block(say, f, A, "E14a photo attributes")
    for k in ("shot_model", "shot_hanger", "frame_close"):
        by_group(say, f, A[k][0], k)
    # pre-COVID vs COVID launches for the main contrast
    say("\nshot_model by period (cells design | matched):")
    fes = main_fes(f)
    prod, col = codes(f["product_code"].values), codes(f["colour_group_code"].values)
    late = codes(f["late_colour"].values, f["quarter"].values)
    for lab, m in (("Mar 2019-Feb 2020", f["launch"] < pd.Timestamp("2020-03-01")),
                   ("Mar 2020-Jul 2020", f["launch"] >= pd.Timestamp("2020-03-01"))):
        ix = np.flatnonzero(m.values)
        xv, yv, cl = A["shot_model"][0].values[ix].astype(float), f["y"].values[ix], f["product_code"].values[ix]
        r = effect(xv, yv, [e[ix] for e in fes], cl)
        rm = effect(xv, yv, [prod[ix], col[ix], late[ix]], cl)
        say(f"  {lab:<18} {pct(r[0]):+6.1f}% [{pct(r[1]):+6.1f}, {pct(r[2]):+6.1f}] (with {r[4]:>4}) | "
            f"{pct(rm[0]):+6.1f}% [{pct(rm[1]):+6.1f}, {pct(rm[2]):+6.1f}] products {rm[5]}")
    say(f"rss_peak {rss():.2f} GB")


def desc(say):
    f = load_frame()
    f = f[~f["white_bg"]].reset_index(drop=True)
    A, F = desc_attrs(f)
    say(f"E14b product descriptions and sales: {len(f)} launches. Descriptions are written per product (shared by its "
        f"colours), so there is no within-product matched comparison; all intervals cluster by product. Correlational.")
    say("description stats: " + F.describe().loc[["mean", "50%", "max"]].round(2).to_string().replace("\n", "\n  "))
    say("share with any: " + str({c: round(float((F[c] > 0).mean()), 3) for c in F.columns if c != "n_words"}))
    _, words = desc_feats(f)
    docs = words.apply(set)
    for lab, lex in (("material", MATERIAL), ("fit", FIT), ("sustainability", SUSTAIN), ("occasion", OCCASION)):
        cnt = {w: int(docs.apply(lambda s, w=w: w in s).sum()) for w in lex}
        top = sorted(cnt.items(), key=lambda kv: -kv[1])[:12]
        say(f"  {lab} words in most descriptions: " + ", ".join(f"{w} {c}" for w, c in top if c))
    run_block(say, f, A, "E14b description attributes", matched=False)
    # continuous: per +10 words, per extra material / fit word
    fes = main_fes(f)
    say("\ncontinuous (same controls):")
    for c, scale, lab in (("n_words", 10, "per +10 words"), ("n_material", 1, "per extra material word"),
                          ("n_fit", 1, "per extra fit word")):
        r = effect(F[c].values.astype(float) / scale, f["y"].values, fes, f["product_code"].values)
        say(f"  {c:<12} {pct(r[0]):+6.1f}% [{pct(r[1]):+6.1f}, {pct(r[2]):+6.1f}]  {lab}")
    # word screen: every word in >= 1% of descriptions (counted once per product), same controls; Benjamini-Hochberg
    # on normal p-values from the bootstrap standard error
    from scipy.stats import norm
    stop = {"a", "and", "the", "with", "in", "of", "at", "on", "to", "for", "an", "is", "by", "or", "from", "that",
            "has", "have", "are", "this", "be", "it", "as", "one", "two", "front", "back", "made"}
    one = f.drop_duplicates("product_code").index
    df = pd.Series([w for s in docs.loc[one] for w in s]).value_counts()
    vocab = [w for w in df.index if df[w] >= 0.01 * len(one) and w not in stop]
    say(f"\nword screen: {len(vocab)} words in >= 1% of products' descriptions (same controls; q = Benjamini-Hochberg)")
    rows = []
    for w in vocab:
        xv = docs.apply(lambda s, w=w: float(w in s)).values
        b, lo, hi, n, n1, _ = effect(xv, f["y"].values, fes, f["product_code"].values)
        se = (hi - lo) / 3.92
        rows.append((w, b, lo, hi, n1, 2 * norm.sf(abs(b) / max(se, 1e-9))))
    R = pd.DataFrame(rows, columns=["word", "b", "lo", "hi", "n1", "p"]).sort_values("p")
    R["q"] = (R["p"] * len(R) / np.arange(1, len(R) + 1))[::-1].cummin()[::-1].clip(upper=1)
    R = R.sort_values("b")
    for tag, part in (("lowest", R.head(15)), ("highest", R.tail(15)[::-1])):
        say(f"  {tag}:")
        for _, r in part.iterrows():
            say(f"    {r['word']:<14} {pct(r['b']):+6.1f}% [{pct(r['lo']):+6.1f}, {pct(r['hi']):+6.1f}]  "
                f"launches {int(r['n1']):>5}  q {r['q']:.3f}")
    say(f"  words with q < 0.05: {int((R['q'] < 0.05).sum())} of {len(R)} "
        f"({int(((R['q'] < 0.05) & (R['b'] > 0)).sum())} positive)")
    R.to_csv(os.path.join(HERE, "content_words.csv"), index=False)
    say(f"rss_peak {rss():.2f} GB")


# ---------------------------------------------------------------------------------------------- misses
def load_l14(ids):
    tab = pq.read_table(os.path.join(CACHE, "clip_vitl14.parquet"))
    aid = tab.column("article_id").to_numpy()
    pos = pd.Series(np.arange(len(aid)), index=aid).reindex(ids).values
    ok = np.isfinite(pos)
    E = np.zeros((len(ids), 768), np.float32)
    p = pos[ok].astype(int)
    for j in range(768):
        E[ok, j] = tab.column(f"e{j}").to_numpy()[p]
    return E, ok


def misses(say):
    f = load_frame()
    f = f[f["has_img"] & ~f["white_bg"]].reset_index(drop=True)
    pa_, shot, bgc = photo_attrs(f)
    pa_.pop("bg_white")
    da_, F = desc_attrs(f)
    rows = []
    for fn in sorted(glob.glob(os.path.join(HERE, "predictions", "winners_*_W0.csv"))):
        lo, hi = os.path.basename(fn).split("_")[1:3]
        p = pd.read_csv(fn, usecols=["article_id", "department_no", "pred_units", "actual_units", "n_in_dept"])
        p["window"] = lo
        rows.append(p)
    P = pd.concat(rows, ignore_index=True)
    P = P[P["n_in_dept"] >= 30]
    say(f"E14c where the pre-launch model and the outcome disagree: {len(P)} test launches in 7 windows "
        f"(departments with >= 30 launches in the window)")
    # image-only ridge score, time-respecting per window
    E, ok = load_l14(f["article_id"].values)
    f["img_ridge"] = np.nan
    for lo in P["window"].unique():
        lo_t = pd.Timestamp(lo)
        hi_t = lo_t + pd.DateOffset(months=2)
        tr = (f["launch"] < lo_t - pd.Timedelta(days=56)).values & ok
        te = ((f["launch"] >= lo_t) & (f["launch"] < hi_t)).values & ok
        yt = (f["y"] - f.groupby("department_no")["y"].transform(lambda s: s[tr[s.index]].mean() if tr[s.index].any()
                                                                       else s.mean())).values
        X = E[tr].astype(np.float64)
        mu = X.mean(0)
        Xc = X - mu
        w = np.linalg.solve(Xc.T @ Xc + 10.0 * np.eye(768), Xc.T @ (yt[tr] - yt[tr].mean()))
        f.loc[te, "img_ridge"] = (E[te].astype(np.float64) - mu) @ w
    P = P.merge(f[["article_id", "product_code", "img_ridge", "product_type_no"]], on="article_id", how="inner")
    del E
    g = [P["window"], P["department_no"]]
    P["act_pct"] = P.groupby(g)["actual_units"].rank(pct=True)
    res = {}
    for score in ("pred_units", "img_ridge"):
        P["sc_pct"] = P.groupby(g)[score].rank(pct=True)
        hi_s = P["sc_pct"] > 0.75
        bust = hi_s & (P["act_pct"] <= 0.5)
        hit = hi_s & (P["act_pct"] > 0.75)
        rho = P.groupby(g).apply(lambda d: d[score].rank().corr(d["actual_units"].rank())).mean()
        lab = {"pred_units": "full W=0 model", "img_ridge": "image-only ridge (L-14)"}[score]
        say(f"\n{lab}: within-department Spearman {rho:.3f}; scored top 25%: {int(hi_s.sum())} launches, of which "
            f"busts (sold bottom half) {int(bust.sum())} ({bust.sum() / hi_s.sum():.1%}), hits (sold top 25%) "
            f"{int(hit.sum())} ({hit.sum() / hi_s.sum():.1%})")
        # how well the score ranks light vs dark garments (garment brightness tercile within product type), within
        # window x department x tercile; bootstrap over products for the light - dark gap
        bq = f.set_index("article_id")["px_bright"].reindex(P["article_id"].values)
        terc = np.ceil(bq.groupby(P["product_type_no"].values).rank(pct=True).values * 3).clip(1, 3)
        P["terc"] = terc
        gg = [P["window"], P["department_no"], P["terc"]]

        def rho_t(D):
            r = D.groupby(gg_cols).apply(lambda d: d[score].rank().corr(d["actual_units"].rank()) if len(d) >= 10
                                         else np.nan)
            return r.groupby(level=2).mean()
        gg_cols = ["window", "department_no", "terc"]
        base = rho_t(P)
        pcs = P["product_code"].unique()
        gaps = []
        for _ in range(100):
            pick = pd.Series(RNG.choice(pcs, len(pcs)))
            D = P.merge(pick.rename("product_code").to_frame(), on="product_code")
            rb = rho_t(D)
            gaps.append(rb.get(3.0, np.nan) - rb.get(1.0, np.nan))
        lo_g, hi_g = np.nanpercentile(gaps, [2.5, 97.5])
        say(f"  ranking accuracy (within-department Spearman) by garment brightness tercile: dark {base.get(1.0):.3f}, "
            f"mid {base.get(2.0):.3f}, light {base.get(3.0):.3f}; light - dark {base.get(3.0) - base.get(1.0):+.3f} "
            f"[{lo_g:+.3f}, {hi_g:+.3f}] (100 product bootstraps)")
        del gg
        say("  attribute rate among busts vs hits (risk ratio, 95% cluster bootstrap over products); "
            "> 1 = over-represented among busts")
        idx = pd.Series(np.arange(len(f)), index=f["article_id"].values).reindex(P["article_id"].values).values
        sel = (bust | hit).values
        for name, (x, desc) in list(pa_.items()) + list(da_.items()):
            xv = x.values[idx].astype(float)
            m = sel & np.isfinite(xv)
            xb, isb, cl = xv[m], bust.values[m], pd.factorize(P["product_code"].values[m])[0]
            if xb[isb].sum() < 15 or xb[~isb].sum() < 15:
                continue
            nc = cl.max() + 1
            s1 = np.bincount(cl, xb * isb, minlength=nc)
            n1 = np.bincount(cl, isb.astype(float), minlength=nc)
            s0 = np.bincount(cl, xb * ~isb, minlength=nc)
            n0 = np.bincount(cl, (~isb).astype(float), minlength=nc)
            rr = (s1.sum() / n1.sum()) / (s0.sum() / n0.sum())
            W = RNG.poisson(1.0, size=(B, nc)).astype(np.float32)
            rb = ((W @ s1) / (W @ n1)) / ((W @ s0) / (W @ n0))
            lo_, hi_ = np.nanpercentile(rb, [2.5, 97.5])
            flag = " *" if (lo_ > 1 or hi_ < 1) else ""
            say(f"    {name:<16} busts {s1.sum() / n1.sum():6.1%}  hits {s0.sum() / n0.sum():6.1%}  "
                f"RR {rr:5.2f} [{lo_:4.2f}, {hi_:4.2f}]{flag}  {desc}")
            res[(score, name)] = (rr, lo_, hi_)
        # residual regression: actual pct - score pct on the attribute, within window x department
        say("  residual (actual percentile - score percentile, within department) by attribute, controls product "
            "type x window; in percentile points:")
        resid = (P["act_pct"] - P["sc_pct"]).values
        fe = [codes(P["product_type_no"].values, P["window"].values), codes(P["department_no"].values)]
        for name, (x, desc) in list(pa_.items()) + list(da_.items()):
            xv = x.values[idx].astype(float)
            if np.nansum(xv) < 30:
                continue
            b, lo_, hi_, n, n1, _ = effect(xv, resid, fe, P["product_code"].values)
            flag = " *" if (lo_ > 0 or hi_ < 0) else ""
            say(f"    {name:<16} {100 * b:+5.1f} [{100 * lo_:+5.1f}, {100 * hi_:+5.1f}]{flag}  (with {n1})  {desc}")
    say(f"rss_peak {rss():.2f} GB")


def profile(say, attr):
    """who are the launches with a given photo attribute: departments, product types, units, online share, photos."""
    f = load_frame()
    f = f[f["has_img"]].reset_index(drop=True)
    A, shot, bgc = photo_attrs(f)
    x = A[attr][0]
    art = pd.read_parquet(os.path.join(CACHE, "articles.parquet"),
                          columns=["article_id", "department_name", "product_type_name", "index_name", "prod_name"])
    f = f.merge(art, on="article_id", how="left")
    qs = [0.01, 0.05, 0.1, 0.25, 0.5]
    say("product_code quantiles by launch quarter:\n" +
        f.groupby("quarter")["product_code"].quantile(qs).unstack().round(0).astype(int).to_string())
    for v in (1.0, 0.0):
        s = f[x == v]
        say(f"{attr} = {v:.0f} product_code quantiles: " + str(s["product_code"].quantile(qs).round(0).to_dict()))
    for v in (1.0, 0.0):
        s = f[x == v]
        say(f"\n{attr} = {v:.0f}: {len(s)} launches; units weeks 2-8 median {s['units'].median():.0f} mean "
            f"{s['units'].mean():.1f}; online share week 1 {s['online0'].mean():.2f}; colours per product "
            f"{s['n_colours'].median():.0f}; launch months {s['launch'].dt.to_period('M').value_counts().head(4).to_dict()}")
        say("  index: " + str(s["index_name"].value_counts(normalize=True).head(6).round(3).to_dict()))
        say("  departments: " + str(s["department_name"].value_counts().head(10).to_dict()))
        say("  product types: " + str(s["product_type_name"].value_counts().head(10).to_dict()))
    s = f[x == 1].sample(min(12, int((x == 1).sum())), random_state=0)
    for _, r in s.iterrows():
        a = f"{int(r['article_id']):010d}"
        say(f"  {a} {r['prod_name']} | {r['department_name']} | units {r['units']:.0f} | "
            f"{os.path.join(CACHE, 'images', a[:3], a + '.jpg')}")


def sheet(say, col, lo, hi, n, out):
    """contact sheet of n launch photos whose `col` is in the [lo, hi] quantile range (1 = highest), for auditing."""
    from PIL import Image, ImageDraw
    f = load_frame()
    f = f[f["has_img"] & ~f["white_bg"]].reset_index(drop=True)
    q = f[col].rank(pct=True, ascending=False)
    s = f[(q > lo) & (q <= hi)]
    s = s.sample(min(n, len(s)), random_state=1)
    cols_ = 8
    W, H = 150, 225
    im = Image.new("RGB", (cols_ * W, int(np.ceil(len(s) / cols_)) * H), "white")
    d = ImageDraw.Draw(im)
    for k, (_, r) in enumerate(s.iterrows()):
        a = f"{int(r['article_id']):010d}"
        try:
            t = Image.open(os.path.join(CACHE, "images", a[:3], a + ".jpg")).convert("RGB")
            t.thumbnail((W - 6, H - 20))
            im.paste(t, ((k % cols_) * W + 3, (k // cols_) * H + 3))
        except Exception:                            # noqa: BLE001
            pass
        d.text(((k % cols_) * W + 3, (k // cols_) * H + H - 16), f"{r[col]:.3f} u{r['units']:.0f}", fill="black")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    im.save(out)
    say(f"{out}: {len(s)} photos with {col} in quantile ({lo}, {hi}] (of {len(f)}); value range "
        f"{s[col].min():.3f}..{s[col].max():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "photo", "desc", "misses", "profile", "sheet"])
    ap.add_argument("--attr", default="bg_white")
    ap.add_argument("--col", default="pt_model_cos")
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=0.01)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(HERE, "sheets", "sheet.png"))
    ap.add_argument("--log-file", default="")
    ap.add_argument("--from", dest="frm", default=FROM)
    a = ap.parse_args()
    FROM = a.frm
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
            out.flush()
    if a.what == "profile":
        profile(say, a.attr)
    elif a.what == "sheet":
        sheet(say, a.col, a.lo, a.hi, a.n, a.out)
    else:
        {"build": build, "photo": photo, "desc": desc, "misses": misses}[a.what](say)
    sys.stdout.flush()
    os._exit(0)
