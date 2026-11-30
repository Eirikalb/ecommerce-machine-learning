"""E25: a new brand's descriptions. The E22 design on text: in window Oct-Nov 2019 the same random half of the test
launches with a photo ("the new brand") gets rewritten product names and descriptions; training launches and the other
half keep H&M's own text. The full model (a30e8be) reads text twice: the TF-IDF text score (ridge on name +
description) and the CLIP ViT-B/32 text embedding inside the photo + text network.

Variants of the brand's text:
  orig     unchanged (control)
  short    the name, plus the first 6 words of the description
  notype   every word that appears in any H&M product-type, product-group, garment-group or department name removed
           from name and description (no H&M product-type vocabulary)
  colmat   only colour and material words (name dropped), e.g. "black cotton jersey"
  tone     a marketing template from colour + first material: "Meet your new favourite in black. Soft cotton, easy to
           wear, made for every day." (different tone, no type words)
  empty    no name and no description
Fix "align": the brand's CLIP text embeddings shifted to the house mean of the same window (as E24 for photos) and its
TF-IDF text score matched to the house's mean / sd (BRAND_TXT_ALIGN in early_train.py).

Usage: python brand_text.py prepare | run [--align] [--variants ...] [--budget 420] | report [--log-file path]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/hm")
OUTD = os.path.join(CACHE, "e25")
LO, HI = "2019-10-01", "2019-12-01"
HALF = os.path.join(CACHE, "e22", f"half_{LO}.npy")
VARIANTS = ["orig", "short", "notype", "colmat", "tone", "empty"]
sys.path.insert(0, HERE)

CHILD = r'''
import os, sys, json, runpy
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np, pandas as pd
import early_prepare as ep, rolling_eval as rv
_ld = rv.make_window_loader(ep, LO, HI)
NEW = pd.read_parquet(TEXT).set_index("article_id")
def _wrap(*a, **k):
    s = _ld(*a, **k)
    art = s.articles.copy()
    ix = art.index.intersection(NEW.index)
    art.loc[ix, "prod_name"] = NEW.loc[ix, "prod_name"].values
    art.loc[ix, "detail_desc"] = NEW.loc[ix, "detail_desc"].values
    s.articles = art
    return s
ep.load_split = _wrap
cap = {}
ep.report = lambda p: cap.update(p)
g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__", init_globals={"_OVERRIDE": OVR})
st = ep._STATE
y, ids, grp, sc = st["y_test"], st["test_ids"], st["groups"], st["scored"]
half = np.isin(np.asarray(ids), np.load(HALFP))
out = {}
for W in (0, 1, 2):
    p = np.asarray(ep._as_pred(cap[W], ids), dtype=float)
    d = pd.DataFrame({"p": p[sc], "y": np.asarray(y)[sc], "g": np.asarray(grp)[sc], "h": half[sc]})
    ph = th = n = 0
    for _, x in d.groupby("g"):
        k = max(1, int(len(x) * 0.1))
        ph += x.sort_values("p", ascending=False, kind="stable")["h"].values[:k].sum()
        th += x.sort_values("y", ascending=False, kind="stable")["h"].values[:k].sum()
        n += k
    out[f"w{W}_half_picks"], out[f"w{W}_half_winners"] = ph / n, th / n
F = g["IMGF"].reindex(np.asarray(ids))
T = g["TXT"].reindex(np.asarray(ids))
np.savez(NPZ, ids=np.asarray(ids), half=half, scored=np.asarray(sc), img_mlp=F["img_mlp"].values,
         text_score=T["text_score"].values, y=np.asarray(y, dtype=float), grp=np.asarray(grp).astype(str),
         **{f"p{W}": np.asarray(ep._as_pred(cap[W], ids), dtype=float) for W in (0, 1, 2)})
print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
'''


def words(s):
    return re.findall(r"[a-z][a-z\-]*", str(s).lower())


def rewrite(art, ids):
    from content_analysis import MATERIAL
    a = art.set_index("article_id").loc[ids]
    typew = set()
    for c in ("product_type_name", "product_group_name", "garment_group_name", "department_name", "section_name"):
        for v in art[c].dropna().unique():
            typew.update(words(v))
    typew -= {"and", "s", "the", "of", "in", "with"}
    colw = set()
    for c in ("colour_group_name", "perceived_colour_master_name", "perceived_colour_value_name"):
        for v in art[c].dropna().unique():
            colw.update(words(v))
    mat = set(MATERIAL)
    out = {}
    for v in VARIANTS:
        names, descs = [], []
        for _, r in a.iterrows():
            nm, ds = str(r["prod_name"] or ""), str(r["detail_desc"] or "")
            if v == "orig":
                n2, d2 = nm, ds
            elif v == "short":
                n2, d2 = nm, " ".join(ds.split()[:6])
            elif v == "notype":
                def keepw(w):
                    return w not in typew and w.rstrip("s") not in typew and w + "s" not in typew
                n2 = " ".join(w for w in words(nm) if keepw(w))
                d2 = " ".join(w for w in words(ds) if keepw(w))
            elif v == "colmat":
                keep = [w for w in words(r["colour_group_name"]) if w in colw] + \
                       [w for w in words(ds) if w in mat or w in colw]
                n2, d2 = "", " ".join(dict.fromkeys(keep))
            elif v == "tone":
                col = str(r["colour_group_name"]).lower()
                m = [w for w in words(ds) if w in mat]
                n2 = ""
                d2 = (f"Meet your new favourite in {col}." + (f" Soft {m[0]}," if m else " Soft fabric,")
                      + " easy to wear, made for every day.")
            else:
                n2, d2 = "", ""
            names.append(n2)
            descs.append(d2)
        out[v] = pd.DataFrame({"article_id": np.asarray(ids).astype(np.int32), "prod_name": names, "detail_desc": descs})
    return out


def l14_like(path, ids, col):
    import pyarrow.parquet as pq
    tab = pq.read_table(path)
    aid = tab.column("article_id").to_numpy()
    pos = pd.Series(np.arange(len(aid)), index=aid).reindex(ids).values
    ok = np.isfinite(pos)
    names = [c for c in tab.column_names if c.startswith(col)]
    E = np.zeros((len(ids), len(names)), np.float32)
    p = pos[ok].astype(int)
    for j, nm in enumerate(names):
        E[ok, j] = tab.column(nm).to_numpy()[p]
    return E, ok


def prepare():
    import torch
    import clip_embed as ce
    os.makedirs(OUTD, exist_ok=True)
    art = pd.read_parquet(os.path.join(CACHE, "articles.parquet"))
    half = np.load(HALF)
    tx = rewrite(art, half)
    fr = pd.read_parquet(os.path.join(CACHE, "content_frame.parquet"), columns=["article_id", "launch"])
    keep = fr.loc[fr["launch"] < pd.Timestamp(HI), "article_id"].values.astype(np.int64)
    T0, ok = l14_like(os.path.join(CACHE, "clip_text_vitb32.parquet"), keep, "t")
    keep, T0 = keep[ok], T0[ok]
    sel = np.isin(keep, half)
    test_ids = np.load(os.path.join(HERE, ".style_cache", f"{LO}_orig.npz"))["ids"]
    house = np.isin(keep, test_ids) & ~sel
    ce.MODEL_KIND = "clip"
    model, _, tok, dev = ce.load_model()
    for v, df in tx.items():
        df.to_parquet(os.path.join(OUTD, f"text_{v}.parquet"), index=False)
        docs = (df["prod_name"].fillna("") + ". " + df["detail_desc"].fillna("")).str.strip().tolist()
        E = []
        with torch.no_grad():
            for i in range(0, len(docs), 256):
                e = model.encode_text(tok(docs[i:i + 256]).to(dev)).float()
                E.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
        E = pd.DataFrame(np.concatenate(E), index=df["article_id"].values).reindex(keep[sel]).values
        for fix in ("", "_align"):
            T = T0.copy()
            Eb = E.copy()
            if fix:
                Eb = Eb - Eb.mean(0) + T0[house].mean(0)
                Eb = Eb / np.linalg.norm(Eb, axis=1, keepdims=True)
            T[sel] = Eb
            out = pd.DataFrame(T.astype(np.float16), columns=[f"t{j}" for j in range(T.shape[1])])
            out.insert(0, "article_id", keep.astype(np.int32))
            out.to_parquet(os.path.join(OUTD, f"txt_{LO}_{v}{fix}.parquet"), index=False)
        cos = (E * T0[sel]).sum(1)
        ex = df.iloc[0]
        print(f"{v}: {len(df)} brand texts; cosine to the original text embedding median {np.median(cos):.3f}; e.g. "
              f"'{ex['prod_name']}. {ex['detail_desc'][:80]}'", flush=True)


def run(variants, align, budget):
    t0 = time.time()
    tag = "_align" if align else ""
    for v in variants:
        jp = os.path.join(OUTD, f"run_{v}{tag}.json")
        if os.path.exists(jp):
            continue
        if time.time() - t0 > budget:
            print("BUDGET stop; run again to resume", flush=True)
            return
        ovr = {"TXT_FILE": f"e25/txt_{LO}_{v}{tag}.parquet"}
        if align:
            ovr["BRAND_TXT_ALIGN"] = HALF
        code = (f"HERE = {HERE!r}\nLO = {LO!r}\nHI = {HI!r}\nTEXT = {os.path.join(OUTD, f'text_{v}.parquet')!r}\n"
                f"OVR = {ovr!r}\nHALFP = {HALF!r}\nNPZ = {os.path.join(OUTD, f'run_{v}{tag}.npz')!r}\n" + CHILD)
        ts = time.time()
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=480)
        line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            print(f"FAILED {v}: {r.stderr[-1500:]}", flush=True)
            return
        res = json.loads(line[0][7:])
        json.dump(res, open(jp, "w"))
        print(f"{v}{tag}: brand picks W0 {res['w0_half_picks']:.1%} / W1 {res['w1_half_picks']:.1%} / W2 "
              f"{res['w2_half_picks']:.1%} (fair {res['w0_half_winners']:.1%})  ({time.time() - ts:.0f}s)", flush=True)


def uc_sub(z, W, m):
    sc = z["scored"] & m
    num = den = 0.0
    for gname in np.unique(z["grp"][sc]):
        ix = np.where(sc & (z["grp"] == gname))[0]
        if len(ix) < 10:
            continue
        k = max(1, int(len(ix) * 0.1))
        num += z["y"][ix[np.argsort(-z[f"p{W}"][ix], kind="stable")[:k]]].sum()
        den += z["y"][ix[np.argsort(-z["y"][ix], kind="stable")[:k]]].sum()
    return num / den


def report(say):
    say("E25: a new brand's descriptions in the full model (a30e8be), window Oct-Nov 2019; the brand = the E22 random "
        "half (2,306 of 4,586 launches with a photo); its share of the true top 10% is the fair value (46.5%). Text "
        "score shift = mean change of the brand's TF-IDF text score vs the control, in SD of the control's test "
        "values; network shift = the same for the photo + text network.")
    for tag, lab in (("", "as shipped"), ("_align", "with text brand alignment")):
        base_p = os.path.join(OUTD, f"run_orig{tag}.npz")
        if not os.path.exists(base_p):
            continue
        base = np.load(base_p)
        say(f"\n{lab}:\n\n| Brand text | text score shift (SD) | network shift (SD) | brand's share of picks W0 / W1 / W2 | "
            f"units captured inside the brand W0 / W1 / W2 |")
        say("|---|---|---|---|---|")
        for v in VARIANTS:
            jp = os.path.join(OUTD, f"run_{v}{tag}.json")
            if not os.path.exists(jp):
                continue
            r = json.load(open(jp))
            z = np.load(os.path.join(OUTD, f"run_{v}{tag}.npz"))
            h = z["half"]
            sh = {}
            for k in ("text_score", "img_mlp"):
                m = h & np.isfinite(base[k]) & np.isfinite(z[k])
                sh[k] = (z[k][m].mean() - base[k][m].mean()) / np.nanstd(base[k][~h])
            ins = [uc_sub(z, W, h) for W in (0, 1, 2)]
            say(f"| {v} | {sh['text_score']:+.2f} | {sh['img_mlp']:+.2f} | {r['w0_half_picks']:.1%} / "
                f"{r['w1_half_picks']:.1%} / {r['w2_half_picks']:.1%} | " + " / ".join(f"{x:.3f}" for x in ins) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prepare", "run", "report"])
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--budget", type=float, default=420)
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
            out.flush()
    if a.what == "prepare":
        prepare()
    elif a.what == "run":
        run(a.variants.split(","), a.align, a.budget)
    else:
        report(say)
    os._exit(0)
