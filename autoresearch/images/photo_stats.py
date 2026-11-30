"""E11b: photo-type and pixel features for every H&M product photo (pre-launch information).

  prompts  zero-shot photo type from the ViT-L-14 image embeddings (clip_vitl14.parquet) and the ViT-L-14 text tower:
           softmax over a few prompts (model shot / flat lay / hanger or ghost mannequin / fabric close-up), plus the
           raw cosine to each prompt. -> ~/.cache/hm/photo_type.parquet
  pixels   from a 64 px thumbnail (PIL draft decode): brightness and contrast of the garment pixels, mean saturation,
           share of near-white background, and the dominant garment colour (k-means, k=3, on non-background pixels:
           RGB + HSV of the largest cluster and its share). Resumable chunks in ~/.cache/hm/photo_parts/.
  finish   assembles the pixel chunks -> ~/.cache/hm/photo_pix.parquet

Usage: python -I photo_stats.py prompts|pixels|finish [--budget 480]
"""
import argparse
import colorsys
import os
import sys
import time

import numpy as np
import pandas as pd

CACHE = os.path.expanduser("~/.cache/hm")
PARTS = os.path.join(CACHE, "photo_parts")
CHUNK = 8192
PROMPTS = {
    "model": "a photo of a person wearing the clothes",
    "flat": "a product photo of clothes laid flat on a white background",
    "hanger": "a product photo of clothes on a hanger or an invisible mannequin",
    "detail": "a close-up photo of fabric texture",
}
# E14a: further zero-shot groups, each a softmax over its own prompts -> columns pt_<group>_<label>
GROUPS = {
    "frame": {"full": "a photo showing the whole garment from top to bottom",
              "close": "a cropped close-up photo showing only part of the garment"},
    "bg": {"plain": "a product photo on a plain studio background",
           "scene": "a photo taken in a room, on a street or outdoors"},
    "body": {"full": "a full-body photo of a model from head to toe",
             "upper": "a photo of a model's upper body only"},
    # presentation choices that do occur inside H&M's single packshot convention
    "fold": {"folded": "a neatly folded garment",
             "open": "a garment laid out flat and fully open"},
    "pack": {"pack": "a product in its retail packaging with a label",
             "bare": "a product without any packaging"},
    "view": {"back": "the back view of a garment",
             "front": "the front view of a garment"},
    "multi": {"multi": "several items shown together as a multipack",
              "single": "a single item shown on its own"},
    "styled": {"styled": "an outfit styled with accessories and other clothes",
               "alone": "one piece of clothing on its own"},
}
PIX_COLS = ["px_bright", "px_contrast", "px_sat", "px_bg", "px_dom_r", "px_dom_g", "px_dom_b", "px_dom_h", "px_dom_s",
            "px_dom_v", "px_dom_share", "px_bg_r", "px_bg_g", "px_bg_b",
            # E27: Hasler-Suesstrunk colourfulness, shares of neutral (saturation < 0.15), dark (luma < 0.25) and light
            # (luma > 0.75) garment pixels, and the saturation-weighted circular mean hue (sin, cos)
            "px_colourful", "px_neutral", "px_dark", "px_light", "px_hue_sin", "px_hue_cos"]


def img_path(aid):
    s = f"{int(aid):010d}"
    return os.path.join(CACHE, "images", s[:3], s + ".jpg")


def run_prompts():
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import clip_embed as ce
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    txt, tok = ce.load_l14_text(dev)

    def enc(texts):
        with torch.no_grad():
            T_ = txt(tok(list(texts)).to(dev)).float()
            return (T_ / T_.norm(dim=-1, keepdim=True)).cpu().numpy()
    T = enc(PROMPTS.values())
    TG = {g: enc(p.values()) for g, p in GROUPS.items()}
    del txt
    import pyarrow.parquet as pq
    tab = pq.read_table(os.path.join(CACHE, "clip_vitl14.parquet"))
    aid = tab.column("article_id").to_numpy()
    E = np.empty((len(aid), 768), np.float32)
    for j in range(768):
        E[:, j] = tab.column(f"e{j}").to_numpy()
    del tab
    S = E @ T.T                                     # cosine similarity to each prompt
    Z = np.exp(100 * (S - S.max(1, keepdims=True)))
    P = Z / Z.sum(1, keepdims=True)
    df = pd.DataFrame({"article_id": aid.astype(np.int32)})
    for k, name in enumerate(PROMPTS):
        df[f"pt_{name}"] = P[:, k].astype(np.float32)
        df[f"pt_{name}_cos"] = S[:, k].astype(np.float32)
    top = np.array(list(PROMPTS))[P.argmax(1)]
    print("photo type (argmax):", pd.Series(top).value_counts(normalize=True).round(3).to_dict(), flush=True)
    for g, p in GROUPS.items():
        Sg = E @ TG[g].T
        Zg = np.exp(100 * (Sg - Sg.max(1, keepdims=True)))
        Pg = Zg / Zg.sum(1, keepdims=True)
        for k, lab in enumerate(p):
            df[f"pt_{g}_{lab}"] = Pg[:, k].astype(np.float32)
        tg = np.array(list(p))[Pg.argmax(1)]
        print(f"{g} (argmax):", pd.Series(tg).value_counts(normalize=True).round(3).to_dict(), flush=True)
    df.to_parquet(os.path.join(CACHE, "photo_type.parquet"), index=False)


def kmeans_dom(px, k=3, it=8):
    """dominant colour of the pixels (n x 3, 0..1): k-means with quantile init; returns centre and its share."""
    lum = px @ np.array([0.299, 0.587, 0.114], np.float32)
    order = np.argsort(lum)
    C = px[order[np.linspace(0, len(px) - 1, k).astype(int)]].copy()
    for _ in range(it):
        lab = ((px[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        for c in range(k):
            m = lab == c
            if m.any():
                C[c] = px[m].mean(0)
    cnt = np.bincount(lab, minlength=k)
    j = cnt.argmax()
    return C[j], cnt[j] / len(px)


def pix_features(aid):
    from PIL import Image
    try:
        im = Image.open(img_path(aid))
        im.draft("RGB", (128, 128))
        im = im.convert("RGB")
        im.thumbnail((64, 64))
        a = np.asarray(im, dtype=np.float32) / 255.0
    except Exception:                                # noqa: BLE001
        return np.full(len(PIX_COLS), np.nan, np.float32)
    px = a.reshape(-1, 3)
    # background = close to the photo's own border colour (H&M shots are on light grey, ~0.9, not pure white)
    border = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3), a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
    bgcol = np.median(border, 0)
    bg = np.sqrt(((px - bgcol) ** 2).sum(1)) < 0.06
    fg = px[~bg] if (~bg).sum() >= 20 else px
    lum = fg @ np.array([0.299, 0.587, 0.114], np.float32)
    mx, mn = fg.max(1), fg.min(1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    c, share = kmeans_dom(fg)
    h, s, v = colorsys.rgb_to_hsv(*[float(x) for x in c])
    rg = fg[:, 0] - fg[:, 1]
    yb = 0.5 * (fg[:, 0] + fg[:, 1]) - fg[:, 2]
    colourful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    # per-pixel hue (radians) for the circular mean, weighted by saturation
    r_, g_, b_ = fg[:, 0], fg[:, 1], fg[:, 2]
    hue = np.arctan2(np.sqrt(3) * (g_ - b_), 2 * r_ - g_ - b_)
    w = sat + 1e-6
    hs, hc = (w * np.sin(hue)).sum() / w.sum(), (w * np.cos(hue)).sum() / w.sum()
    return np.array([lum.mean(), lum.std(), sat.mean(), bg.mean(), c[0], c[1], c[2], h, s, v, share,
                     bgcol[0], bgcol[1], bgcol[2], colourful, (sat < 0.15).mean(), (lum < 0.25).mean(),
                     (lum > 0.75).mean(), hs, hc], np.float32)


def run_pixels(budget):
    from multiprocessing import get_context
    os.makedirs(PARTS, exist_ok=True)
    arts = pd.read_parquet(os.path.join(CACHE, "articles.parquet"), columns=["article_id"])["article_id"].values
    ids = np.sort(arts[[os.path.exists(img_path(a)) for a in arts]]).astype(np.int64)
    todo = [c for c in range(0, len(ids), CHUNK) if not os.path.exists(os.path.join(PARTS, f"pix_{c // CHUNK:04d}.npz"))]
    print(f"{len(ids)} photos, {len(todo)} chunks to do", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(3) as pool:
        for c in todo:
            cid = ids[c:c + CHUNK]
            F = np.stack(pool.map(pix_features, cid, chunksize=64))
            np.savez(os.path.join(PARTS, f"pix_{c // CHUNK:04d}.npz"), ids=cid, f=F)
            print(f"chunk {c // CHUNK}: {len(cid)} photos, elapsed {time.time() - t0:.0f}s", flush=True)
            if time.time() - t0 > budget and c != todo[-1]:
                print("BUDGET stop; run again to resume", flush=True)
                break


def finish():
    fs = sorted(f for f in os.listdir(PARTS) if f.startswith("pix_"))
    z = [np.load(os.path.join(PARTS, f)) for f in fs]
    df = pd.DataFrame(np.concatenate([p["f"] for p in z]), columns=PIX_COLS)
    df.insert(0, "article_id", np.concatenate([p["ids"] for p in z]).astype(np.int32))
    df.to_parquet(os.path.join(CACHE, "photo_pix.parquet"), index=False)
    print(f"photo_pix.parquet: {len(df)} rows from {len(fs)} chunks; NaN rows {int(df[PIX_COLS[0]].isna().sum())}")
    print(df[PIX_COLS].describe().round(3).to_string(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prompts", "pixels", "finish"])
    ap.add_argument("--budget", type=float, default=480)
    a = ap.parse_args()
    {"prompts": run_prompts, "pixels": lambda: run_pixels(a.budget), "finish": finish}[a.what]()
    os._exit(0)
