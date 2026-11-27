"""Compute OpenCLIP ViT-B-32 (laion2b) image and text embeddings for every H&M article, once, shared.

Outputs (in ~/.cache/hm):
  clip_vitb32.parquet       article_id int32 + e0..e511 float16, L2-normalised (articles with an image only)
  clip_text_vitb32.parquet  article_id int32 + t0..t511 float16, L2-normalised, text = prod_name + ". " + detail_desc

Frugal by design (three other loops share the 16 GB Mac): torch 3 threads, 3 DataLoader workers, batch 64,
JPEG decoded with PIL draft mode (DCT downscale) so a ~1750 px image never decodes at full size. Images are padded to
a white square before the CLIP transform, so the whole garment is kept (H&M shots are portrait; a centre crop
would cut the hem or collar). Resumable: image chunks of 4096 articles are saved to clip_parts/ and the script stops
cleanly after --budget seconds, so it can run under a 10-minute foreground timeout and be started again.

Usage: python -I clip_embed.py image|text|finish [--budget 540]
"""
import argparse
import os
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

CACHE = os.path.expanduser("~/.cache/hm")
IMG_DIR = os.path.join(CACHE, "images")
PARTS = os.path.join(CACHE, "clip_parts")
CHUNK = 4096
BATCH = 64
MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on macOS


def img_path(aid):
    s = f"{int(aid):010d}"
    return os.path.join(IMG_DIR, s[:3], s + ".jpg")


class Images(torch.utils.data.Dataset):
    def __init__(self, ids, preprocess):
        self.ids, self.pre = ids, preprocess

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        try:
            im = Image.open(img_path(self.ids[i]))
            im.draft("RGB", (448, 448))
            im = im.convert("RGB")
            w, h = im.size
            s = max(w, h)
            sq = Image.new("RGB", (s, s), (255, 255, 255))
            sq.paste(im, ((s - w) // 2, (s - h) // 2))
            return self.pre(sq), 1
        except Exception:                                   # noqa: BLE001  unreadable / truncated file
            return torch.zeros(3, 224, 224), 0


def load_model():
    import open_clip
    torch.set_num_threads(3)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _, pre = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model.eval().to(dev)
    return model, pre, open_clip.get_tokenizer(MODEL), dev


def mps_gb():
    try:
        return torch.mps.driver_allocated_memory() / 1e9
    except Exception:                                        # noqa: BLE001
        return float("nan")


def run_images(budget):
    os.makedirs(PARTS, exist_ok=True)
    arts = pd.read_parquet(os.path.join(CACHE, "articles.parquet"), columns=["article_id"])["article_id"].values
    have = np.array([os.path.exists(img_path(a)) for a in arts])
    ids = np.sort(arts[have]).astype(np.int64)
    print(f"articles {len(arts)}, with image {len(ids)} ({have.mean():.3f})", flush=True)
    todo = [c for c in range(0, len(ids), CHUNK)
            if not os.path.exists(os.path.join(PARTS, f"img_{c // CHUNK:04d}.npz"))]
    if not todo:
        return True
    model, pre, _, dev = load_model()
    order = np.concatenate([ids[c:c + CHUNK] for c in todo])   # chunks back to back, CHUNK is a multiple of BATCH
    dl = torch.utils.data.DataLoader(Images(order, pre), batch_size=BATCH, num_workers=3,
                                     multiprocessing_context="spawn")
    it = iter(dl)
    t0 = time.time()
    with torch.no_grad():
        for c in todo:
            cid = ids[c:c + CHUNK]
            embs, oks, tc = [], [], time.time()
            for _ in range((len(cid) + BATCH - 1) // BATCH):
                x, ok = next(it)
                e = model.encode_image(x.to(dev))
                e = e / e.norm(dim=-1, keepdim=True)
                embs.append(e.float().cpu().numpy().astype(np.float16))
                oks.append(ok.numpy())
            E, OK = np.concatenate(embs), np.concatenate(oks).astype(bool)
            np.savez(os.path.join(PARTS, f"img_{c // CHUNK:04d}.npz"), ids=cid[OK], emb=E[OK])
            ch = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9
            print(f"chunk {c // CHUNK}: {len(cid)} imgs ({(~OK).sum()} unreadable) {len(cid) / (time.time() - tc):.0f}"
                  f" img/s  rss_peak main {rss_gb():.2f} GB, worker {ch:.2f} GB  mps {mps_gb():.2f} GB"
                  f"  elapsed {time.time() - t0:.0f}s", flush=True)
            if time.time() - t0 > budget and c != todo[-1]:
                print("BUDGET stop; run again to resume", flush=True)
                os._exit(2)                                    # skip joining workers mid-prefetch
    return True


def run_text():
    a = pd.read_parquet(os.path.join(CACHE, "articles.parquet"), columns=["article_id", "prod_name", "detail_desc"])
    a = a.sort_values("article_id")
    docs = (a["prod_name"].fillna("") + ". " + a["detail_desc"].fillna("")).str.strip().tolist()
    model, _, tok, dev = load_model()
    t0, embs = time.time(), []
    with torch.no_grad():
        for i in range(0, len(docs), 256):
            t = tok(docs[i:i + 256]).to(dev)                 # truncates to the 77-token context
            e = model.encode_text(t)
            embs.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy().astype(np.float16))
    E = np.concatenate(embs)
    df = pd.DataFrame(E, columns=[f"t{j}" for j in range(E.shape[1])])
    df.insert(0, "article_id", a["article_id"].values.astype(np.int32))
    df.to_parquet(os.path.join(CACHE, "clip_text_vitb32.parquet"), index=False)
    print(f"text: {len(df)} articles, {len(df) / (time.time() - t0):.0f} docs/s, rss_peak {rss_gb():.2f} GB,"
          f" mps {mps_gb():.2f} GB", flush=True)


def finish():
    fs = sorted(f for f in os.listdir(PARTS) if f.startswith("img_"))
    parts = [np.load(os.path.join(PARTS, f)) for f in fs]
    ids = np.concatenate([p["ids"] for p in parts]).astype(np.int32)
    E = np.concatenate([p["emb"] for p in parts])
    df = pd.DataFrame(E, columns=[f"e{j}" for j in range(E.shape[1])])
    df.insert(0, "article_id", ids)
    df.to_parquet(os.path.join(CACHE, "clip_vitb32.parquet"), index=False)
    n = np.linalg.norm(E.astype(np.float32), axis=1)
    print(f"image parquet: {len(df)} articles from {len(fs)} chunks; norm {n.min():.3f}..{n.max():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["image", "text", "finish"])
    ap.add_argument("--budget", type=float, default=540)
    a = ap.parse_args()
    if a.what == "image":
        sys.exit(0 if run_images(a.budget) else 2)
    elif a.what == "text":
        run_text()
    else:
        finish()
