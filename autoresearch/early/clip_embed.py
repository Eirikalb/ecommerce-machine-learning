"""Compute OpenCLIP ViT-B-32 (laion2b) image and text embeddings for every H&M article, once, shared.

Outputs (in ~/.cache/hm):
  clip_vitb32.parquet       article_id int32 + e0..e511 float16, L2-normalised (articles with an image only)
  clip_text_vitb32.parquet  article_id int32 + t0..t511 float16, L2-normalised, text = prod_name + ". " + detail_desc

Frugal by design (three other loops share the 16 GB Mac): torch 3 threads, 3 DataLoader workers, batch 64,
JPEG decoded with PIL draft mode (DCT downscale) so a ~1750 px image never decodes at full size. Images are padded to
a white square before the CLIP transform, so the whole garment is kept (H&M shots are portrait; a centre crop
would cut the hem or collar). Resumable: image chunks of 4096 articles are saved to clip_parts/ and the script stops
cleanly after --budget seconds, so it can run under a 10-minute foreground timeout and be started again.

Usage: python -I clip_embed.py image|text|finish [--budget 540] [--model clip|resnet50]

--model clip_b16: OpenCLIP ViT-B-16 laion2b_s34b_b88k (E10i, a stronger image model) -> clip_vitb16.parquet (e0..e511).
--model clip_l14: OpenCLIP ViT-L-14 laion2b_s32b_b82k (E10l), vision tower only in fp16 -> clip_vitl14.parquet (e0..e767).
--model resnet50 (E10h leakage check): torchvision ResNet-50, ImageNet-1k weights (data from ~2012, long before the
H&M 2018-2020 catalogue, unlike LAION-2B, crawled up to 2021). 2048-d average-pooled features, reduced to 512 dims by
PCA over all images at the finish step, then L2-normalised: ~/.cache/hm/resnet50_in1k.parquet (r0..r511 float16).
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
    def __init__(self, ids, preprocess, crop="full"):
        self.ids, self.pre, self.crop = ids, preprocess, crop

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        try:
            im = Image.open(img_path(self.ids[i]))
            im.draft("RGB", (448, 448))
            im = im.convert("RGB")
            w, h = im.size
            if self.crop != "full":     # E10aa: top / bottom half, ~1.5x the effective resolution of the full shot
                im = im.crop((0, 0, w, h // 2) if self.crop == "top" else (0, h // 2, w, h))
                w, h = im.size
            s = max(w, h)
            sq = Image.new("RGB", (s, s), (255, 255, 255))
            sq.paste(im, ((s - w) // 2, (s - h) // 2))
            return self.pre(sq), 1
        except Exception:                                   # noqa: BLE001  unreadable / truncated file
            return torch.zeros(3, 224, 224), 0


MODEL_KIND = "clip"


def load_model():
    if MODEL_KIND == "resnet50":
        import torchvision
        torch.set_num_threads(3)
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        m = torchvision.models.resnet50(weights=w)
        m.fc = torch.nn.Identity()
        m.eval().to(dev)
        m.encode_image = m.forward
        return m, w.transforms(), None, dev
    import open_clip
    torch.set_num_threads(3)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if MODEL_KIND == "clip_l14":
        return load_l14(dev)
    mname, ptag = (MODEL, PRETRAINED) if MODEL_KIND in ("clip", "clip_top", "clip_bot") else \
        ("ViT-B-16", "laion2b_s34b_b88k")
    model, _, pre = open_clip.create_model_and_transforms(mname, pretrained=ptag)
    model.eval().to(dev)
    return model, pre, open_clip.get_tokenizer(mname), dev


def load_l14(dev):
    """E10l: OpenCLIP ViT-L-14 laion2b_s32b_b82k, vision tower only, fp16. Built from the model config and filled
    tensor by tensor from the safetensors file, so the full fp32 CLIP model (1.7 GB) and a second copy of its state dict
    are never in memory together (peak ~1.3 GB instead of ~3.4 GB)."""
    import open_clip
    from huggingface_hub import hf_hub_download
    from open_clip.model import _build_vision_tower
    from open_clip.transform import image_transform
    from safetensors import safe_open
    cfg = open_clip.get_model_config("ViT-L-14")
    pc = open_clip.get_pretrained_cfg("ViT-L-14", "laion2b_s32b_b82k")
    vis = _build_vision_tower(cfg["embed_dim"], cfg["vision_cfg"], quick_gelu=cfg.get("quick_gelu", False)).half()
    from huggingface_hub import list_repo_files
    repo = pc["hf_hub"].strip("/")
    files = list_repo_files(repo)
    if "open_clip_model.safetensors" in files:
        path = hf_hub_download(repo, "open_clip_model.safetensors")
        with safe_open(path, framework="pt") as f:
            sd = {k[len("visual."):]: f.get_tensor(k).half() for k in f.keys() if k.startswith("visual.")}
    else:                                   # laion L-14 has only the torch .bin: memory-mapped, so no RAM copy
        path = hf_hub_download(repo, "open_clip_pytorch_model.bin")
        full = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        full = full.get("state_dict", full)
        # copy each tensor straight into the fp16 model (no second fp16 copy of the state dict: E15 saw a 3.2 GB peak)
        target = vis.state_dict()
        seen = set()
        with torch.no_grad():
            for k, v in full.items():
                if k.startswith("visual."):
                    target[k[len("visual."):]].copy_(v)
                    seen.add(k[len("visual."):])
        assert seen == set(target), (set(target) - seen, seen - set(target))
        del full, target
        sd = None
    if sd is not None:
        vis.load_state_dict(sd, strict=True)
    del sd
    vis.eval().to(dev)
    vis.encode_image = lambda x: vis(x.half())
    pre = image_transform(cfg["vision_cfg"]["image_size"], is_train=False, mean=pc["mean"], std=pc["std"])
    print(f"ViT-L-14 vision tower loaded: {sum(p.numel() for p in vis.parameters()) / 1e6:.0f}M params, "
          f"mean {pc['mean']}, rss_peak {rss_gb():.2f} GB", flush=True)
    return vis, pre, None, dev


def load_l14_text(dev):
    """E10t: the text tower of the same ViT-L-14 laion2b model, fp16, from the memory-mapped .bin."""
    import open_clip
    from huggingface_hub import hf_hub_download
    from open_clip.model import _build_text_tower
    cfg = open_clip.get_model_config("ViT-L-14")
    pc = open_clip.get_pretrained_cfg("ViT-L-14", "laion2b_s32b_b82k")
    txt = _build_text_tower(cfg["embed_dim"], cfg["text_cfg"], quick_gelu=cfg.get("quick_gelu", False)).half()
    path = hf_hub_download(pc["hf_hub"].strip("/"), "open_clip_pytorch_model.bin")
    full = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    full = full.get("state_dict", full)
    want = set(txt.state_dict().keys())
    sd = {k: v.half() for k, v in full.items() if k in want}
    del full
    missing, unexpected = txt.load_state_dict(sd, strict=False)
    assert not unexpected and all("attn_mask" in m for m in missing), (missing, unexpected)
    del sd
    txt.eval().to(dev)
    print(f"ViT-L-14 text tower loaded: {sum(p.numel() for p in txt.parameters()) / 1e6:.0f}M params, "
          f"rss_peak {rss_gb():.2f} GB", flush=True)
    return txt, open_clip.get_tokenizer("ViT-L-14")


def mps_gb():
    try:
        return torch.mps.driver_allocated_memory() / 1e9
    except Exception:                                        # noqa: BLE001
        return float("nan")


def run_images(budget):
    os.makedirs(PARTS, exist_ok=True)
    pre_tag = {"clip": "img_", "resnet50": "r50_", "clip_b16": "b16_", "clip_l14": "l14_", "clip_top": "top_",
               "clip_bot": "bot_"}[MODEL_KIND]
    crop = {"clip_top": "top", "clip_bot": "bot"}.get(MODEL_KIND, "full")
    arts = pd.read_parquet(os.path.join(CACHE, "articles.parquet"), columns=["article_id"])["article_id"].values
    have = np.array([os.path.exists(img_path(a)) for a in arts])
    ids = np.sort(arts[have]).astype(np.int64)
    print(f"articles {len(arts)}, with image {len(ids)} ({have.mean():.3f})", flush=True)
    todo = [c for c in range(0, len(ids), CHUNK)
            if not os.path.exists(os.path.join(PARTS, f"{pre_tag}{c // CHUNK:04d}.npz"))]
    if not todo:
        return True
    model, pre, _, dev = load_model()
    order = np.concatenate([ids[c:c + CHUNK] for c in todo])   # chunks back to back, CHUNK is a multiple of BATCH
    dl = torch.utils.data.DataLoader(Images(order, pre, crop), batch_size=BATCH, num_workers=3,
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
                if MODEL_KIND != "resnet50":
                    e = e / e.norm(dim=-1, keepdim=True)
                embs.append(e.float().cpu().numpy().astype(np.float16))
                oks.append(ok.numpy())
            E, OK = np.concatenate(embs), np.concatenate(oks).astype(bool)
            np.savez(os.path.join(PARTS, f"{pre_tag}{c // CHUNK:04d}.npz"), ids=cid[OK], emb=E[OK])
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
    if MODEL_KIND == "clip_l14":
        torch.set_num_threads(3)
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        txt, tok = load_l14_text(dev)
        encode, outf = (lambda t: txt(t)), "clip_text_vitl14.parquet"
    else:
        model, _, tok, dev = load_model()
        encode, outf = model.encode_text, "clip_text_vitb32.parquet"
    t0, embs = time.time(), []
    with torch.no_grad():
        for i in range(0, len(docs), 256):
            t = tok(docs[i:i + 256]).to(dev)                 # truncates to the 77-token context
            e = encode(t).float()
            embs.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float16))
    E = np.concatenate(embs)
    df = pd.DataFrame(E, columns=[f"t{j}" for j in range(E.shape[1])])
    df.insert(0, "article_id", a["article_id"].values.astype(np.int32))
    df.to_parquet(os.path.join(CACHE, outf), index=False)
    print(f"text: {len(df)} articles, {len(df) / (time.time() - t0):.0f} docs/s, rss_peak {rss_gb():.2f} GB,"
          f" mps {mps_gb():.2f} GB", flush=True)


def finish_r50():
    fs = sorted(f for f in os.listdir(PARTS) if f.startswith("r50_"))
    n, mu, C = 0, None, None
    for f in fs:                                             # streaming mean / covariance, 2048 x 2048
        X = np.load(os.path.join(PARTS, f))["emb"].astype(np.float64)
        mu = X.sum(0) if mu is None else mu + X.sum(0)
        C = X.T @ X if C is None else C + X.T @ X
        n += len(X)
    mu /= n; C = C / n - np.outer(mu, mu)
    ev, V = np.linalg.eigh(C)
    V = V[:, ::-1][:, :512]
    print(f"PCA 2048 -> 512 keeps {ev[::-1][:512].sum() / ev.sum():.3f} of the variance")
    ids, Z = [], []
    for f in fs:
        z = np.load(os.path.join(PARTS, f))
        P = (z["emb"].astype(np.float32) - mu.astype(np.float32)) @ V.astype(np.float32)
        Z.append((P / np.linalg.norm(P, axis=1, keepdims=True)).astype(np.float16)); ids.append(z["ids"])
    E = np.concatenate(Z)
    df = pd.DataFrame(E, columns=[f"r{j}" for j in range(E.shape[1])])
    df.insert(0, "article_id", np.concatenate(ids).astype(np.int32))
    df.to_parquet(os.path.join(CACHE, "resnet50_in1k.parquet"), index=False)
    print(f"resnet50 parquet: {len(df)} articles from {len(fs)} chunks")


def _image_file():
    return {"clip_b16": ("b16_", "clip_vitb16.parquet"), "clip_l14": ("l14_", "clip_vitl14.parquet"),
            "clip_top": ("top_", "clip_vitb32_top.parquet"), "clip_bot": ("bot_", "clip_vitb32_bot.parquet")}.get(
        MODEL_KIND, ("img_", "clip_vitb32.parquet"))


def run_new(ids_arg, out, dry_run, text=False):
    """E19: incremental embedding for new or re-shot photos (or new / edited descriptions with text=True).
    Embeds every article in articles.parquet that has a photo (text: any article) but no row in the embedding file,
    plus the articles listed in --ids (re-shot photo / edited text: their rows are replaced). Writes old + new rows to
    `out` (default: the embedding file itself, replaced atomically)."""
    import pyarrow.parquet as pq
    src = os.path.join(CACHE, "clip_text_vitb32.parquet" if text else _image_file()[1])
    out = out or src
    have = pq.read_table(src, columns=["article_id"])["article_id"].to_numpy() if os.path.exists(src) else np.array([])
    arts = pd.read_parquet(os.path.join(CACHE, "articles.parquet"), columns=["article_id", "prod_name", "detail_desc"])
    cand = arts["article_id"].values if text else arts["article_id"].values[[os.path.exists(img_path(x))
                                                                              for x in arts["article_id"].values]]
    new = np.setdiff1d(cand, have)
    redo = np.array([int(x) for x in ids_arg.split(",")], dtype=np.int64) if ids_arg else np.array([], np.int64)
    todo = np.union1d(new, redo).astype(np.int64)
    print(f"{os.path.basename(src)}: {len(have)} rows; {len(new)} new articles, {len(redo)} to refresh -> "
          f"{len(todo)} to embed{' (dry run)' if dry_run else ''}", flush=True)
    if dry_run or len(todo) == 0:
        return
    t0 = time.time()
    with torch.no_grad():
        if text:
            model, _, tok, dev = load_model()
            a = arts.set_index("article_id").reindex(todo)
            docs = (a["prod_name"].fillna("") + ". " + a["detail_desc"].fillna("")).str.strip().tolist()
            E = []
            for i in range(0, len(docs), 256):
                e = model.encode_text(tok(docs[i:i + 256]).to(dev)).float()
                E.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float16))
            E, ok, col = np.concatenate(E), np.ones(len(todo), bool), "t"
        else:
            model, pre, _, dev = load_model()
            ds = Images(todo, pre)
            E, ok = [], []
            for i in range(0, len(todo), BATCH):
                xs = [ds[j] for j in range(i, min(i + BATCH, len(todo)))]
                x = torch.stack([v[0] for v in xs])
                e = model.encode_image(x.to(dev))
                E.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy().astype(np.float16))
                ok += [v[1] for v in xs]
            E, ok, col = np.concatenate(E), np.array(ok, bool), "e"
    add = pd.DataFrame(E[ok], columns=[f"{col}{j}" for j in range(E.shape[1])])
    add.insert(0, "article_id", todo[ok].astype(np.int32))
    old = pd.read_parquet(src) if os.path.exists(src) else add.iloc[:0]
    both = old[old["article_id"].isin(add["article_id"])].set_index("article_id")
    if len(both):   # drift check: a refreshed, unchanged photo should give cosine ~1.000 with its stored row
        a_ = add.set_index("article_id").loc[both.index].values.astype(np.float32)
        cos = (a_ * both.values.astype(np.float32)).sum(1)
        print(f"refreshed {len(both)} existing rows: cosine to the stored embedding min {cos.min():.4f}, "
              f"median {np.median(cos):.4f} (below ~0.99 = the photo or the pipeline changed)", flush=True)
    old = old[~old["article_id"].isin(add["article_id"])]
    df = pd.concat([old, add], ignore_index=True).sort_values("article_id").reset_index(drop=True)
    tmp = out + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    print(f"embedded {int(ok.sum())} ({int((~ok).sum())} unreadable) in {time.time() - t0:.1f}s -> {out}: {len(df)} rows; "
          f"rss_peak {rss_gb():.2f} GB", flush=True)


def finish():
    if MODEL_KIND == "resnet50":
        return finish_r50()
    tag, outf = _image_file()
    fs = sorted(f for f in os.listdir(PARTS) if f.startswith(tag))
    parts = [np.load(os.path.join(PARTS, f)) for f in fs]
    ids = np.concatenate([p["ids"] for p in parts]).astype(np.int32)
    E = np.concatenate([p["emb"] for p in parts])
    df = pd.DataFrame(E, columns=[f"e{j}" for j in range(E.shape[1])])
    df.insert(0, "article_id", ids)
    df.to_parquet(os.path.join(CACHE, outf), index=False)
    n = np.linalg.norm(E.astype(np.float32), axis=1)
    print(f"image parquet: {len(df)} articles from {len(fs)} chunks; norm {n.min():.3f}..{n.max():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["image", "text", "finish", "new", "newtext"])
    ap.add_argument("--budget", type=float, default=540)
    ap.add_argument("--model", default="clip", choices=["clip", "resnet50", "clip_b16", "clip_l14", "clip_top",
                                                       "clip_bot"])
    ap.add_argument("--ids", default="", help="new/newtext: comma-separated article ids to re-embed (re-shot photo, "
                                              "edited description)")
    ap.add_argument("--out", default="", help="new/newtext: write here instead of replacing the embedding file")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    MODEL_KIND = a.model
    if a.what == "image":
        sys.exit(0 if run_images(a.budget) else 2)
    elif a.what in ("new", "newtext"):
        run_new(a.ids, a.out, a.dry_run, text=a.what == "newtext")
    elif a.what == "text":
        run_text()
    else:
        finish()
