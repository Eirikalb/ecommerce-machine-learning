"""E15: how much does the image score move when the same products are photographed in another style?

A multi-brand retailer mixes brands that shoot differently (white or coloured backgrounds, tighter or looser framing),
while the image model only ever saw H&M's light-grey packshots. In H&M's data, pure-white backgrounds mark old stock
(E14), so a model could learn "white background = poor seller". This script re-photographs a window's launches
synthetically and re-scores them:

  orig      the photo as stored (sanity: must reproduce the stored ViT-L-14 embedding)
  flip      mirrored (sanity: the score should not move)
  white_bg  background pixels (close to the photo's border colour) set to pure white
  beige_bg  background set to a warm beige (235, 222, 205)
  dark_bg   background set to dark grey (55, 55, 55)
  zoom_in   centre 75% crop (garment edges cut, like a tighter close-up framing)
  zoom_out  photo pasted on a 1.4x larger canvas of its own background colour (garment smaller in frame)

Image score = ridge (alpha 10) on the stored L-14 embedding, trained on every launch whose 8-week outcome was complete
before the window (from Nov 2018, old stock included, as in the production model), target log1p(units weeks 2-8)
minus the department mean. Reported per style: mean score shift (in SD of the original score), rank stability vs the
original (within-department Spearman), accuracy (within-department Spearman with actual units), and a mixed-assortment
test: a random half of the launches is shown in the new style (as if from another brand) and we count how much of the
department's predicted top 25% it gets vs its share when everything is shot the H&M way (20 random halves).

Usage: python style_robust.py embed --window 2019-10-01 [--budget 500]
       python style_robust.py report --window 2019-10-01 [--window ...] [--log-file path]
"""
import argparse
import os
import resource
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/hm")
OUT = os.path.join(HERE, ".style_cache")
STYLES = ["orig", "flip", "white_bg", "beige_bg", "dark_bg", "zoom_in", "zoom_out",
          "warm", "cool", "lowres"]   # E22: colour temperature +-12% red/blue, 56 px resolution
ALL_STYLES = STYLES
BG = {"white_bg": (255, 255, 255), "beige_bg": (235, 222, 205), "dark_bg": (55, 55, 55)}
# training-time augmentation palette (E15b), deliberately different from the three test backgrounds above
PAL = [(200, 220, 240), (240, 200, 210), (200, 235, 215), (150, 150, 150), (120, 90, 70), (30, 60, 110)]
for _k, _c in enumerate(PAL):
    BG[f"pal{_k}"] = _c
TRAIN_CHUNK = 4096
BATCH = 64


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def img_path(aid):
    s = f"{int(aid):010d}"
    return os.path.join(CACHE, "images", s[:3], s + ".jpg")


def restyle(im, style):
    """PIL RGB image -> restyled PIL image (before the white-padded square used for every stored embedding)."""
    from PIL import Image, ImageOps
    a = np.asarray(im, dtype=np.float32) / 255.0
    border = np.concatenate([a[:3].reshape(-1, 3), a[-3:].reshape(-1, 3), a[:, :3].reshape(-1, 3), a[:, -3:].reshape(-1, 3)])
    bgc = np.median(border, 0)
    if style == "orig":
        return im, (255, 255, 255)
    if style == "flip":
        return ImageOps.mirror(im), (255, 255, 255)
    if style in BG:
        bg = np.sqrt(((a - bgc) ** 2).sum(2)) < 0.08
        b = a.copy()
        b[bg] = np.array(BG[style], np.float32) / 255.0
        return Image.fromarray((b * 255).round().astype(np.uint8)), BG[style]
    if style in ("warm", "cool"):          # E22: colour-temperature shift of the whole photo
        f = np.array([1.12, 1.0, 0.88] if style == "warm" else [0.88, 1.0, 1.12], np.float32)
        return Image.fromarray((np.clip(a * f, 0, 1) * 255).round().astype(np.uint8)), (255, 255, 255)
    w, h = im.size
    if style == "lowres":                  # E22: a low-resolution upload, 56 px on the long side, scaled back up
        s = 56 / max(w, h)
        return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR), \
            (255, 255, 255)
    if style == "zoom_in":
        dx, dy = int(w * 0.125), int(h * 0.125)
        return im.crop((dx, dy, w - dx, h - dy)), (255, 255, 255)
    if style == "zoom_out":
        col = tuple(int(round(c * 255)) for c in bgc)
        W, H = int(w * 1.4), int(h * 1.4)
        c = Image.new("RGB", (W, H), col)
        c.paste(im, ((W - w) // 2, (H - h) // 2))
        return c, (255, 255, 255)
    raise ValueError(style)


class Styled:
    def __init__(self, ids, pre, style):
        self.ids, self.pre, self.style = ids, pre, style

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        try:
            im = Image.open(img_path(self.ids[i]))
            im.draft("RGB", (448, 448))
            im = im.convert("RGB")
            style = f"pal{int(self.ids[i]) % len(PAL)}" if self.style == "augpal" else self.style
            im, pad = restyle(im, style)
            w, h = im.size
            s = max(w, h)
            sq = Image.new("RGB", (s, s), pad)
            sq.paste(im, ((s - w) // 2, (s - h) // 2))
            return self.pre(sq), 1
        except Exception:                                   # noqa: BLE001
            return torch.zeros(3, 224, 224), 0


def frame():
    f = pd.read_parquet(os.path.join(CACHE, "content_frame.parquet"))
    px = pd.read_parquet(os.path.join(CACHE, "photo_pix.parquet"), columns=["article_id", "px_bg_r", "px_bg_g", "px_bg_b"])
    f = f.merge(px, on="article_id", how="left")
    f["has_img"] = f["px_bg_r"].notna()
    f["white_bg"] = (f[["px_bg_r", "px_bg_g", "px_bg_b"]].min(axis=1) >= 0.97) & f["has_img"]
    f["y"] = np.log1p(f["units"])
    return f


def test_ids(f, lo):
    lo_t = pd.Timestamp(lo)
    m = (f["launch"] >= lo_t) & (f["launch"] < lo_t + pd.DateOffset(months=2)) & f["has_img"] & ~f["white_bg"]
    return np.sort(f.loc[m, "article_id"].values.astype(np.int64))


def embed(lo, budget):
    import torch
    sys.path.insert(0, HERE)
    import clip_embed as ce
    os.makedirs(OUT, exist_ok=True)
    ids = test_ids(frame(), lo)
    todo = [s for s in STYLES if not os.path.exists(os.path.join(OUT, f"{lo}_{s}.npz"))]
    print(f"window {lo}: {len(ids)} launches with a photo; styles to do {todo}", flush=True)
    if not todo:
        return
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(3)
    vis, pre, _, dev = ce.load_l14(dev)
    t0 = time.time()
    for s in todo:
        dl = torch.utils.data.DataLoader(Styled(ids, pre, s), batch_size=BATCH, num_workers=3,
                                         multiprocessing_context="spawn")
        E, OK, ts = [], [], time.time()
        with torch.no_grad():
            for x, ok in dl:
                e = vis.encode_image(x.to(dev))
                e = e / e.norm(dim=-1, keepdim=True)
                E.append(e.float().cpu().numpy().astype(np.float16))
                OK.append(ok.numpy())
        E, OK = np.concatenate(E), np.concatenate(OK).astype(bool)
        np.savez(os.path.join(OUT, f"{lo}_{s}.npz"), ids=ids[OK], emb=E[OK])
        print(f"  {s}: {OK.sum()} photos, {len(ids) / (time.time() - ts):.0f} img/s, rss_peak {rss():.2f} GB, "
              f"elapsed {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > budget and s != todo[-1]:
            print("BUDGET stop; run again to resume", flush=True)
            os._exit(2)


def train_ids(f, lo):
    m = (f["launch"] < pd.Timestamp(lo) - pd.Timedelta(days=56)) & f["has_img"]
    return np.sort(f.loc[m, "article_id"].values.astype(np.int64))


def embed_aug(lo, budget):
    """E15b: the window's training launches with a random palette background (colour = article_id mod 6)."""
    import torch
    sys.path.insert(0, HERE)
    import clip_embed as ce
    os.makedirs(OUT, exist_ok=True)
    ids = train_ids(frame(), lo)
    todo = [c for c in range(0, len(ids), TRAIN_CHUNK)
            if not os.path.exists(os.path.join(OUT, f"{lo}_train_augpal_{c // TRAIN_CHUNK:03d}.npz"))]
    print(f"window {lo}: {len(ids)} training launches; {len(todo)} chunks to do", flush=True)
    if not todo:
        return
    torch.set_num_threads(3)
    vis, pre, _, dev = ce.load_l14("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    for c in todo:
        cid = ids[c:c + TRAIN_CHUNK]
        dl = torch.utils.data.DataLoader(Styled(cid, pre, "augpal"), batch_size=BATCH, num_workers=3,
                                         multiprocessing_context="spawn")
        E, OK = [], []
        with torch.no_grad():
            for x, ok in dl:
                e = vis.encode_image(x.to(dev))
                E.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy().astype(np.float16))
                OK.append(ok.numpy())
        E, OK = np.concatenate(E), np.concatenate(OK).astype(bool)
        np.savez(os.path.join(OUT, f"{lo}_train_augpal_{c // TRAIN_CHUNK:03d}.npz"), ids=cid[OK], emb=E[OK])
        print(f"  chunk {c // TRAIN_CHUNK}: {OK.sum()} photos, elapsed {time.time() - t0:.0f}s, rss_peak {rss():.2f} GB",
              flush=True)
        if time.time() - t0 > budget and c != todo[-1]:
            print("BUDGET stop; run again to resume", flush=True)
            os._exit(2)


def load_aug(lo):
    fs = sorted(x for x in os.listdir(OUT) if x.startswith(f"{lo}_train_augpal_"))
    if not fs:
        return None, None
    z = [np.load(os.path.join(OUT, x)) for x in fs]
    return np.concatenate([p["ids"] for p in z]), np.concatenate([p["emb"] for p in z]).astype(np.float32)


def load_l14(ids):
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


def wspear(a, b, g):
    d = pd.DataFrame({"a": a, "b": b, "g": g})
    r = d.groupby("g").apply(lambda x: x["a"].rank().corr(x["b"].rank()) if len(x) >= 10 else np.nan)
    w = d.groupby("g").size()
    r = r.dropna()
    return float((r * w[r.index]).sum() / w[r.index].sum())


def load_txt(ids):
    import pyarrow.parquet as pq
    tab = pq.read_table(os.path.join(CACHE, "clip_text_vitb32.parquet"))
    aid = tab.column("article_id").to_numpy()
    pos = pd.Series(np.arange(len(aid)), index=aid).reindex(ids).values
    ok = np.isfinite(pos)
    T = np.zeros((len(ids), 512), np.float32)
    p = pos[ok].astype(int)
    for j in range(512):
        T[ok, j] = tab.column(f"t{j}").to_numpy()[p]
    return T


def mlp_scores(Etr, Ttr, ytr, dtr, Ete_list, Tte, dte, nd, use_txt, seed=0):
    """production-like probe (E10n settings, one bag): [image (+ CLIP text)] standardised + 16-d dept embedding."""
    sys.path.insert(0, HERE)
    import probe_embed as pe
    a = argparse.Namespace(dev="mps", demb=16, onehot=True, indrop=0.0, hidden=256, drop=0.3, lr=1e-3, wd=1e-4,
                           loss="mse", epochs=60, patience=4)
    Xtr = np.hstack([Etr, Ttr]) if use_txt else Etr
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xte = np.vstack([np.hstack([E, Tte]) if use_txt else E for E in Ete_list])
    p, ep, _ = pe.fit_mlp(((Xtr - m) / s).astype(np.float32), ytr, dtr, ((Xte - m) / s).astype(np.float32),
                          np.tile(dte, len(Ete_list)), nd, a, seed=seed)
    n = len(dte)
    return [p[k * n:(k + 1) * n] for k in range(len(Ete_list))], ep


def report(windows, say):
    f = frame()
    rng = np.random.default_rng(0)
    rows = []
    for lo in windows:
        STYLES = [s for s in ALL_STYLES if os.path.exists(os.path.join(OUT, f"{lo}_{s}.npz"))]   # embedded styles
        lo_t = pd.Timestamp(lo)
        tr = f[(f["launch"] < lo_t - pd.Timedelta(days=56)) & f["has_img"]]
        E, ok = load_l14(tr["article_id"].values)
        tr, E = tr[ok], E[ok]
        yt = (tr["y"] - tr.groupby("department_no")["y"].transform("mean")).values
        mu = E.mean(0)
        X = (E - mu).astype(np.float64)
        XtX, Xty = X.T @ X, X.T @ (yt - yt.mean())
        del X
        wb = tr["white_bg"].values
        say(f"\nwindow {lo}: scorers trained on {len(tr)} launches ({int(wb.sum())} with a pure-white background, "
            f"median units {tr.loc[wb, 'units'].median():.0f} vs {tr.loc[~wb, 'units'].median():.0f})")
        z = np.load(os.path.join(OUT, f"{lo}_orig.npz"))
        ids = z["ids"]
        te = f.set_index("article_id").loc[ids]
        stored, okc = load_l14(ids)
        cos = (stored[okc] * z["emb"][okc].astype(np.float32)).sum(1)
        say(f"  {len(ids)} test launches; re-embedded 'orig' vs stored embedding cosine: median {np.median(cos):.4f}, "
            f"min {cos.min():.4f}")
        EMB = {}
        for s in STYLES:
            zz = np.load(os.path.join(OUT, f"{lo}_{s}.npz"))
            assert (zz["ids"] == ids).all(), s
            EMB[s] = zz["emb"].astype(np.float32)
        dep = te["department_no"].values
        y = te["units"].values
        # scorers
        SC = {}
        # (an alpha sweep 10/100/1000/10000 was run first: more shrinkage loses accuracy and does not fix the shifts)
        w = np.linalg.solve(XtX + 10 * np.eye(768), Xty)
        SC["ridge a10"] = {s: (EMB[s].astype(np.float64) - mu) @ w for s in STYLES}
        codes_, uniq = pd.factorize(np.concatenate([tr["department_no"].values, dep]))
        dtr, dte = codes_[:len(tr)], codes_[len(tr):]
        Ttr, Tte = load_txt(tr["article_id"].values), load_txt(ids)
        Ete = [EMB[s] for s in STYLES]
        y32 = yt.astype(np.float32)
        for use_txt, name in ((False, "mlp image"), (True, "mlp image+text")):
            out, ep = mlp_scores(E, Ttr, y32, dtr, Ete, Tte, dte, len(uniq), use_txt)
            SC[name] = dict(zip(STYLES, out))
            say(f"  {name}: trained {ep} epochs")
        # E15b remedies: (1) drop the old-stock white-background launches from training; (2) train on each photo
        # twice, as shot and with a random palette background (colours unlike the test backgrounds)
        out, ep = mlp_scores(E[~wb], None, y32[~wb], dtr[~wb], Ete, None, dte, len(uniq), False)
        SC["mlp image, no white-bg train"] = dict(zip(STYLES, out))
        out, ep = mlp_scores(E, None, y32, dtr, Ete, None, dte, len(uniq), False, seed=1)
        SC["mlp image (seed 1)"] = dict(zip(STYLES, out))
        out, ep = mlp_scores(E[~wb], None, y32[~wb], dtr[~wb], Ete, None, dte, len(uniq), False, seed=1)
        SC["mlp image, no white-bg train (seed 1)"] = dict(zip(STYLES, out))
        out, ep = mlp_scores(E[~wb], Ttr[~wb], y32[~wb], dtr[~wb], Ete, Tte, dte, len(uniq), True)
        SC["mlp image+text, no white-bg train"] = dict(zip(STYLES, out))
        aid_aug, E_aug = load_aug(lo)
        if aid_aug is not None:
            pos = pd.Series(np.arange(len(aid_aug)), index=aid_aug).reindex(tr["article_id"].values).values
            ha = np.isfinite(pos)
            Ea = E_aug[pos[ha].astype(int)]
            say(f"  augmentation: {int(ha.sum())} of {len(tr)} training photos re-shot on palette backgrounds")
            out, ep = mlp_scores(np.vstack([E, Ea]), None, np.concatenate([y32, y32[ha]]),
                                 np.concatenate([dtr, dtr[ha]]), Ete, None, dte, len(uniq), False)
            SC["mlp image +bg augmentation"] = dict(zip(STYLES, out))
            say(f"  mlp image +bg augmentation: trained {ep} epochs")
            keep_tr = ~wb
            keep_a = keep_tr[ha]
            out, ep = mlp_scores(np.vstack([E[keep_tr], Ea[keep_a]]), None,
                                 np.concatenate([y32[keep_tr], y32[ha][keep_a]]),
                                 np.concatenate([dtr[keep_tr], dtr[ha][keep_a]]), Ete, None, dte, len(uniq), False)
            SC["mlp image, no white-bg +bg augmentation"] = dict(zip(STYLES, out))
        del E, Ttr
        n_dep = pd.Series(dep).map(pd.Series(dep).value_counts()).values
        keep = n_dep >= 20
        dk, yk = dep[keep], y[keep]

        def zwithin(v, g):
            s_ = pd.Series(v)
            return ((s_ - s_.groupby(g).transform("mean")) / (s_.groupby(g).transform("std") + 1e-9)).values
        say("  shift = mean score change in SD of the original score; stab = within-dept Spearman with the original; "
            "acc = within-dept Spearman with units; top25 = share of the dept's predicted top 25% won by a random "
            "restyled half (fair 50%); mixed acc = accuracy of that mixed ranking, raw | z-scored within style x dept "
            "(all-original acc in the orig row)")
        for name, S in SC.items():
            s0 = S["orig"]
            sd = s0.std()
            say(f"  {name}:")
            for s in STYLES:
                st = S[s]
                shift = (st.mean() - s0.mean()) / sd
                stab = wspear(st[keep], s0[keep], dk)
                acc = wspear(st[keep], yk, dk)
                shares, macc, macz = [], [], []
                for _ in range(20):
                    half = rng.random(keep.sum()) < 0.5
                    mix = np.where(half, st[keep], s0[keep])
                    d = pd.DataFrame({"m": mix, "dep": dk, "half": half})
                    top = d.groupby("dep")["m"].rank(pct=True, ascending=False) <= 0.25
                    shares.append(d.loc[top, "half"].mean())
                    macc.append(wspear(mix, yk, dk))
                    mz = np.where(half, zwithin(st[keep], dk), zwithin(s0[keep], dk))
                    macz.append(wspear(mz, yk, dk))
                sh, ma, mz_ = np.mean(shares), np.mean(macc), np.mean(macz)
                say(f"    {s:<9} shift {shift:+6.2f}  stab {stab:.3f}  acc {acc:.3f}  top25 {sh:5.1%}  "
                    f"mixed acc {ma:.3f} | {mz_:.3f}")
                rows.append((lo, name, s, shift, stab, acc, sh, ma, mz_))
    R = pd.DataFrame(rows, columns=["window", "scorer", "style", "shift_sd", "rank_stab", "accuracy",
                                    "top25_share_half", "mixed_acc", "mixed_acc_z"])
    R.to_csv(os.path.join(HERE, f"style_robust_{'_'.join(windows)}.csv"), index=False)
    say("\nmean over windows:\n" + R.groupby(["scorer", "style"], sort=False)[
        ["shift_sd", "rank_stab", "accuracy", "top25_share_half", "mixed_acc", "mixed_acc_z"]].mean().round(3).to_string())
    say(f"rss_peak {rss():.2f} GB")


# ---------------------------------------------------------------------------------------------- E22: full model
E22 = os.path.join(CACHE, "e22")
MIXED_CHILD = r'''
import os, sys, json, runpy
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np, pandas as pd
import early_prepare as ep, rolling_eval as rv
ep.load_split = rv.make_window_loader(ep, LO, HI)
cap = {}
ep.report = lambda p: cap.update(p)
g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__",
                   init_globals={"_OVERRIDE": OVR})
st = ep._STATE
y, ids, grp, sc = st["y_test"], st["test_ids"], st["groups"], st["scored"]
half = np.isin(np.asarray(ids), np.load(HALF))
out = {}
for W in (0, 1, 2):
    p = np.asarray(ep._as_pred(cap[W], ids), dtype=float)
    r = ep._evaluate_wg(p[sc], y[sc], grp[sc])
    out[f"w{W}_uc"], out[f"w{W}_wc"] = r["units_captured"], r["winners_caught"]
    d = pd.DataFrame({"p": p[sc], "y": np.asarray(y)[sc], "g": np.asarray(grp)[sc], "h": half[sc]})
    ph = th = n = 0
    for _, x in d.groupby("g"):
        k = max(1, int(len(x) * 0.1))
        ph += x.sort_values("p", ascending=False, kind="stable")["h"].values[:k].sum()
        th += x.sort_values("y", ascending=False, kind="stable")["h"].values[:k].sum()
        n += k
    out[f"w{W}_half_picks"], out[f"w{W}_half_winners"] = ph / n, th / n
out["half_share"] = float(half[sc].mean())
F = g["IMGF"].reindex(np.asarray(ids))
np.savez(NPZ, ids=np.asarray(ids), half=half, scored=np.asarray(sc),
         img_mlp=F["img_mlp"].values if "img_mlp" in F else np.full(len(F), np.nan),
         img_score=F["img_score"].values, y=np.asarray(y, dtype=float), grp=np.asarray(grp).astype(str),
         **{f"p{W}": np.asarray(ep._as_pred(cap[W], ids), dtype=float) for W in (0, 1, 2)})
print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
'''


E24 = os.path.join(CACHE, "e24")


def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def embed_ids(ids, style):
    """ViT-L/14 embeddings of the given articles' photos after `style` (style_robust restyle), in memory."""
    import torch
    sys.path.insert(0, HERE)
    import clip_embed as ce
    torch.set_num_threads(3)
    vis, pre, _, dev = ce.load_l14("mps" if torch.backends.mps.is_available() else "cpu")
    dl = torch.utils.data.DataLoader(Styled(ids, pre, style), batch_size=BATCH, num_workers=3,
                                     multiprocessing_context="spawn")
    E, OK = [], []
    with torch.no_grad():
        for x, ok in dl:
            e = vis.encode_image(x.to(dev))
            E.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy())
            OK.append(ok.numpy())
    return np.concatenate(E), np.concatenate(OK).astype(bool)


def style_dirs(lo, n=2000, styles=("warm", "cool", "lowres"), budget=480):
    """E24b: photo-style directions from TRAINING launches only: the palette-background pairs (embed_aug) plus `styles`
    on a random sample of n training photos. Test backgrounds (white / beige / dark) are colours never used here.
    SVD of the paired differences -> ~/.cache/hm/e24/dirs_<lo>.npz (Vt rows = directions, s = singular values)."""
    import time
    os.makedirs(E24, exist_ok=True)
    ids = np.random.default_rng(1).choice(train_ids(frame(), lo), n, replace=False)
    t0 = time.time()
    for s in styles:
        p = os.path.join(E24, f"train_{lo}_{s}.npz")
        if os.path.exists(p):
            continue
        if time.time() - t0 > budget:
            print("BUDGET stop; run again to resume", flush=True)
            return
        E, ok = embed_ids(ids, s)
        np.savez(p, ids=ids[ok], emb=E[ok].astype(np.float16))
        print(f"  {s}: {ok.sum()} training photos ({time.time() - t0:.0f}s)", flush=True)
    D = []
    aid_aug, E_aug = load_aug(lo)
    E0, ok0 = load_l14(aid_aug)
    D.append((E_aug - E0)[ok0])
    for s in styles:
        z = np.load(os.path.join(E24, f"train_{lo}_{s}.npz"))
        e0, ok = load_l14(z["ids"])
        D.append((z["emb"].astype(np.float32) - e0)[ok])
    D = np.concatenate(D)
    _, sv, Vt = np.linalg.svd(D.astype(np.float64), full_matrices=False)
    np.savez(os.path.join(E24, f"dirs_{lo}.npz"), Vt=Vt[:64].astype(np.float32), s=sv[:64])
    print(f"style directions from {len(D)} training pairs: share of difference energy in the top 4 / 8 / 16 / 32 "
          f"directions {(sv[:4] ** 2).sum() / (sv ** 2).sum():.2f} / {(sv[:8] ** 2).sum() / (sv ** 2).sum():.2f} / "
          f"{(sv[:16] ** 2).sum() / (sv ** 2).sum():.2f} / {(sv[:32] ** 2).sum() / (sv ** 2).sum():.2f}", flush=True)


def projfile(lo, m):
    """E24b: the whole catalogue's ViT-L/14 embeddings projected off the top m style directions -> e24/l14_proj<m>.parquet
    (for a 7-window score with IMG_FILE = "e24/l14_proj<m>.parquet")."""
    import pyarrow.parquet as pq
    tab = pq.read_table(os.path.join(CACHE, "clip_vitl14.parquet"))
    aid = tab.column("article_id").to_numpy()
    E = np.empty((len(aid), 768), np.float32)
    for j in range(768):
        E[:, j] = tab.column(f"e{j}").to_numpy()
    del tab
    P = project(E, lo, m)
    df = pd.DataFrame(P.astype(np.float16), columns=[f"e{j}" for j in range(768)])
    df.insert(0, "article_id", aid.astype(np.int32))
    out = os.path.join(E24, f"l14_proj{m}.parquet")
    df.to_parquet(out, index=False)
    print(f"{out}: {len(df)} rows; mean |change| per vector {np.linalg.norm(P - E, axis=1).mean():.3f}", flush=True)


def project(E, lo, m):
    U = np.load(os.path.join(E24, f"dirs_{lo}.npz"))["Vt"][:m].astype(np.float64)
    return _unit(E - (E @ U.T) @ U).astype(np.float32)


def build_mixed(lo, style, frac=0.5, fix=None):
    """embedding file for one window where a random half of the test launches with a photo is restyled.
    fix (E24): None; "align" = shift the restyled half ("new brand") so its mean equals the mean of the house's own
    launches of the same window, then renormalise (a retailer knows which photos belong to which brand; no labels
    used); "align100" = the same with the brand mean estimated from 100 of its photos; "proj<m>" = project every
    embedding (training, house and brand) off the top m style directions of style_dirs()."""
    os.makedirs(E22, exist_ok=True)
    hi = pd.Timestamp(lo) + pd.DateOffset(months=2)
    f = frame()
    keep = f.loc[f["launch"] < hi, "article_id"].values.astype(np.int64)   # every train / test launch of the window
    E, ok = load_l14(keep)
    keep, E = keep[ok], E[ok]
    z = np.load(os.path.join(OUT, f"{lo}_{style}.npz"))
    hp = os.path.join(E22, f"half_{lo}.npy")
    if not os.path.exists(hp):
        ids0 = np.load(os.path.join(OUT, f"{lo}_orig.npz"))["ids"]
        np.save(hp, ids0[np.random.default_rng(0).random(len(ids0)) < frac])
    half = np.load(hp)
    zi = pd.Series(np.arange(len(z["ids"])), index=z["ids"])
    sel = np.isin(keep, half)
    Eb = z["emb"][zi.reindex(keep[sel]).values.astype(int)].astype(np.float32)
    if fix in ("align", "align100"):
        house = np.isin(keep, z["ids"]) & ~sel                  # the house's own launches of this window
        src = Eb if fix == "align" else Eb[np.random.default_rng(2).choice(len(Eb), 100, replace=False)]
        Eb = _unit(Eb - src.mean(0) + E[house].mean(0))
    if fix in ("alignskew", "aligndept"):
        # the brand offset estimated from a skewed sample: 200 of the brand's photos, all Ladieswear. "alignskew"
        # compares their mean with all house photos (absorbs the product-mix difference); "aligndept" compares
        # department by department (brand mean - house mean in the same department, weighted by brand photos)
        house = np.isin(keep, z["ids"]) & ~sel
        meta = f.set_index("article_id").reindex(keep)
        dep, ig = meta["department_no"].values, meta["index_group_no"].values
        bidx = np.where(sel)[0]
        cand = np.where(ig[bidx] == 1)[0]
        samp = np.random.default_rng(3).choice(cand, min(200, len(cand)), replace=False)
        if fix == "alignskew":
            off = Eb[samp].mean(0) - E[house].mean(0)
        else:
            off, wsum = np.zeros(768), 0
            bdep = dep[bidx][samp]
            for d in np.unique(bdep):
                hm = house & (dep == d)
                if hm.sum() < 5:
                    continue
                k = (bdep == d).sum()
                off += k * (Eb[samp][bdep == d].mean(0) - E[hm].mean(0))
                wsum += k
            off /= max(wsum, 1)
        Eb = _unit(Eb - off)
    E[sel] = Eb
    if fix and fix.startswith("proj"):
        E = project(E, lo, int(fix[4:]))
    df = pd.DataFrame(E.astype(np.float16), columns=[f"e{j}" for j in range(768)])
    df.insert(0, "article_id", keep.astype(np.int32))
    rel = f"e22/l14_{lo}_{style}{'_' + fix if fix else ''}.parquet"
    df.to_parquet(os.path.join(CACHE, rel), index=False)
    return rel, hp, int(sel.sum())


def mixed(lo, styles, budget, drop_white=False, no_pca=False, fix=None, no_mlp=False):
    import json
    import subprocess
    import time
    hi = str((pd.Timestamp(lo) + pd.DateOffset(months=2)).date())
    t0 = time.time()
    tag = (("_dw" if drop_white else "") + ("np" if no_pca else "") + (f"_{fix}" if fix else "")
           + ("_nomlp" if no_mlp else ""))
    for s in styles:
        jp = os.path.join(OUT, f"mixed_{lo}_{s}{tag}.json")
        if os.path.exists(jp):
            continue
        if time.time() - t0 > budget:
            print("BUDGET stop; run again to resume", flush=True)
            return
        rel, hp, n = build_mixed(lo, s, fix=fix)
        ovr = {"IMG_FILE": rel, "PROBE_DROP_WHITE": drop_white}
        if no_pca:
            ovr.update({"E10": {"pca": 0}, "E10_W0": {"pca": 0}})
        if no_mlp:   # E34: the frozen ship default (photos as ridge + PCA 8, no photo + text network)
            ovr["MLP"] = {"on": False}
        code =(f"HERE = {HERE!r}\nLO = {lo!r}\nHI = {hi!r}\nOVR = {ovr!r}\nHALF = {hp!r}\n"
                f"NPZ = {os.path.join(OUT, f'mixed_{lo}_{s}{tag}.npz')!r}\n" + MIXED_CHILD)
        ts = time.time()
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=480)
        line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            print(f"FAILED {s}: {r.stderr[-1500:]}", flush=True)
            return
        res = json.loads(line[0][7:])
        res["n_restyled"] = n
        json.dump(res, open(jp, "w"))
        print(f"{s}: {n} restyled; W0 uc {res['w0_uc']:.4f} W1 {res['w1_uc']:.4f} W2 {res['w2_uc']:.4f}; restyled half "
              f"W0 picks {res['w0_half_picks']:.1%} / W1 {res['w1_half_picks']:.1%} (true winners "
              f"{res['w0_half_winners']:.1%})  ({time.time() - ts:.0f}s)", flush=True)


def mixed_report(lo, say, drop_white=False, no_pca=False, fix=None, no_mlp=False):
    import json
    tag = (("_dw" if drop_white else "") + ("np" if no_pca else "") + (f"_{fix}" if fix else "")
           + ("_nomlp" if no_mlp else ""))
    if not os.path.exists(os.path.join(OUT, f"mixed_{lo}_orig{tag}.npz")):
        return []
    if no_mlp:
        say(f"\nE34: the frozen ship default (photos as ridge + PCA 8, no photo + text network)"
            + (f", with fix '{fix}':" if fix else ", no fix:"))
    elif fix:
        say(f"\nE24 fix '{fix}' (as shipped otherwise):")
    elif drop_white:
        say("\nSame, with PROBE_DROP_WHITE = True (the photo probes fitted without the old-stock white-background "
            "training photos; E15c)" + (" and without the 8 PCA dimensions of the photo:" if no_pca else ":"))
    else:
        say(f"E22: the full model (a30e8be) on window {lo}, with a random half of its launches with a photo re-photographed "
        f"(as if from a new brand); training launches keep their own photos. W0 = before launch, W1/W2 = after 1/2 days. "
        f"'Picks' = the restyled half's share of each department's predicted top 10% (its share of the true top 10% "
        f"is the fair value). Shift = mean change of the restyled half's photo network output (img_mlp) / ridge score "
        f"vs the 'orig' run, in SD of the orig run's test values.")
    base = np.load(os.path.join(OUT, f"mixed_{lo}_orig{tag}.npz"))

    def uc_sub(z, W, m):
        """department top 10% units captured within the launches in mask m (scored departments, >= 10 of them)."""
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
    say("\n| Photo change (restyled half) | photo network shift (SD) | ridge score shift (SD) | restyled half's share of "
        "the department picks, W0 / W1 / W2 (fair) | units captured inside the restyled half, W0 / W1 / W2 | "
        "units captured, whole window W0 / W1 / W2 |")
    say("|---|---|---|---|---|---|")
    rows = []
    for s in ALL_STYLES:
        jp = os.path.join(OUT, f"mixed_{lo}_{s}{tag}.json")
        if not os.path.exists(jp):
            continue
        r = json.load(open(jp))
        z = np.load(os.path.join(OUT, f"mixed_{lo}_{s}{tag}.npz"))
        h = z["half"]
        sh = {}
        for k in ("img_mlp", "img_score"):
            v0, v1 = base[k], z[k]
            m = h & np.isfinite(v0) & np.isfinite(v1)
            sh[k] = (v1[m].mean() - v0[m].mean()) / np.nanstd(v0)
        inside = [uc_sub(z, W, h) for W in (0, 1, 2)]
        say(f"| {s} | {sh['img_mlp']:+.2f} | {sh['img_score']:+.2f} | {r['w0_half_picks']:.1%} / {r['w1_half_picks']:.1%}"
            f" / {r['w2_half_picks']:.1%} ({r['w0_half_winners']:.1%}) | " + " / ".join(f"{x:.3f}" for x in inside)
            + f" | {r['w0_uc']:.3f} / {r['w1_uc']:.3f} / {r['w2_uc']:.3f} |")
        rows.append((s, r, sh, inside))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["embed", "embed_aug", "report", "mixed", "mixed_report", "style_dirs", "projfile"])
    ap.add_argument("--fix", default="", help="mixed (E24): align | align100 | proj<m>")
    ap.add_argument("--styles", default=",".join(ALL_STYLES))
    ap.add_argument("--drop-white", action="store_true", help="mixed: PROBE_DROP_WHITE = True in the model")
    ap.add_argument("--no-pca", action="store_true", help="mixed: without the 8 photo PCA dimensions")
    ap.add_argument("--no-mlp", action="store_true", help="mixed / mixed_report (E34): without the photo + text network")
    ap.add_argument("--window", action="append", default=[])
    ap.add_argument("--budget", type=float, default=500)
    ap.add_argument("--log-file", default="")
    a = ap.parse_args()
    out = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if out:
            out.write(s + "\n")
            out.flush()
    if a.what == "embed":
        embed(a.window[0], a.budget)
    elif a.what == "embed_aug":
        embed_aug(a.window[0], a.budget)
    elif a.what == "mixed":
        mixed(a.window[0], a.styles.split(","), a.budget, a.drop_white, a.no_pca, a.fix or None, a.no_mlp)
    elif a.what == "mixed_report" and a.no_mlp:
        mixed_report(a.window[0], say, no_mlp=True)
        mixed_report(a.window[0], say, fix="align", no_mlp=True)
    elif a.what == "mixed_report":
        mixed_report(a.window[0], say)
        mixed_report(a.window[0], say, drop_white=True)
        mixed_report(a.window[0], say, drop_white=True, no_pca=True)
        for fx in ("align", "align100", "alignskew", "aligndept", "proj4", "proj8", "proj16", "proj32"):
            mixed_report(a.window[0], say, fix=fx)
    elif a.what == "style_dirs":
        style_dirs(a.window[0], budget=a.budget)
    elif a.what == "projfile":
        projfile(a.window[0], int(a.fix[4:]) if a.fix.startswith("proj") else 8)
    else:
        report(a.window or ["2019-10-01"], say)
    os._exit(0)
