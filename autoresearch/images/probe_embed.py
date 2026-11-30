"""Fast probe of an image/text embedding and a fitting method, without the LightGBM models.

For each of the 7 rolling windows: fit on the window's train launches (embedding -> log1p(y) minus the department's
train mean, as img_score), predict its test launches, and score the probe alone on the scored test departments:
  corr  Pearson correlation of the prediction with the test department-relative log outcome
  uc    within-department units_captured of the prediction alone (top 10% by score in each department)
  wc    the same, winners caught
This is the out-of-time signal of the embedding feature by itself; the full model (eval_v2.py) decides merges.

Usage: python probe_embed.py prep                       (once: caches each window's ids / targets in .probe_cache/)
       python probe_embed.py run --emb clip_vitb32.parquet [--emb clip_text_vitb32.parquet] --method ridge [--alpha 10]
       python probe_embed.py run --emb ... --method mlp [--demb 16 --hidden 256 --drop 0.3 --wd 1e-4 --target resid]
Several --emb files are concatenated (each standardised). --windows 0 1 ... picks windows (default all 7).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PC = os.path.join(HERE, ".probe_cache")
CACHE = os.path.expanduser("~/.cache/hm")


def prep():
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    import early_prepare as ep
    import rolling_eval as rv
    os.makedirs(PC, exist_ok=True)
    for i, (lo, hi) in enumerate(rv.WINDOWS_):
        f = os.path.join(PC, f"w{i}.npz")
        if os.path.exists(f):
            continue
        t0 = time.time()
        s = rv.make_window_loader(ep, lo, hi)()
        st = ep._STATE
        dep = s.articles["department_no"]
        np.savez(f, tr_ids=s.train.index.values.astype(np.int64), tr_y=s.train["y"].values,
                 tr_dep=dep.reindex(s.train.index).values, tr_fd=s.train["first_day"].values,
                 te_ids=np.asarray(st["test_ids"]).astype(np.int64), te_y=np.asarray(st["y_test"], dtype=float),
                 te_dep=np.asarray(st["groups"]), scored=np.asarray(st["scored"]),
                 te_fd=s.test["first_day"].reindex(st["test_ids"]).values)
        print(f"window {i} {lo}..{hi}: {len(s.train)} train, {len(st['test_ids'])} test, {time.time() - t0:.0f}s",
              flush=True)
        del s


def load_emb(files, ids):
    import pyarrow.parquet as pq
    blocks, has = [], np.ones(len(ids), bool)
    for fn in files:
        t = pq.read_table(os.path.join(CACHE, fn)).to_pandas().set_index("article_id")
        h = np.isin(ids, t.index.values)
        E = np.nan_to_num(t.reindex(ids).to_numpy(np.float32))
        del t
        blocks.append(E)
        has &= h
    return blocks, has


def fit_ridge(Xtr, ytr, Xte, alpha):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=alpha).fit(Xtr, ytr).predict(Xte)


def fit_mlp(Xtr, ytr, dtr, Xte, dte, nd, a, seed=0, wtr=None):
    import torch
    torch.set_num_threads(3)
    dev = "mps" if a.dev == "mps" and torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    Xt = torch.tensor(Xtr, device=dev); Yt = torch.tensor(ytr.astype(np.float32), device=dev)
    Wt = None if wtr is None else torch.tensor(wtr.astype(np.float32), device=dev)
    Dt = torch.tensor(dtr, dtype=torch.long, device=dev)
    perm0 = rs.permutation(len(Xtr)); nv = len(Xtr) // 10
    va, ft = torch.tensor(perm0[:nv], device=dev), perm0[nv:]

    class OneHot(torch.nn.Module):
        def __init__(s, n):
            super().__init__()
            s.n = n

        def forward(s, d):
            return torch.nn.functional.one_hot(d, s.n).float()

    class Probe(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.emb = None
            if a.demb:   # one-hot @ weight: a dense matmul backward (an Embedding's scatter backward is not
                         # deterministic on MPS)
                s.emb = (torch.nn.Embedding(nd, a.demb) if not a.onehot else
                         torch.nn.Sequential(OneHot(nd), torch.nn.Linear(nd, a.demb, bias=False)))
            s.net = torch.nn.Sequential(torch.nn.Dropout(a.indrop), torch.nn.Linear(Xtr.shape[1] + a.demb, a.hidden),
                                        torch.nn.GELU(), torch.nn.Dropout(a.drop),
                                        torch.nn.Linear(a.hidden, a.hidden // 2), torch.nn.GELU(),
                                        torch.nn.Dropout(a.drop), torch.nn.Linear(a.hidden // 2, 1))

        def forward(s, x, d):
            if s.emb is not None:
                x = torch.cat([x, s.emb(d)], 1)
            return s.net(x).squeeze(1)

    net = Probe().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    best, state, bad, ep_ = np.inf, None, 0, 0
    if a.loss == "rank":
        # E11c: pairwise logistic loss within department, pairs weighted by the outcome gap; batches of 16
        # departments x 32 launches; early stopping on minus the size-weighted within-department correlation
        dft = dtr[ft]
        by_d = [ft[dft == d] for d in np.unique(dft) if (dft == d).sum() >= 2]
        sizes = np.array([len(g) for g in by_d], float)
        pd_ = sizes / sizes.sum()
        dva = dtr[perm0[:nv]]
        yva = ytr[perm0[:nv]]
    for ep_ in range(a.epochs):
        net.train()
        if a.loss == "rank":
            for _ in range(max(1, len(ft) // 512)):
                ds = rs.choice(len(by_d), size=min(16, len(by_d)), replace=False, p=pd_)
                b = np.concatenate([rs.choice(by_d[j], size=min(32, len(by_d[j])), replace=False) for j in ds])
                bt = torch.tensor(b, device=dev)
                s, yb, db = net(Xt[bt], Dt[bt]), Yt[bt], Dt[bt]
                m = (db[:, None] == db[None, :]) & (yb[:, None] > yb[None, :])
                w = (yb[:, None] - yb[None, :]).clamp(min=0) * m
                loss = (torch.nn.functional.softplus(-(s[:, None] - s[None, :])) * w).sum() / w.sum().clamp(min=1e-6)
                opt.zero_grad(); loss.backward(); opt.step()
        else:
            perm = torch.tensor(rs.permutation(ft), device=dev)
            for i in range(0, len(perm), 512):
                b = perm[i:i + 512]
                if Wt is None:
                    loss = torch.nn.functional.mse_loss(net(Xt[b], Dt[b]), Yt[b])
                else:   # E12c: weighted MSE, big sellers count more
                    loss = (Wt[b] * (net(Xt[b], Dt[b]) - Yt[b]) ** 2).sum() / Wt[b].sum()
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            if a.loss == "rank":
                sv = net(Xt[va], Dt[va]).float().cpu().numpy()
                cs, ws = 0.0, 0.0
                for d in np.unique(dva):
                    mm = dva == d
                    if mm.sum() >= 5 and np.std(yva[mm]) > 0 and np.std(sv[mm]) > 0:
                        cs += mm.sum() * np.corrcoef(sv[mm], yva[mm])[0, 1]; ws += mm.sum()
                vl = -cs / max(ws, 1)
            else:
                vl = torch.nn.functional.mse_loss(net(Xt[va], Dt[va]), Yt[va]).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        p = net(torch.tensor(Xte, device=dev), torch.tensor(dte, dtype=torch.long, device=dev)).float().cpu().numpy()
    return p, ep_ + 1, best


def fast_wg(y, p, groups):
    cn = cd = ca = nw = 0.0
    for g in np.unique(groups):
        ix = np.where(groups == g)[0]
        yy, pp = y[ix], p[ix]
        k = max(1, int(len(yy) * 0.10))
        tt = np.argsort(-yy, kind="stable")[:k]; pt = np.argsort(-pp, kind="stable")[:k]
        cn += yy[pt].sum(); cd += yy[tt].sum(); ca += len(np.intersect1d(tt, pt)); nw += k
    return cn / max(cd, 1.0), ca / nw


def run(a):
    rows = []
    for i in a.windows:
        z = np.load(os.path.join(PC, f"w{i}.npz"), allow_pickle=True)
        ids = np.concatenate([z["tr_ids"], z["te_ids"]])
        ntr = len(z["tr_ids"])
        blocks, has = load_emb(a.emb, ids)
        X = np.hstack([(B - B[:ntr][has[:ntr]].mean(0)) / (B[:ntr][has[:ntr]].std(0) + 1e-6) for B in blocks]) \
            if a.method == "mlp" else np.hstack(blocks)
        X = X.astype(np.float32)
        ly = np.log1p(z["tr_y"])
        dm = pd.Series(ly).groupby(z["tr_dep"]).mean()
        resid = ly - pd.Series(z["tr_dep"]).map(dm).values
        tgt = resid
        if a.target == "pct":
            tgt = (pd.Series(ly).groupby(z["tr_dep"]).rank(pct=True).values - 0.5) * np.sqrt(12)
        te_rel = np.log1p(z["te_y"]) - pd.Series(z["te_dep"]).map(dm).fillna(ly.mean()).values
        htr, hte = has[:ntr], has[ntr:]
        t0 = time.time()
        if a.method == "ridge":
            p = fit_ridge(X[:ntr][htr], tgt[htr], X[ntr:], a.alpha); info = ""
        else:
            alld = np.concatenate([z["tr_dep"], z["te_dep"]])
            codes, uniq = pd.factorize(alld)
            wts = None
            if a.weight > 0:   # E12c: weight = (units / dept mean units) ** weight, clipped to [0.1, 10]
                yy = z["tr_y"].astype(float)
                rel_u = yy / pd.Series(yy).groupby(z["tr_dep"]).transform("mean").clip(lower=1e-6).values
                wts = np.clip(rel_u, 0.1, 10) ** a.weight
                wts = wts[htr]
            p = 0
            for b in range(a.bags):
                pb, ne, bl = fit_mlp(X[:ntr][htr], tgt[htr], codes[:ntr][htr], X[ntr:], codes[ntr:], len(uniq), a, seed=b,
                                     wtr=wts)
                p = p + pb / a.bags
            info = f" epochs {ne} val {bl:.4f}"
        p = np.where(hte, p, np.nan)
        sc = z["scored"] & hte
        pp = np.nan_to_num(p, nan=np.nanmean(p))
        corr = np.corrcoef(pp[sc], te_rel[sc])[0, 1]
        uc, wc = fast_wg(z["te_y"][sc], pp[sc], z["te_dep"][sc])
        rows.append((i, corr, uc, wc))
        print(f"window {i}: corr {corr:.4f}  uc {uc:.4f}  wc {wc:.4f}  ({time.time() - t0:.0f}s{info})", flush=True)
    r = np.array([x[1:] for x in rows])
    print(f"MEAN corr {r[:, 0].mean():.4f}  uc {r[:, 1].mean():.4f}  wc {r[:, 2].mean():.4f}   "
          f"{' '.join(a.emb)} {a.method} {vars(a) if a.method == 'mlp' else a.alpha}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["prep", "run"])
    ap.add_argument("--emb", action="append", default=[])
    ap.add_argument("--method", default="ridge", choices=["ridge", "mlp"])
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--target", default="resid", choices=["resid", "pct"])
    ap.add_argument("--demb", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--indrop", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--bags", type=int, default=1)
    ap.add_argument("--dev", default="mps")
    ap.add_argument("--onehot", action="store_true", help="department one-hot @ weight instead of nn.Embedding")
    ap.add_argument("--loss", default="mse", choices=["mse", "rank"], help="rank: pairwise logistic within department")
    ap.add_argument("--weight", type=float, default=0.0, help="MSE weight power on units / dept mean (0 = off)")
    ap.add_argument("--windows", type=int, nargs="+", default=list(range(7)))
    a = ap.parse_args()
    prep() if a.what == "prep" else run(a)
    os._exit(0)
