"""E34: the shippable default for Villoid, frozen. One entry point scores a table of new launches:

  python ship.py score --data DIR --launches FILE --as-of YYYY-MM-DD --out scores.csv [--photos DIR]
                       [--network] [--no-photos] [--house BRAND] [--work DIR] [--seed 0] [--reembed]

Inputs
  --data      the shop's sales history in the harness format: transactions.parquet (t_dat, cid, article_id, price,
              sales_channel_id) and articles.parquet (the article master; an optional `brand` column labels history)
  --launches  CSV or parquet, one row per new launch: article_id, launch_date (planned, or the actual first sale),
              price (planned launch price in transaction units; read only while a launch has no sales), optional
              channels ("2" = online, "1,2" = both; default "2"), optional brand, and, for articles not yet in
              articles.parquet, the master columns of MASTER_COLS (prod_name + detail_desc are the description).
              Master columns given here also replace the stored ones (an edited description).
  --photos    folder with the new launches' photos: <article_id>.jpg, <10-digit id>.jpg or the H&M layout
              0xx/0xxxxxxxxx.jpg. Photos already embedded (the shared store or this shop's store in --work) are not
              embedded again unless --reembed.
  --as-of     the scoring date: sales before this day count, nothing on or after it is read. Every launch gets the
              pre-launch score; a launch with d days of sales (d = 1..3) also gets the day-d score.

The frozen default (SHIP_OVR): the a30e8be LightGBM models with photos as a ViT-L/14 ridge score + 8 PCA dimensions and
no photo + text network. --network turns the network back on (it also needs ViT-B/32 text embeddings, made here for
new launches). New-brand robustness: every brand other than the house brand gets its photo embeddings shifted to the
mean of the house's recent launches (E24) and, with 20+ launches in the table, its text scores moved to the house
launches' mean and spread (E25). On a one-brand shop both are the identity.

Output: <out> (CSV, one row per launch) and <out>.checks.txt (the weekly checks of SHIP.md: photo coverage, photo-score
drift per brand, brand share of the department picks). Scores are log forecasts of weeks 2-8 units; what is validated
is the ranking within a department (units captured by the department top 10%).

Self-tests:
  python ship.py selftest --mode equiv     ship's own split builder against the harness on H&M window 6 (must be exact)
  python ship.py selftest --mode holdout   end to end on the Villoid-size replica's Aug 2020 launches (never tuned on):
                                           photos re-embedded from the JPEGs, pre-launch and day 1-3 scores, the
                                           no-photo and network options, run time and memory
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/hm")
BASE_IMG = os.path.join(CACHE, "clip_vitl14.parquet")       # shared ViT-L/14 photo store (read only)
BASE_TXT = os.path.join(CACHE, "clip_text_vitb32.parquet")  # shared ViT-B/32 text store (read only)
WORK = os.path.join(HERE, ".ship")

SHIP_OVR = {"MLP": {"on": False}}                                          # frozen default: ridge + PCA 8
NETWORK_OVR = {}                                                           # --network: a30e8be as is
NOPHOTO_OVR = {"E10": {"pca": 0, "score": False}, "E10_W0": {"pca": 0, "score": False}, "MLP": {"on": False}}
MASTER_COLS = ["product_code", "prod_name", "detail_desc", "department_no", "product_type_no",
               "graphical_appearance_no", "colour_group_code", "perceived_colour_value_id", "index_group_no",
               "section_no", "garment_group_no", "product_group_name", "index_group_name"]
MAX_SPAN_DAYS = 62     # the validated test windows are two months of launches
DRIFT_SD = 0.5         # photo-score drift flag (it must also exceed every week of the last year and 3 standard errors)
SHARE_LOW = 0.5        # brand flag: share of the department picks below half its share of launches
MIN_BRAND = 20         # fewer launches than this: a brand's drift / share / text alignment is not judged


def rss_gb(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


# ------------------------------------------------------------------------------------------------ inputs
def read_launches(path):
    L = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    miss = {"article_id", "launch_date", "price"} - set(L.columns)
    if miss:
        raise SystemExit(f"launch table lacks columns {sorted(miss)}")
    L["article_id"] = L["article_id"].astype(np.int64)
    if L["article_id"].duplicated().any():
        raise SystemExit("launch table has duplicate article_id rows")
    L["launch_date"] = pd.to_datetime(L["launch_date"]).dt.normalize()
    L["channels"] = L["channels"].astype(str) if "channels" in L else "2"
    L["brand"] = L["brand"].fillna("").astype(str) if "brand" in L else ""
    return L.sort_values("article_id").reset_index(drop=True)


def photo_path(photos, aid):
    s = f"{int(aid):010d}"
    for p in (os.path.join(photos, f"{int(aid)}.jpg"), os.path.join(photos, s + ".jpg"),
              os.path.join(photos, s[:3], s + ".jpg")):
        if os.path.exists(p):
            return p
    return None


def merged_master(data, L):
    art = pd.read_parquet(os.path.join(data, "articles.parquet")).set_index("article_id")
    new = L.loc[~L["article_id"].isin(art.index), "article_id"].values
    if len(new):
        miss = [c for c in MASTER_COLS if c not in L.columns]
        if miss:
            raise SystemExit(f"{len(new)} launches are not in articles.parquet and the launch table lacks {miss}")
        add = L.set_index("article_id").loc[new, [c for c in art.columns if c in L.columns]]
        art = pd.concat([art, add.reindex(columns=art.columns)])
    have = [c for c in MASTER_COLS if c in L.columns]
    if have:   # stated master columns replace the stored ones (an edited description, a corrected department)
        Lx = L.set_index("article_id")[have]
        for c in have:
            v = Lx[c].dropna()
            art.loc[v.index, c] = v.values
    return art.sort_index()


def first_sales(data, price=False):
    """article_id -> first sale day (Timestamp), data start / end; with price=True also each article's mean price per
    channel on its first sale day (what a retailer would have as the planned launch price)."""
    import pyarrow.parquet as pq
    df = pq.read_table(os.path.join(data, "transactions.parquet"),
                       columns=["t_dat", "article_id"] + (["price", "sales_channel_id"] if price else [])).to_pandas()
    fs = df.groupby("article_id")["t_dat"].min().dt.normalize()
    start, end = df["t_dat"].min().normalize(), df["t_dat"].max().normalize()
    p0 = None
    if price:
        d0 = df[df["t_dat"].dt.normalize().values == fs.reindex(df["article_id"].values).values]
        p0 = d0.groupby(["article_id", "sales_channel_id"])["price"].mean()
    return fs, start, end, p0


# ------------------------------------------------------------------------------------------------ embeddings
def load_store(path):
    import pyarrow.parquet as pq
    tab = pq.read_table(path)
    aid = tab.column("article_id").to_numpy().astype(np.int64)
    names = [c for c in tab.column_names if c != "article_id"]
    E = np.empty((len(aid), len(names)), np.float16)
    for j, nm in enumerate(names):
        E[:, j] = tab.column(nm).to_numpy()
    del tab
    return aid, E, names


def store_ids(path):
    import pyarrow.parquet as pq
    return set(pq.read_table(path, columns=["article_id"])["article_id"].to_numpy().tolist()) if os.path.exists(path) else set()


def save_store(path, aid, E, names):
    df = pd.DataFrame(E, columns=names)
    df.insert(0, "article_id", aid.astype(np.int32))
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def store_union(parts):
    """[(aid, E)] -> one (aid, E) sorted by article; later parts replace earlier rows of the same article."""
    aid = np.concatenate([p[0] for p in parts])
    E = np.concatenate([p[1] for p in parts])
    keep = ~pd.Index(aid).duplicated(keep="last")
    aid, E = aid[keep], E[keep]
    o = np.argsort(aid, kind="stable")
    return aid[o], E[o]


def embed_child(photos, ids_file, out):
    """subprocess: ViT-L/14 photo embeddings, same preprocessing as the stored ones (white-padded square, 224 px)."""
    import torch
    sys.path.insert(0, HERE)
    import clip_embed as ce
    ids = np.load(ids_file)
    paths = {int(a): photo_path(photos, a) for a in ids}
    ce.img_path = lambda aid: paths.get(int(aid)) or "/nonexistent.jpg"
    torch.set_num_threads(3)
    t0 = time.time()
    vis, pre, _, dev = ce.load_l14("mps" if torch.backends.mps.is_available() else "cpu")
    t_load = time.time() - t0
    ds = ce.Images(ids, pre)
    E, ok = [], []
    with torch.no_grad():
        for i in range(0, len(ids), ce.BATCH):
            xs = [ds[j] for j in range(i, min(i + ce.BATCH, len(ids)))]
            e = vis.encode_image(torch.stack([v[0] for v in xs]).to(dev))
            E.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy().astype(np.float16))
            ok += [v[1] for v in xs]
    E = np.concatenate(E) if E else np.zeros((0, 768), np.float16)
    np.savez(out, ids=ids, emb=E, ok=np.array(ok, bool))
    print(f"EMBED {int(np.sum(ok))} of {len(ids)} photos ({len(ids) - int(np.sum(ok))} missing or unreadable) in "
          f"{time.time() - t0:.1f}s (model load {t_load:.1f}s); rss_peak {rss_gb():.2f} GB", flush=True)
    os._exit(0)


def text_child(docs_file, out):
    """subprocess: ViT-B/32 text embeddings of "name. description" (only the --network option reads them)."""
    import torch
    sys.path.insert(0, HERE)
    import clip_embed as ce
    ce.MODEL_KIND = "clip"
    d = pd.read_parquet(docs_file)
    torch.set_num_threads(3)
    t0 = time.time()
    model, _, tok, dev = ce.load_model()
    E = []
    with torch.no_grad():
        docs = d["doc"].tolist()
        for i in range(0, len(docs), 256):
            e = model.encode_text(tok(docs[i:i + 256]).to(dev)).float()
            E.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float16))
    np.savez(out, ids=d["article_id"].values, emb=np.concatenate(E))
    print(f"TEXT {len(d)} descriptions in {time.time() - t0:.1f}s; rss_peak {rss_gb():.2f} GB", flush=True)
    os._exit(0)


def run_child(args, label, timeout=560):
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.abspath(__file__)] + args, capture_output=True, text=True,
                       timeout=timeout)
    keep = [x for x in r.stdout.splitlines() if x.split(" ")[0] in ("EMBED", "TEXT", "SCORED", "E25:", "E34:")
            or x.startswith("BUDGET_KILL")]
    if r.returncode != 0 or not any(x.split(" ")[0] in ("EMBED", "TEXT", "SCORED") for x in keep):
        raise SystemExit(f"{label} failed (exit {r.returncode}):\n" + "\n".join(keep) + "\n" + r.stderr[-2000:])
    pk = [float(x.split("rss_peak ")[1].split(" GB")[0]) for x in keep if "rss_peak " in x]
    PEAKS.append(max(pk) if pk else 0.0)
    return keep, time.time() - t0


PEAKS = []   # peak memory of each child step of the current score() call


def align_brands(aid, E, brand_of, house, ref_ids, say):
    """E24: shift every non-house brand's photo embeddings so their mean equals the mean of the house's recent
    launches, then renormalise. Changes E in place; the house's own rows are never touched."""
    pos = pd.Series(np.arange(len(aid)), index=aid)
    href = pos.reindex(ref_ids).dropna().astype(int).values
    if len(href) < 100:
        say(f"  brand alignment: only {len(href)} recent house photos; the reference is every house photo")
        href = pos.reindex(brand_of.index[brand_of == house]).dropna().astype(int).values
    mu = E[href].astype(np.float32).mean(0)
    for b in sorted(set(brand_of.values) - {house}):
        rows = pos.reindex(brand_of.index[brand_of == b]).dropna().astype(int).values
        if not len(rows):
            continue
        Eb = E[rows].astype(np.float32)
        off = Eb.mean(0) - mu
        Eb = Eb - off
        E[rows] = (Eb / np.maximum(np.linalg.norm(Eb, axis=1, keepdims=True), 1e-9)).astype(np.float16)
        say(f"  brand '{b}': {len(rows)} photos aligned to the house mean ({len(href)} house photos; offset "
            f"{np.linalg.norm(off):.3f})" + (" - fewer than 100 photos, below what E24 tested" if len(rows) < 100 else ""))


# ------------------------------------------------------------------------------------------------ split
def build_split(ep, data, master_path, L, as_of, outcome=None):
    """The harness's leak-proof Split (early_prepare.load_split) with the test set = the launch table instead of a
    fixed window. Mirrors load_split: train = launches first sold 56+ days before the earliest launch in the table
    (outcome units at age 7..55), tx = every sale before that day, test rows = the launches' own sales at age < 3 before
    the as-of day. Sales on or after the as-of day are never read, except by `outcome` = (age_from, age_to): self-tests
    only, the launches' later units, returned separately and never handed to the model."""
    import gc
    import threading
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    ep.TIME_BUDGET = 1500                     # the watchdog stays on as the 3 GB memory guard
    threading.Thread(target=ep._watchdog, daemon=True).start()
    pf = pq.ParquetFile(os.path.join(data, "transactions.parquet"))
    cols = ["t_dat", "cid", "article_id", "price", "sales_channel_id"]
    t0 = pf.read_row_group(0, columns=["t_dat"])["t_dat"]
    data_start = pd.Timestamp(pc.min(t0).as_py()).normalize()
    del t0
    start_us = int(data_start.value // 1000)
    n = pf.metadata.num_rows
    dtypes = {"day": np.int16, "cid": np.int32, "article_id": np.int32, "price": np.float32, "sales_channel_id": np.int8}
    full = {c: np.empty(n, dtype=dt) for c, dt in dtypes.items()}
    articles = pd.read_parquet(master_path)
    art_ids = np.sort(articles.index.values)
    aidx = np.empty(n, dtype=np.int32)
    o = 0
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=cols)
        k = rg.num_rows
        day = pc.divide(pc.subtract(pc.cast(rg["t_dat"], pa.int64()), start_us), 86_400_000_000)
        full["day"][o:o + k] = pc.cast(day, pa.int16()).to_numpy()
        for c in cols[1:]:
            full[c][o:o + k] = rg[c].to_numpy()
        aidx[o:o + k] = np.searchsorted(art_ids, full["article_id"][o:o + k])
        o += k
        del rg, day
    assert o == n
    assert (art_ids[np.minimum(aidx, len(art_ids) - 1)] == full["article_id"]).all(), "sales of articles not in the master"
    test_ids = pd.Index(L["article_id"].values.astype("int32"))

    def art_mask(index):
        m = np.zeros(len(art_ids), dtype=bool)
        m[np.searchsorted(art_ids, index.values)] = True
        return m
    y_out = None
    if outcome:                               # self-test only: the launches' units at age outcome[0]..outcome[1]-1
        fd_all = np.full(len(art_ids), np.iinfo(np.int16).max, dtype=np.int16)
        np.minimum.at(fd_all, aidx, full["day"])
        ag = full["day"] - fd_all[aidx]
        m = art_mask(test_ids)[aidx] & (ag >= outcome[0]) & (ag < outcome[1])
        y_out = pd.Series(full["article_id"][m]).value_counts().reindex(test_ids).fillna(0).astype(float)
        del fd_all, ag, m
    as_day = int((as_of - data_start) / pd.Timedelta(days=1))
    live = full["day"] < as_day               # nothing on or after the as-of day
    if not live.all():
        for c in list(full):
            full[c] = full[c][live]
        aidx = aidx[live]
    del live
    gc.collect()
    data_end = data_start + pd.Timedelta(days=int(full["day"].max()))

    fd = np.full(len(art_ids), np.iinfo(np.int16).max, dtype=np.int16)
    np.minimum.at(fd, aidx, full["day"])
    sold = fd < np.iinfo(np.int16).max
    first_day = pd.Series(fd[sold], index=art_ids[sold].astype("int32"))
    first_sale = data_start + pd.to_timedelta(first_day.astype("int64"), unit="D")

    plan_day = ((L["launch_date"] - data_start) / pd.Timedelta(days=1)).astype(int).values
    fd_obs = first_day.reindex(test_ids).values
    was_sold = ~np.isnan(fd_obs)
    fd_test = np.where(was_sold, fd_obs, plan_day).astype(np.int16)   # actual first sale if any, else the plan
    if fd_test.max() - fd_test.min() > MAX_SPAN_DAYS:
        raise SystemExit(f"the launch table spans {fd_test.max() - fd_test.min()} days (validated: up to two months)")
    cut_day = int(fd_test.min())
    elig = first_sale[(first_sale >= data_start + pd.Timedelta(days=ep.CENSOR_DAYS)) &
                      (first_sale <= data_end - pd.Timedelta(days=ep.HORIZON))].sort_index()
    elig = elig[~elig.index.isin(test_ids)]
    test_lo = data_start + pd.Timedelta(days=cut_day)
    train_ids = elig[elig < test_lo - pd.Timedelta(days=ep.HORIZON)].index

    age = full["day"] - fd[aidx]
    is_test = art_mask(test_ids)[aidx] & (age < max(ep.WINDOWS))
    test_rows = pd.DataFrame({c: v[is_test] for c, v in full.items()})
    test_rows["age"] = age[is_test]
    test_rows = test_rows.reset_index(drop=True)
    del is_test
    in_tr = art_mask(train_ids)[aidx] & (age >= ep.TARGET_FROM) & (age < ep.HORIZON)
    tr_rows = pd.DataFrame({c: v[in_tr] for c, v in full.items()})
    tr_rows["age"] = age[in_tr]
    y_train = ep.compute_target(tr_rows).reindex(train_ids).fillna(0).astype("float64")
    del in_tr, age, aidx, tr_rows
    keep = full["day"] < cut_day
    tx = pd.DataFrame({"day": full.pop("day")[keep]})
    for c in cols[1:]:
        tx[c] = full.pop(c)[keep]
    del full, keep
    gc.collect()
    assert not tx["article_id"].isin(test_ids).any()
    seen = first_day[first_day < cut_day]
    launches = pd.DataFrame({"article_id": seen.index.astype("int32"), "first_day": seen.values})
    train = pd.DataFrame({"first_day": first_day.loc[train_ids].values, "y": y_train.values},
                         index=pd.Index(train_ids, name="article_id"))
    test = pd.DataFrame({"first_day": fd_test}, index=pd.Index(test_ids, name="article_id"))
    grp = ep.winner_groups(articles).reindex(test_ids)
    ep._STATE.update(groups=grp, scored=(grp.map(grp.value_counts()) >= ep.MIN_GROUP_TEST).values,
                     pgroups=ep.product_groups(articles).reindex(test_ids), y_test=pd.Series(0.0, index=test_ids),
                     test_ids=test_ids, test_rows=test_rows, train=train, articles=articles, mode="ship",
                     test_lo=test_lo, test_hi=None)
    days = np.where(was_sold, np.clip(as_day - fd_test.astype(int), 0, max(ep.WINDOWS)), 0)
    info = dict(as_day=as_day, data_start=str(data_start.date()), days=days, sold=was_sold, y_out=y_out)
    return ep.Split("ship", data_start, float(cut_day), tx, launches, train, test, articles, pd.DataFrame(),
                    test_rows), info


def score_child(cfg_file):
    """subprocess: build the split, run early_train.py with the frozen override, save the four forecasts."""
    import runpy
    cfg = json.load(open(cfg_file))
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    import early_prepare as ep
    L = pd.read_parquet(cfg["launches"])
    t0 = time.time()
    split, info = build_split(ep, cfg["data"], cfg["master"], L, pd.Timestamp(cfg["as_of"]), cfg.get("outcome"))
    t_split = time.time() - t0
    ep.load_split = lambda mode=None: split
    cap = {}
    ep.report = lambda p: cap.update(p)
    g = runpy.run_path(os.path.join(HERE, "early_train.py"), run_name="__main__", init_globals={"_OVERRIDE": cfg["ovr"]})
    ids = ep._STATE["test_ids"]
    out = pd.DataFrame({"article_id": np.asarray(ids).astype(np.int64)})
    for W in (0, 1, 2, 3):
        out[f"p{W}"] = np.asarray(ep._as_pred(cap[W], ids), dtype=float)
    I = g["IMGF"]
    out["img_score"] = I["img_score"].reindex(ids).values if "img_score" in I else np.nan
    out["has_photo"] = I["has_img"].reindex(ids).values if "has_img" in I else 0.0
    out["first_day"] = split.test["first_day"].values.astype(int)
    out["sold"], out["days_of_sales"] = info["sold"], info["days"]
    if info["y_out"] is not None:
        out["y_selftest"] = info["y_out"].values
    tr = split.train
    ref = pd.DataFrame({"article_id": tr.index.values.astype(np.int64), "first_day": tr["first_day"].values.astype(int),
                        "img_score": I["img_score"].reindex(tr.index).values if "img_score" in I else np.nan})
    out.to_parquet(cfg["scores"], index=False)
    ref.to_parquet(cfg["ref"], index=False)
    print(f"SCORED {len(out)} launches ({int(info['sold'].sum())} with sales before the as-of day); {len(tr)} training "
          f"launches; split {t_split:.0f}s, total {time.time() - t0:.0f}s; photo features W>=1 {g['IMG_E']} "
          f"W0 {g['IMG_E0']}; rss_peak {rss_gb():.2f} GB", flush=True)
    os._exit(0)


# ------------------------------------------------------------------------------------------------ score
def score(a, say=print, outcome=None):
    T = {}
    PEAKS.clear()
    work = a.work
    os.makedirs(work, exist_ok=True)
    t_all = time.time()
    L = read_launches(a.launches)
    as_of = pd.Timestamp(a.as_of).normalize()
    master = merged_master(a.data, L)
    mpath = os.path.join(work, "run_articles.parquet")
    master.to_parquet(mpath)
    nophoto = a.no_photos
    ovr = json.loads(json.dumps(NOPHOTO_OVR if nophoto else (NETWORK_OVR if a.network else SHIP_OVR)))
    say(f"ship.py score: {len(L)} launches ({L['launch_date'].min().date()} .. {L['launch_date'].max().date()}), as of "
        f"{as_of.date()}; configuration: "
        f"{'no photos' if nophoto else 'photos ridge + PCA 8' + (' + photo/text network' if a.network else '')}")
    brand_of = master["brand"].dropna().astype(str) if "brand" in master.columns else pd.Series(dtype=object)
    lb = L.set_index("article_id")["brand"]
    lb = lb[lb != ""]
    brand_of = pd.concat([brand_of[~brand_of.index.isin(lb.index)], lb])
    house = a.house or (brand_of.value_counts().index[0] if len(brand_of) else "house")
    L["brand"] = L["brand"].where(L["brand"] != "", house)
    if not nophoto:
        t0 = time.time()
        sp = os.path.join(work, "store_l14.parquet")          # this shop's own photo store (kept across runs)
        have = store_ids(BASE_IMG) | store_ids(sp)
        todo = L["article_id"].values if a.reembed else L.loc[~L["article_id"].isin(have), "article_id"].values
        if len(todo) and not a.photos:
            say(f"  {len(todo)} launches have no stored photo embedding and --photos is not given: scored without "
                f"photo features")
            todo = todo[:0]
        if len(todo):
            found = np.array([photo_path(a.photos, x) is not None for x in todo])
            if (~found).any():
                say(f"  {int((~found).sum())} launches have no stored embedding and no photo file in {a.photos}: "
                    f"scored without photo features")
            todo = todo[found]
        if len(todo):
            new_parts = []
            for i in range(0, len(todo), 4096):
                np.save(os.path.join(work, "todo.npy"), todo[i:i + 4096])
                keep, _ = run_child(["embed_child", "--photos", a.photos, "--ids", os.path.join(work, "todo.npy"),
                                     "--out", os.path.join(work, "new_l14.npz")], "photo embedding")
                say("  " + keep[-1])
                z = np.load(os.path.join(work, "new_l14.npz"))
                new_parts.append((z["ids"][z["ok"]].astype(np.int64), z["emb"][z["ok"]]))
            add = store_union(new_parts)
            if a.reembed and os.path.exists(BASE_IMG):     # pipeline drift: re-embedded photos vs the stored rows
                ab, Eb, _ = load_store(BASE_IMG)
                pos = pd.Index(ab).get_indexer(add[0])
                m = pos >= 0
                if m.any():
                    cos = (add[1][m].astype(np.float32) * Eb[pos[m]].astype(np.float32)).sum(1)
                    say(f"  re-embedded {int(m.sum())} photos that were already stored: cosine to the stored embedding "
                        f"min {cos.min():.4f}, median {np.median(cos):.4f} (below ~0.99 = the photo or the pipeline "
                        f"changed)")
                    T["reembed_cos_min"], T["reembed_cos_median"] = float(cos.min()), float(np.median(cos))
                del ab, Eb
            parts = [load_store(sp)[:2]] if os.path.exists(sp) else []
            sa, sE = store_union(parts + [add])
            save_store(sp, sa, sE, [f"e{j}" for j in range(sE.shape[1])])
        T["embed_s"] = time.time() - t0
        t0 = time.time()                                       # the photo file the model reads: stores + alignment
        ab, Eb, names = load_store(BASE_IMG)
        aid, E = store_union([(ab, Eb)] + ([load_store(sp)[:2]] if os.path.exists(sp) else []))
        del ab, Eb
        others = set(brand_of.values) - {house}
        if others and getattr(a, "no_align", False):
            say(f"  --no-align: {len(others)} other brand(s) scored without brand alignment (diagnostic only)")
        elif others:
            fs, _, _, _ = first_sales(a.data)
            recent = fs.index[(fs >= as_of - pd.Timedelta(days=182)) & (fs < as_of)]
            allb = brand_of.reindex(np.union1d(brand_of.index, L["article_id"].values)).fillna(house)
            ref = np.union1d(L.loc[L["brand"] == house, "article_id"].values,
                             recent[allb.reindex(recent).fillna(house).values == house])
            align_brands(aid, E, allb, house, ref, say)
        ipath = os.path.join(work, "run_l14.parquet")
        save_store(ipath, aid, E, names)
        del aid, E
        ovr["IMG_FILE"] = ipath
        T["photo_file_s"] = time.time() - t0
    if a.network and not nophoto:
        t0 = time.time()
        tp = os.path.join(work, "store_txt.parquet")
        have = store_ids(BASE_TXT) | store_ids(tp)
        edited = any(c in L.columns for c in ("prod_name", "detail_desc"))
        todo = L["article_id"].values if edited else L.loc[~L["article_id"].isin(have), "article_id"].values
        if len(todo):
            m = master.reindex(todo)
            docs = pd.DataFrame({"article_id": todo, "doc": (m["prod_name"].fillna("") + ". " +
                                                             m["detail_desc"].fillna("")).str.strip().values})
            docs.to_parquet(os.path.join(work, "docs.parquet"), index=False)
            keep, _ = run_child(["text_child", "--docs", os.path.join(work, "docs.parquet"), "--out",
                                 os.path.join(work, "new_txt.npz")], "text embedding")
            say("  " + keep[-1])
            z = np.load(os.path.join(work, "new_txt.npz"))
            parts = [load_store(tp)[:2]] if os.path.exists(tp) else []
            sa, sE = store_union(parts + [(z["ids"].astype(np.int64), z["emb"])])
            save_store(tp, sa, sE, [f"t{j}" for j in range(sE.shape[1])])
        ab, Eb, names = load_store(BASE_TXT)
        aid, E = store_union([(ab, Eb)] + ([load_store(tp)[:2]] if os.path.exists(tp) else []))
        tpath = os.path.join(work, "run_txt.parquet")
        save_store(tpath, aid, E, names)
        ovr["TXT_FILE"] = tpath
        del ab, Eb, aid, E
        T["text_s"] = time.time() - t0
    # planned launch prices (read only for launches without launch-day sales) and per-brand text alignment (E25)
    plan = L[["article_id", "channels", "price"]].copy()
    plan["sales_channel_id"] = plan["channels"].str.split(",")
    plan = plan.explode("sales_channel_id")
    plan["sales_channel_id"] = plan["sales_channel_id"].astype(int).astype(np.int8)
    plan = plan[plan["price"].notna()][["article_id", "sales_channel_id", "price"]]
    ppath = os.path.join(work, "run_price_plan.parquet")
    plan.to_parquet(ppath, index=False)
    ovr["PRICE0_PLAN"] = ppath
    bt = []
    for b, n in ([] if getattr(a, "no_align", False) else L.loc[L["brand"] != house, "brand"].value_counts().items()):
        if n >= MIN_BRAND:
            p = os.path.join(work, f"run_brand_{len(bt)}.npy")
            np.save(p, L.loc[L["brand"] == b, "article_id"].values)
            bt.append(p)
        else:
            say(f"  brand '{b}': {n} launches in the table, fewer than {MIN_BRAND}: its text scores are not aligned")
    if bt:
        ovr["BRAND_TXT_ALIGN"] = bt
    lp = os.path.join(work, "run_launches.parquet")
    L.to_parquet(lp, index=False)
    cfg = dict(data=os.path.expanduser(a.data), master=mpath, launches=lp, as_of=str(as_of.date()), ovr=ovr,
               scores=os.path.join(work, "run_scores.parquet"), ref=os.path.join(work, "run_ref.parquet"),
               outcome=outcome)
    json.dump(cfg, open(os.path.join(work, "run_cfg.json"), "w"))
    os.environ["EARLY_SEED"] = str(a.seed)
    keep, T["model_s"] = run_child(["score_child", "--cfg", os.path.join(work, "run_cfg.json")], "model run")
    for x in keep:
        say("  " + x)
    S = pd.read_parquet(cfg["scores"])
    ref = pd.read_parquet(cfg["ref"])
    out = finish(S, L, master, ref, nophoto, a.out, say)
    T["total_s"] = time.time() - t_all
    T["peak_gb"] = max(PEAKS + [rss_gb()])     # the largest step: a child's peak, or this process's
    say("  time: " + ", ".join(f"{k[:-2]} {v:.0f}s" for k, v in T.items() if k.endswith("_s")) +
        f"; peak memory of any step {T['peak_gb']:.2f} GB")
    return out, S, T


def finish(S, L, master, ref, nophoto, outp, say):
    out = L[["article_id", "brand", "launch_date"]].merge(S, on="article_id", how="left")
    out["department_no"] = master["department_no"].reindex(out["article_id"].values).values
    d = out["days_of_sales"].values.astype(int)
    out["score_prelaunch"] = out["p0"]
    for W in (1, 2, 3):
        out[f"score_day{W}"] = np.where(d >= W, out[f"p{W}"], np.nan)
    out["score_now"] = np.choose(d, [out["p0"].values, out["p1"].values, out["p2"].values, out["p3"].values])
    for col, name in (("score_now", "pick_now"), ("score_prelaunch", "pick_prelaunch")):
        pk = np.zeros(len(out), bool)
        for _, ix in out.groupby("department_no").groups.items():
            ix = np.asarray(ix)
            k = max(1, int(len(ix) * 0.10))
            pk[ix[np.argsort(-out[col].values[ix], kind="stable")[:k]]] = True
        out[name] = pk
    out["dept_rank_now"] = out.groupby("department_no")["score_now"].rank(ascending=False, method="first").astype(int)
    cols = (["article_id", "brand", "department_no", "launch_date", "sold", "days_of_sales", "score_prelaunch",
             "score_day1", "score_day2", "score_day3", "score_now", "dept_rank_now", "pick_prelaunch", "pick_now",
             "img_score", "has_photo"])
    if outp:
        out[cols].to_csv(outp, index=False)
        say(f"  scores -> {outp}")
    lines = checks(out, ref, master, nophoto)
    for x in lines:
        say("  " + x)
    if outp:
        with open(outp + ".checks.txt", "w") as f:
            f.write("\n".join(lines) + "\n")
    return out


def checks(out, ref, master, nophoto):
    """the weekly checks of SHIP.md."""
    lines = ["checks:"]
    n = len(out)
    desc = master["detail_desc"].reindex(out["article_id"].values).fillna("").str.len().values > 0
    cov = float(out["has_photo"].mean()) if not nophoto else 0.0
    lines.append((f"  coverage: {cov:.1%} of {n} launches with a photo embedding, " if not nophoto else
                  f"  coverage: photos not used (--no-photos), {n} launches, ") + f"{desc.mean():.1%} with a description"
                 + ("  FLAG: photos missing" if not nophoto and cov < 0.95 else ""))
    brands = [b for b, k in out["brand"].value_counts().items()]
    if not nophoto and out["img_score"].notna().any():
        r = ref[ref["img_score"].notna()]
        mu, sd = r["img_score"].mean(), r["img_score"].std()
        last = r["first_day"].max()
        wk = (last - r["first_day"]) // 7
        wz = ((r.groupby(wk)["img_score"].mean() - mu) / sd)[lambda s: s.index < 52]
        wmax = float(np.abs(wz).max()) if len(wz) else 0.0
        lines.append(f"  photo-score drift (mean photo score of the launches vs the training launches, in SD; weekly "
                     f"training cohorts of the last year ranged {wz.min():+.2f} .. {wz.max():+.2f}):")
        for b in ["(all)"] + brands:
            x = out["img_score"] if b == "(all)" else out.loc[out["brand"] == b, "img_score"]
            x = x.dropna()
            if not len(x):
                continue
            z, se = (x.mean() - mu) / sd, x.std() / sd / np.sqrt(len(x)) if len(x) > 1 else np.inf
            flag = len(x) >= MIN_BRAND and abs(z) > max(DRIFT_SD, wmax) and abs(z) > 3 * se
            lines.append(f"    {b}: {len(x)} launches, {z:+.2f} SD (standard error {se:.2f})" +
                         ("  FLAG: photo scores moved; check the photo style before trusting the photo ranking" if flag
                          else ("  (too few launches to judge)" if len(x) < MIN_BRAND else "")))
    lines.append("  brand share of the department picks (top 10% per department) vs share of launches:")
    for b in brands:
        m = (out["brand"] == b).values
        for col in ("pick_prelaunch", "pick_now"):
            ps = out.loc[m, col].sum() / max(1, out[col].sum())
            ratio = ps / m.mean()
            flag = m.sum() >= MIN_BRAND and ratio < SHARE_LOW
            lines.append(f"    {b} {col.split('_')[1]}: {m.sum()} launches = {m.mean():.1%}, picks {ps:.1%} "
                         f"(ratio {ratio:.2f})" + ("  FLAG: brand shut out of the picks; check its photos and copy"
                                                  if flag else ""))
    return lines


# ------------------------------------------------------------------------------------------------ self-tests
def evaluate(S, min_dept, sc_mask=None):
    """units captured / winners caught by each department's top 10% (as the harness), departments >= min_dept."""
    sys.path.insert(0, HERE)
    import early_prepare as ep
    y = pd.Series(S["y_selftest"].values, index=S["article_id"].values)
    grp = pd.Series(S["dept"].astype(str).values, index=S["article_id"].values)
    m = grp.map(grp.value_counts()).values >= min_dept
    r = {}
    for W in (0, 1, 2, 3):
        e = ep._evaluate_wg(S[f"p{W}"].values[m], y[m], grp[m])
        r[f"w{W}_uc"], r[f"w{W}_wc"] = e["units_captured"], e["winners_caught"]
    r["score"] = float(np.mean([r[f"w{W}_uc"] for W in (1, 2, 3)]))
    r["n"], r["n_dept"] = int(m.sum()), int(grp[m].nunique())
    return r


def selftest(a, say):
    ns = argparse.Namespace(**vars(a))
    if a.mode == "equiv":
        lo, hi = pd.Timestamp("2020-06-01"), pd.Timestamp("2020-08-01")
        fs, start, end, _ = first_sales(CACHE)
        el = fs[(fs >= start + pd.Timedelta(days=56)) & (fs <= end - pd.Timedelta(days=56))]
        el = el[(el >= lo) & (el < hi)]
        L = pd.DataFrame({"article_id": el.index.values, "launch_date": el.values, "price": np.nan,
                          "channels": "1,2"})
        ns.work = os.path.join(WORK, "selftest_equiv")
        os.makedirs(ns.work, exist_ok=True)
        ns.launches = os.path.join(ns.work, "launches.parquet")
        L.to_parquet(ns.launches, index=False)
        ns.data, ns.as_of, ns.out, ns.network, ns.no_photos, ns.reembed, ns.photos = (
            CACHE, str((end + pd.Timedelta(days=1)).date()), "", False, False, False, "")
        say(f"E34 self-test (equiv): ship.py's split builder vs the harness, H&M window 6 ({lo.date()} .. "
            f"{(hi - pd.Timedelta(days=1)).date()}), frozen default (no network), seed 0. {len(L)} launches.")
        out, S, T = score(ns, say, outcome=(7, 56))
        S["dept"] = pd.read_parquet(os.path.join(CACHE, "articles.parquet"), columns=["article_id", "department_no"]
                                    ).set_index("article_id")["department_no"].reindex(S["article_id"]).values
        r = evaluate(S, 30)
        h = json.load(open(os.path.join(HERE, ".inner_check", "nomlp_s0_w6.json")))
        say("\n| | W=0 units | W=1 | W=2 | W=3 | day 1-3 score |")
        say("|---|---|---|---|---|---|")
        for lab, x in (("harness (inner_check nomlp, seed 0, window 6)", h), ("ship.py score", r)):
            say(f"| {lab} | {x['w0_uc']:.6f} | {x['w1_uc']:.6f} | {x['w2_uc']:.6f} | {x['w3_uc']:.6f} | "
                f"{x['score']:.6f} |")
        diff = max(abs(r[k] - h[k]) for k in h)
        say(f"\nlargest difference {diff:.2e} ({r['n']} scored launches, {r['n_dept']} departments): "
            + ("EXACT - the ship split is the harness split" if diff < 1e-9 else "NOT exact"))
        return dict(mode="equiv", diff=diff, **{k: r[k] for k in ("w0_uc", "score")}, **T)
    if a.mode == "brand":
        return selftest_brand(ns, say)
    if a.mode == "newart":
        return selftest_newart(ns, say)
    # holdout: the Villoid-size replica, launches of 2020-08-01..08-18 (the untouched holdout of E30), outcome days 7-34
    data = os.path.expanduser("~/.cache/hm_villoid")
    lo, hi = pd.Timestamp("2020-08-01"), pd.Timestamp("2020-08-19")
    fs, start, end, p0 = first_sales(data, price=True)
    el = fs[(fs >= start + pd.Timedelta(days=56)) & (fs >= lo) & (fs < hi)]
    pr = p0.groupby(level=0).mean().reindex(el.index)
    ch = p0.reset_index().groupby("article_id")["sales_channel_id"].apply(lambda s: ",".join(map(str, sorted(s))))
    L = pd.DataFrame({"article_id": el.index.values, "launch_date": el.values, "price": pr.values,
                      "channels": ch.reindex(el.index).values})
    ns.work = os.path.join(WORK, "selftest_holdout")
    os.makedirs(ns.work, exist_ok=True)
    sp = os.path.join(ns.work, "store_l14.parquet")
    if os.path.exists(sp):            # start clean, so the run embeds every photo again
        os.replace(sp, sp + ".old")
    ns.launches = os.path.join(ns.work, "launches.csv")
    L.to_csv(ns.launches, index=False)
    ns.data, ns.photos = data, os.path.join(CACHE, "images")
    arts = pd.read_parquet(os.path.join(data, "articles.parquet"), columns=["article_id", "department_no"]
                           ).set_index("article_id")["department_no"]
    say(f"E34 self-test (holdout): the Villoid-size replica (online, 2% of customers), {len(L)} launches first sold "
        f"{lo.date()} .. {(hi - pd.Timedelta(days=1)).date()} (the untouched Aug 2020 holdout of E30), training "
        f"launches ended 56+ days before Aug 1. Outcome: units on days 7-34; departments with 10+ launches. Seed 0.")
    runs = [("prelaunch", dict(as_of=str(lo.date()), reembed=True, network=False, no_photos=False)),
            ("default", dict(as_of="2020-08-21", reembed=False, network=False, no_photos=False)),
            ("nophoto", dict(as_of="2020-08-21", reembed=False, network=False, no_photos=True)),
            ("network", dict(as_of="2020-08-21", reembed=False, network=True, no_photos=False))]
    R = {}
    for lab, kw in runs:
        say(f"\n--- {lab} ---")
        for k, v in kw.items():
            setattr(ns, k, v)
        ns.out = os.path.join(ns.work, f"scores_{lab}.csv")
        out, S, T = score(ns, say, outcome=(7, 35))
        S["dept"] = arts.reindex(S["article_id"]).values
        R[lab] = (evaluate(S, 10), S, T)
    say("\n| run | as of | days of sales | W=0 units captured | W=1 | W=2 | W=3 | day 1-3 score | time | peak memory |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for lab, kw in runs:
        r, S, T = R[lab]
        say(f"| {lab} | {kw['as_of']} | {np.bincount(S['days_of_sales'], minlength=4).tolist()} | {r['w0_uc']:.4f} | "
            + (" | ".join(f"{r[f'w{W}_uc']:.4f}" for W in (1, 2, 3)) + f" | {r['score']:.4f}" if lab != "prelaunch"
               else "- | - | - | -") + f" | {T['total_s']:.0f}s | {T['peak_gb']:.2f} GB |")
    a0, b0 = R["prelaunch"][1]["p0"].values, R["default"][1]["p0"].values
    say(f"\npre-launch score with no sales visible (as of Aug 1, planned prices) vs with sales visible (as of Aug 21): "
        f"largest difference {np.abs(a0 - b0).max():.2e}")
    rd, rn, rw = R["default"][0], R["nophoto"][0], R["network"][0]
    say(f"photos (frozen default) vs no photos: W=0 {rd['w0_uc'] - rn['w0_uc']:+.4f}, day 1-3 score "
        f"{rd['score'] - rn['score']:+.4f}; network on top: W=0 {rw['w0_uc'] - rd['w0_uc']:+.4f}, day 1-3 "
        f"{rw['score'] - rd['score']:+.4f} ({rd['n']} scored launches, {rd['n_dept']} departments; one seed, one "
        f"window: a test that the pipeline runs end to end, not a new estimate of the value)")
    return dict(mode="holdout", R={k: v[0] for k, v in R.items()}, T={k: v[2] for k, v in R.items()},
                p0_diff=float(np.abs(a0 - b0).max()))


def selftest_brand(ns, say):
    """the new-brand path and the weekly checks on a design window (replica, launches of 2019-10-01..10-14): a random
    half of the launches whose photo was restyled for E22 becomes brand 'newbrand', with its photos shot on a pure-white
    background (the E15 white_bg embeddings, put into the shop's photo store as if embedded on upload). Scored with the
    frozen default (brand alignment on) and with --no-align. Outcome: units on days 7-55, departments with 10+ launches."""
    data = os.path.expanduser("~/.cache/hm_villoid")
    lo, hi = pd.Timestamp("2019-10-01"), pd.Timestamp("2019-10-15")
    fs, start, end, p0 = first_sales(data, price=True)
    el = fs[(fs >= start + pd.Timedelta(days=56)) & (fs >= lo) & (fs < hi)]
    z = np.load(os.path.join(HERE, ".style_cache", "2019-10-01_white_bg.npz"))
    cand = np.intersect1d(el.index.values, z["ids"])
    nb = cand[np.random.default_rng(0).random(len(cand)) < 0.5]
    pr = p0.groupby(level=0).mean().reindex(el.index)
    ch = p0.reset_index().groupby("article_id")["sales_channel_id"].apply(lambda s: ",".join(map(str, sorted(s))))
    L = pd.DataFrame({"article_id": el.index.values, "launch_date": el.values, "price": pr.values,
                      "channels": ch.reindex(el.index).values,
                      "brand": np.where(np.isin(el.index.values, nb), "newbrand", "house")})
    ns.work = os.path.join(WORK, "selftest_brand")
    os.makedirs(ns.work, exist_ok=True)
    zi = pd.Series(np.arange(len(z["ids"])), index=z["ids"])
    save_store(os.path.join(ns.work, "store_l14.parquet"), np.sort(nb).astype(np.int64),
               z["emb"][zi.reindex(np.sort(nb)).values].astype(np.float16), [f"e{j}" for j in range(768)])
    ns.launches = os.path.join(ns.work, "launches.csv")
    L.to_csv(ns.launches, index=False)
    ns.data, ns.photos, ns.reembed, ns.network, ns.no_photos, ns.house = data, "", False, False, False, ""
    ns.as_of = str((hi + pd.Timedelta(days=3)).date())
    arts = pd.read_parquet(os.path.join(data, "articles.parquet"), columns=["article_id", "department_no"]
                           ).set_index("article_id")["department_no"]
    say(f"E34 self-test (brand): replica launches first sold {lo.date()} .. {(hi - pd.Timedelta(days=1)).date()} "
        f"(design window 2), {len(L)} launches; {len(nb)} of them become 'newbrand' with white-background photos. "
        f"As of {ns.as_of} (3 days of sales). Seed 0.")
    R = {}
    for lab, no_align in (("aligned (default)", False), ("no alignment", True)):
        say(f"\n--- {lab} ---")
        ns.no_align = no_align
        ns.out = os.path.join(ns.work, f"scores_{'noalign' if no_align else 'aligned'}.csv")
        out, S, T = score(ns, say, outcome=(7, 56))
        S["dept"] = arts.reindex(S["article_id"]).values
        R[lab] = (evaluate(S, 10), out, S, T, ns.out)
    say("\n| run | newbrand share of launches | of true winners | of the picks before launch | of the picks after "
        "day 3 | flags | W=0 units captured | day 1-3 score |")
    say("|---|---|---|---|---|---|---|---|")
    for lab, (r, out, S, T, outp) in R.items():
        y = S.set_index("article_id")["y_selftest"].reindex(out["article_id"]).values
        win = np.zeros(len(out), bool)
        for _, ix in out.groupby("department_no").groups.items():
            ix = np.asarray(ix)
            win[ix[np.argsort(-y[ix], kind="stable")[:max(1, int(len(ix) * 0.10))]]] = True
        m = (out["brand"] == "newbrand").values
        flags = open(outp + ".checks.txt").read().count("FLAG")
        say(f"| {lab} | {m.mean():.1%} | {m[win].mean():.1%} | {m[out['pick_prelaunch'].values].mean():.1%} | "
            f"{m[out['pick_now'].values].mean():.1%} | {flags} | {r['w0_uc']:.4f} | {r['score']:.4f} |")
    return dict(mode="brand", R={k: v[0] for k, v in R.items()})


def selftest_newart(ns, say):
    """launches that are not in articles.parquet yet: their master rows (names, descriptions, attributes) come only
    from the launch table. Replica launches of 2019-10-01..10-14 (design window 2), scored once from the stored master
    and once from a copy of the data without those articles; the forecasts must be identical."""
    import shutil
    data = os.path.expanduser("~/.cache/hm_villoid")
    lo, hi = pd.Timestamp("2019-10-01"), pd.Timestamp("2019-10-15")
    fs, start, end, p0 = first_sales(data, price=True)
    el = fs[(fs >= start + pd.Timedelta(days=56)) & (fs >= lo) & (fs < hi)]
    pr = p0.groupby(level=0).mean().reindex(el.index)
    ch = p0.reset_index().groupby("article_id")["sales_channel_id"].apply(lambda s: ",".join(map(str, sorted(s))))
    base = pd.DataFrame({"article_id": el.index.values, "launch_date": el.values, "price": pr.values,
                         "channels": ch.reindex(el.index).values})
    art = pd.read_parquet(os.path.join(data, "articles.parquet"))
    full = base.merge(art[["article_id"] + MASTER_COLS], on="article_id", how="left")
    w = os.path.join(WORK, "selftest_newart")
    dnew = os.path.join(w, "data")
    os.makedirs(dnew, exist_ok=True)
    shutil.copyfile(os.path.join(data, "transactions.parquet"), os.path.join(dnew, "transactions.parquet"))
    art[~art["article_id"].isin(el.index)].to_parquet(os.path.join(dnew, "articles.parquet"), index=False)
    ns.photos, ns.reembed, ns.network, ns.no_photos, ns.house, ns.no_align = "", False, False, False, "", False
    ns.as_of = str((hi + pd.Timedelta(days=3)).date())
    say(f"E34 self-test (newart): {len(base)} replica launches first sold {lo.date()} .. {(hi - pd.Timedelta(days=1)).date()}"
        f", as of {ns.as_of}. Run A: stored master. Run B: the launches removed from articles.parquet, their master "
        f"columns given in the launch table.")
    S = {}
    for lab, d, L in (("A stored master", data, base), ("B master from the launch table", dnew, full)):
        say(f"\n--- {lab} ---")
        ns.work = os.path.join(w, lab[0])
        os.makedirs(ns.work, exist_ok=True)
        ns.data, ns.launches, ns.out = d, os.path.join(ns.work, "launches.csv"), os.path.join(ns.work, "scores.csv")
        L.to_csv(ns.launches, index=False)
        out, S[lab[0]], T = score(ns, say)
    a_, b_ = S["A"], S["B"]
    diff = max(float(np.abs(a_[f"p{W}"].values - b_[f"p{W}"].values).max()) for W in (0, 1, 2, 3))
    say(f"\nlargest difference of the four forecasts, A vs B: {diff:.2e} "
        + ("(identical)" if diff < 1e-9 else "(NOT identical)"))
    return dict(mode="newart", diff=diff, n=len(base))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["score", "selftest", "embed_child", "text_child", "score_child"])
    ap.add_argument("--data", default="")
    ap.add_argument("--launches", default="")
    ap.add_argument("--as-of", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--photos", default="")
    ap.add_argument("--network", action="store_true")
    ap.add_argument("--no-photos", action="store_true")
    ap.add_argument("--house", default="")
    ap.add_argument("--work", default=WORK)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reembed", action="store_true")
    ap.add_argument("--no-align", action="store_true", help="diagnostic: no brand alignment (photos and text)")
    ap.add_argument("--mode", default="holdout", choices=["holdout", "equiv", "brand", "newart"])
    ap.add_argument("--log-file", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--docs", default="")
    ap.add_argument("--cfg", default="")
    a = ap.parse_args()
    if a.what == "embed_child":
        embed_child(a.photos, a.ids, a.out)
    if a.what == "text_child":
        text_child(a.docs, a.out)
    if a.what == "score_child":
        score_child(a.cfg)
    fh = open(a.log_file, "w") if a.log_file else None

    def say(s=""):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
            fh.flush()
    if a.what == "score":
        if not (a.data and a.launches and a.as_of):
            raise SystemExit("score needs --data, --launches and --as-of")
        score(a, say)
    else:
        res = selftest(a, say)
        json.dump(res, open(os.path.join(WORK, f"selftest_{a.mode}.json"), "w"), default=float)
    os._exit(0)


if __name__ == "__main__":
    main()
