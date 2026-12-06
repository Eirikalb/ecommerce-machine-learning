"""H&M two-stage recommender: candidates + LightGBM LambdaRank. The agent edits this file.

Starting point: the notebook baseline's candidates (repurchase, bought-together, popular) plus a small ranker.
"""
import gc
import os
import time

import scipy.sparse as sp
from scipy.sparse.linalg import svds
import numpy as np
import pandas as pd

from hm_prepare import K, SEED, run
import hm_clip
import hm_seq

NUM_THREADS = 5         # shared Mac: 4 loops overnight

N_TRAIN_WEEKS = 4
HIST_DAYS = 730         # repurchase window
PAIR_DAYS = 56          # bought-together window
EMB_DAYS = 84           # window for the customer x item matrix
EMB_K = 32              # SVD rank
N_EMB = 20              # nearest-item candidates per customer, 0 = feature only
EMB_POOL = 3000         # items eligible as embedding candidates (top by decayed popularity)
CF_TAU = 14.0           # ItemCF decay (days) of the co-purchase weight
N_POP = 40          # popular candidates per customer
NEG_FRAC = 0.2        # share of negatives kept in training
WEEK_DECAY = 0.75
RANKER_BAGS = 2       # rankers on disjoint NEG_FRAC negative samples (same positives), scores summed      # ranker sample weight per label week: WEEK_DECAY ** (weeks back - 1)
N_PARTNERS = 5          # bought-together partners per history article

N_POP_AGE = 30
N_PC = 6                # same product_code variants per recent history article
PC_DAYS = 56            # history articles whose variants are added
N_TREND = 20            # trending candidates (last week vs the 4 before), 0 = off
N_PT = 0                # popular items within each of the customer's top product types, 0 = off
N_TOP_PT = 2            # how many of the customer's top product types
USE_SEQ = True          # SASRec customer state: seq_score feature for every candidate
SEQ_MODELS = 4    # SASRec seeds SEED, SEED+1, ...; seq_score = sum of their scores
N_SEQ = 40         # SASRec nearest items from the top SEQ_POOL by decayed popularity, 0 = feature only
SEQ_POOL = 8000
USE_SEQ_CONF = False   # customer-level SASRec confidence: top-1 minus 12th pool score, softmax entropy over the pool
USE_CLIP = False        # CLIP customer taste vector: clip_cos feature
N_CLIP = 0              # CLIP nearest new items (first sold within CLIP_NEW_DAYS), 0 = feature only
CLIP_NEW_DAYS = 14
tx = art = cust_age = cust_bucket = art_pc = None
KEEP_CANDS = False
LAST_CANDS = None
MEM_TRACE = False       # peak-RSS prints inside week_candidates (mem_probe.py turns it on)
# per-run cache of sampled training weeks, one folder per checkout so two loops in two worktrees never share it
PART_DIR = os.path.expanduser("~/.cache/hm/train_parts_" + __import__("hashlib").md5(
    os.path.dirname(os.path.abspath(__file__)).encode()).hexdigest()[:8])
_part_cache = {}                                           # label week start -> parquet path (this process only)


def setup(split):
    global tx, art, cust_age, cust_bucket, art_pc
    HS = split.holdout_start
    cols = ["t_dat", "cid", "article_id", "price", "sales_channel_id"]
    keep = split.tx["t_dat"] >= HS - pd.Timedelta(days=7 * N_TRAIN_WEEKS + max(112, HIST_DAYS))
    if bool(keep.all()) and list(split.tx.columns) == cols:
        tx = split.tx.reset_index(drop=True)      # the window keeps every row: share the harness's frame, no copy
    else:
        tx = split.tx[keep][cols].reset_index(drop=True)
    del keep
    if not tx["t_dat"].is_monotonic_increasing:   # week_candidates slices it by date
        tx = tx.sort_values("t_dat", kind="stable").reset_index(drop=True)
    art = split.articles.set_index("article_id")[["product_type_no", "index_group_no", "garment_group_no",
                                                  "colour_group_code", "department_no"]].astype("int32")
    cust_age = split.customers.set_index("cid")["age"].astype("float32")
    cust_bucket = pd.cut(cust_age, [0, 22, 26, 30, 40, 50, 60, 200], labels=False).fillna(7).astype("int8")
    art_pc = split.articles.set_index("article_id")["product_code"].astype("int32")


def item_embeddings(past, t0):
    """Truncated SVD of the decayed customer x item matrix over EMB_DAYS. Its right singular vectors are the
    eigenvectors of the item x item co-purchase matrix X^T X. Returns (item index, L2-normalised item vectors)."""
    win = past[past["t_dat"] >= t0 - pd.Timedelta(days=EMB_DAYS)]
    g = win.groupby(["cid", "article_id"])["t_dat"].max().reset_index()
    g["w"] = np.exp(-(t0 - g["t_dat"]).dt.days.to_numpy() / 30.0).astype("float32")
    ci, cu = pd.factorize(g["cid"])
    ai, au = pd.factorize(g["article_id"])
    X = sp.csr_matrix((g["w"].to_numpy(), (ci, ai)), shape=(len(cu), len(au)), dtype=np.float32)
    del g, win
    _, sv, vt = svds(X, k=EMB_K, random_state=SEED)
    V = (vt.T * np.sqrt(sv)).astype("float32")
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    return pd.Index(au), V


def week_candidates(t0, customers, seqm=None):
    """Candidates + features for customers, for the week starting t0, from transactions strictly before t0.
    seqm must be fitted only on data before t0."""
    t_wc = time.monotonic()
    past = tx.iloc[:int(np.searchsorted(tx["t_dat"].to_numpy(), np.datetime64(t0), side="left"))]   # sorted: a slice, not a copy
    cset = pd.Index(customers)

    # repurchase
    hist = past[(past["t_dat"] >= t0 - pd.Timedelta(days=HIST_DAYS)) & past["cid"].isin(cset)]
    rep = (hist.groupby(["cid", "article_id"]).agg(last=("t_dat", "max"), rep_n=("t_dat", "size")).reset_index())
    rep["rep_days"] = ((t0 - rep["last"]).dt.days).astype("float32")
    rep = rep.sort_values(["cid", "last", "rep_n"], ascending=[True, False, False])
    rep["rep_rank"] = rep.groupby("cid").cumcount().astype("float32")
    rep = rep.drop(columns="last")
    rep["rep_n"] = rep["rep_n"].astype("float32")

    # SVD embeddings: customer vector = recency-weighted mean of their items' vectors
    items, V = item_embeddings(past, t0)
    rv = rep[rep["article_id"].isin(items)]
    rw = np.exp(-rv["rep_days"].to_numpy() / 60.0).astype("float32")
    ucode, uidx = np.unique(rv["cid"].to_numpy(), return_inverse=True)
    U = np.zeros((len(ucode), EMB_K), dtype="float32")
    np.add.at(U, uidx, V[items.get_indexer(rv["article_id"].to_numpy())] * rw[:, None])
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    cust_row = pd.Series(np.arange(len(ucode)), index=ucode)
    del rv, rw, uidx

    # ItemCF: time-decayed co-purchase similarity, customer score = sum sim(i, j) * recency(i)
    r = past[past["t_dat"] >= t0 - pd.Timedelta(days=PAIR_DAYS)].groupby(["cid", "article_id"])["t_dat"].max().reset_index()
    sizes = r.groupby("cid")["article_id"].transform("size")
    r = r[(sizes > 1) & (sizes <= 30)]
    r["d"] = (t0 - r["t_dat"]).dt.days.astype("int16")
    pairs = r[["cid", "article_id", "d"]].merge(r[["cid", "article_id", "d"]], on="cid", suffixes=("", "_o"))
    pairs = pairs[pairs["article_id"] != pairs["article_id_o"]]
    pairs["w"] = np.exp(-np.minimum(pairs["d"].to_numpy(), pairs["d_o"].to_numpy()) / CF_TAU).astype("float32")
    pc = pairs.groupby(["article_id", "article_id_o"]).agg(pair_n=("w", "size"), pair_w=("w", "sum")).reset_index()
    del pairs, r
    pc = pc[pc["pair_n"] >= 3].sort_values(["article_id", "pair_w"], ascending=[True, False])
    pc = pc.groupby("article_id").head(N_PARTNERS)
    bt = rep[["cid", "article_id", "rep_days"]].merge(pc, on="article_id")
    bt["cf"] = (bt["pair_w"] * np.exp(-bt["rep_days"] / 60.0)).astype("float32")
    bt = (bt.drop(columns="article_id").rename(columns={"article_id_o": "article_id"})
            .groupby(["cid", "article_id"], as_index=False).agg(pair_n=("pair_n", "max"), cf=("cf", "sum")))
    bt["pair_n"] = bt["pair_n"].astype("float32")

    # popular last week
    lw = past[past["t_dat"] >= t0 - pd.Timedelta(days=7)]
    pop_counts = lw["article_id"].value_counts()
    p4 = past[past["t_dat"] >= t0 - pd.Timedelta(days=28)]
    adec = pd.Series(1.0 / ((t0 - p4["t_dat"]).dt.days.to_numpy() + 1.0), index=p4["article_id"].to_numpy()).groupby(level=0).sum()
    del p4
    popular = adec.sort_values(ascending=False).index[:N_POP].to_numpy()
    pop = pd.DataFrame({"cid": np.repeat(cset.to_numpy(), len(popular)),
                        "article_id": np.tile(popular, len(cset)),
                        "pop_rank": np.tile(np.arange(len(popular), dtype="float32"), len(cset))})

    # other variants (same product_code) of recently bought articles, by sales in the last 4 weeks
    s4 = past[past["t_dat"] >= t0 - pd.Timedelta(days=28)]["article_id"].value_counts().rename("pc_n").reset_index()
    s4["pc"] = s4["article_id"].map(art_pc).to_numpy()
    s4 = s4.sort_values(["pc", "pc_n"], ascending=[True, False]).groupby("pc").head(N_PC + 1)
    rh = rep[rep["rep_days"] <= PC_DAYS][["cid", "article_id"]]
    rh = rh.assign(pc=rh["article_id"].map(art_pc).to_numpy())[["cid", "pc"]].drop_duplicates()
    pcv = rh.merge(s4, on="pc")[["cid", "article_id", "pc_n"]].groupby(["cid", "article_id"], as_index=False)["pc_n"].max()
    pcv["pc_n"] = pcv["pc_n"].astype("float32")
    del s4, rh

    # popular last week within the customer's age bucket
    p4 = past[past["t_dat"] >= t0 - pd.Timedelta(days=28)]
    lwb = pd.DataFrame({"article_id": p4["article_id"].to_numpy(), "b": p4["cid"].map(cust_bucket).to_numpy(),
                        "n": 1.0 / ((t0 - p4["t_dat"]).dt.days.to_numpy() + 1.0)})
    del p4
    ab = lwb.groupby(["b", "article_id"])["n"].sum().reset_index().sort_values(["b", "n"], ascending=[True, False])
    ab["pop_age_rank"] = ab.groupby("b").cumcount().astype("float32")
    ab = ab[ab["pop_age_rank"] < N_POP_AGE][["b", "article_id", "pop_age_rank"]]
    pa = pd.DataFrame({"cid": cset.to_numpy(), "b": cust_bucket.reindex(cset).fillna(7).astype("int8").to_numpy()})
    pa = pa.merge(ab, on="b").drop(columns="b")

    parts = [bt, pop, pa, pcv]

    # trending: last week vs the 4 weeks before
    if N_TREND:
        prev = past[(past["t_dat"] >= t0 - pd.Timedelta(days=35)) & (past["t_dat"] < t0 - pd.Timedelta(days=7))]
        pv = prev["article_id"].value_counts() / 4.0
        tr = pd.DataFrame({"n1": pop_counts})
        tr["prev"] = pv.reindex(tr.index).fillna(0).to_numpy()
        tr = tr[tr["n1"] >= 30]
        tr["ratio"] = tr["n1"] / (tr["prev"] + 5.0)
        trending = tr.sort_values("ratio", ascending=False).index[:N_TREND].to_numpy()
        parts.append(pd.DataFrame({"cid": np.repeat(cset.to_numpy(), len(trending)),
                                   "article_id": np.tile(trending, len(cset)),
                                   "trend_rank": np.tile(np.arange(len(trending), dtype="float32"), len(cset))}))
        del prev, pv, tr

    # popular within the customer's top product types
    if N_PT:
        hp = pd.DataFrame({"cid": hist["cid"].to_numpy(),
                           "pt": art["product_type_no"].reindex(hist["article_id"].to_numpy()).to_numpy()})
        top_pt = (hp.groupby(["cid", "pt"]).size().rename("n").reset_index()
                    .sort_values(["cid", "n"], ascending=[True, False]).groupby("cid").head(N_TOP_PT)[["cid", "pt"]])
        ap = pd.DataFrame({"article_id": adec.index.to_numpy(), "d": adec.to_numpy()})
        ap["pt"] = art["product_type_no"].reindex(ap["article_id"].to_numpy()).to_numpy()
        ap = ap.sort_values(["pt", "d"], ascending=[True, False])
        ap["pt_rank"] = ap.groupby("pt").cumcount().astype("float32")
        ap = ap[ap["pt_rank"] < N_PT][["pt", "article_id", "pt_rank"]]
        ptc = top_pt.merge(ap, on="pt").drop(columns="pt").groupby(["cid", "article_id"], as_index=False)["pt_rank"].min()
        parts.append(ptc)
        del hp, top_pt, ap

    if N_EMB:
        pool = adec.sort_values(ascending=False).index[:EMB_POOL]
        pool = pool[pool.isin(items)]
        P = V[items.get_indexer(pool)]
        out_c, out_a, out_r = [], [], []
        for st in range(0, len(ucode), 20000):
            sc = U[st:st + 20000] @ P.T
            top = np.argpartition(-sc, N_EMB, axis=1)[:, :N_EMB]
            ts = np.take_along_axis(sc, top, axis=1)
            order = np.argsort(-ts, axis=1)
            top = np.take_along_axis(top, order, axis=1)
            out_c.append(np.repeat(ucode[st:st + 20000], N_EMB))
            out_a.append(pool.to_numpy()[top].ravel())
            out_r.append(np.tile(np.arange(N_EMB, dtype="float32"), len(top)))
        parts.append(pd.DataFrame({"cid": np.concatenate(out_c).astype("int32"),
                                   "article_id": np.concatenate(out_a).astype("int32"),
                                   "emb_rank": np.concatenate(out_r)}))
        del pool, P, out_c, out_a, out_r

    if USE_SEQ and seqm is not None:
        s_row, s_H = seqm.customer_vectors(cset.to_numpy(), t0)
        s_E = seqm.item_matrix()
        if N_SEQ:
            parts.append(seqm.nearest(s_row, s_H, s_E, adec.sort_values(ascending=False).index[:SEQ_POOL].to_numpy(),
                                      N_SEQ))
    first = past.groupby("article_id")["t_dat"].min()
    if USE_CLIP:
        c_row, c_U = hm_clip.customer_vectors(rep)
        if N_CLIP:
            new = first[first >= t0 - pd.Timedelta(days=CLIP_NEW_DAYS)].index
            newpool = adec[adec.index.isin(new)].sort_values(ascending=False).index[:1000].to_numpy()
            parts.append(hm_clip.nearest(c_row, c_U, newpool, N_CLIP))

    # outer union of the sources on (cid, article_id). Each source has unique keys and its own columns, so scattering
    # every source's columns into the sorted union of keys equals the old concat + groupby(first), at a fraction of
    # the memory (that step peaked at 7.2 GB allocated); rows come out sorted by (cid, article_id)
    if MEM_TRACE:
        _mem("wc: sources built")
    srcs = [rep] + parts
    del rep, bt, pop, pa, pcv, parts
    keyed = [(q["cid"].to_numpy().astype(np.int64) << 30) | q["article_id"].to_numpy().astype(np.int64) for q in srcs]
    keys = np.unique(np.concatenate(keyed))
    cols = {"cid": (keys >> 30).astype("int32"), "article_id": (keys & ((1 << 30) - 1)).astype("int32")}
    for q, kq in zip(srcs, keyed):
        pos = np.searchsorted(keys, kq)
        for col in q.columns:
            if col in ("cid", "article_id"):
                continue
            v = np.full(len(keys), np.nan, dtype="float32")
            v[pos] = q[col].to_numpy(dtype="float32")
            cols[col] = v
        del pos
    del srcs, keyed, keys
    c = pd.DataFrame(cols)
    del cols
    for v in SOURCES.values():
        if v not in c.columns:
            c[v] = np.float32(np.nan)
    ri = cust_row.reindex(c["cid"].to_numpy()).to_numpy()
    ii = items.get_indexer(c["article_id"].to_numpy())
    ok = ~np.isnan(ri) & (ii >= 0)
    cos = np.full(len(c), np.nan, dtype="float32")
    for st in range(0, len(c), 1_000_000):      # chunked: gathering all rows at once was 2 x 2.1 GB
        o = np.flatnonzero(ok[st:st + 1_000_000]) + st
        cos[o] = np.einsum("ij,ij->i", U[ri[o].astype(int)], V[ii[o]])
    c["emb_cos"] = cos
    del ri, ii, ok, cos, U, V, items, cust_row, ucode
    cid_arr, aid_arr = c["cid"].to_numpy(), c["article_id"].to_numpy()
    if USE_SEQ and seqm is not None:
        c["seq_score"] = seqm.scores(cid_arr, aid_arr, s_row, s_H, s_E)
        if USE_SEQ_CONF and N_SEQ:
            for k in ("c_seq_margin", "c_seq_entropy"):
                c[k] = c["cid"].map(seqm.last_conf[k]).astype("float32")
        del s_row, s_H, s_E
    else:
        c["seq_score"] = np.float32(np.nan)
    for k in ("c_seq_margin", "c_seq_entropy"):
        if k not in c.columns:
            c[k] = np.float32(np.nan)
    # relative to the customer's other candidates (the scale of a dot product varies per customer)
    g = c.groupby("cid")["seq_score"]
    c["seq_rel"] = (c["seq_score"] - g.transform("max")).astype("float32")
    del g
    if USE_CLIP:
        c["clip_cos"] = hm_clip.pair_cos(cid_arr, aid_arr, c_row, c_U)
        del c_row, c_U
    else:
        c["clip_cos"] = np.float32(np.nan)
    del cid_arr, aid_arr

    if MEM_TRACE:
        _mem("wc: merged + seq/emb features")
    # article features
    a1 = pop_counts.rename("a_n1w").astype("float32")
    a4 = past[past["t_dat"] >= t0 - pd.Timedelta(days=28)]["article_id"].value_counts().rename("a_n4w").astype("float32")
    # column assignments instead of DataFrame.join, which copies the whole (~3 GB) frame each time
    c["a_n1w"] = c["article_id"].map(a1).fillna(0).astype("float32")
    c["a_n4w"] = c["article_id"].map(a4).fillna(0).astype("float32")
    for col in art.columns:
        c[col] = art[col].reindex(c["article_id"].to_numpy()).to_numpy()
    c["a_age"] = (t0 - c["article_id"].map(first)).dt.days.astype("float32")
    c["a_dec"] = c["article_id"].map(adec).fillna(0).astype("float32")
    del adec
    c["a_trend"] = (c["a_n1w"] / (c["a_n4w"] / 4 + 1)).astype("float32")
    aprice = past[past["t_dat"] >= t0 - pd.Timedelta(days=28)].groupby("article_id")["price"].mean()
    c["a_price"] = c["article_id"].map(aprice).astype("float32")

    if MEM_TRACE:
        _mem("wc: article features")
    # customer features
    cn = hist.groupby("cid").size().rename("c_n6w").astype("float32")
    c["c_n6w"] = c["cid"].map(cn).fillna(0).astype("float32")
    c["c_age"] = c["cid"].map(cust_age).astype("float32")
    for col, nm in (("product_type_no", "c_pt_share"), ("department_no", "c_dep_share"),
                     ("colour_group_code", "c_col_share"), ("garment_group_no", "c_gg_share")):
        hc = pd.DataFrame({"cid": hist["cid"].to_numpy(), col: art[col].reindex(hist["article_id"].to_numpy()).to_numpy()})
        sh = hc.groupby(["cid", col]).size() / hc.groupby("cid").size().reindex(hc.groupby(["cid", col]).size().index.get_level_values(0)).to_numpy()
        # lookup by int64 key (cid, value + 1) instead of a 16M-row MultiIndex reindex; same values
        sk = (sh.index.get_level_values(0).to_numpy().astype(np.int64) << 20) + sh.index.get_level_values(1).to_numpy().astype(np.int64) + 1
        so = np.argsort(sk)
        sk, sv = sk[so], sh.to_numpy()[so]
        ck = (c["cid"].to_numpy().astype(np.int64) << 20) + c[col].to_numpy().astype(np.int64) + 1
        pos = np.minimum(np.searchsorted(sk, ck), len(sk) - 1)
        c[nm] = np.where(sk[pos] == ck, sv[pos], 0.0).astype("float32")
        del hc, sh, sk, so, sv, ck, pos
    cg = hist.groupby("cid").agg(c_price=("price", "mean"), c_last=("t_dat", "max"))
    c["c_price"] = c["cid"].map(cg["c_price"]).astype("float32")
    c["c_days"] = (t0 - c["cid"].map(cg["c_last"])).dt.days.astype("float32")
    c["price_ratio"] = (c["a_price"] / c["c_price"]).astype("float32")
    on = (hist["sales_channel_id"] == 2).astype("float32")
    c["c_online"] = c["cid"].map(on.groupby(hist["cid"].to_numpy()).mean()).astype("float32")
    p8 = past[past["t_dat"] >= t0 - pd.Timedelta(days=56)]
    c["a_online"] = c["article_id"].map((p8["sales_channel_id"] == 2).groupby(p8["article_id"].to_numpy()).mean()).astype("float32")
    lwp = past[past["t_dat"] >= t0 - pd.Timedelta(days=7)].groupby("article_id")["price"].mean()
    c["a_disc"] = (c["article_id"].map(lwp) / c["article_id"].map(p8.groupby("article_id")["price"].mean())).astype("float32")
    del on, p8, lwp
    ca = hist.groupby(["cid", "article_id"]).size()
    c["c_rebuy"] = c["cid"].map(((ca - 1).groupby(level=0).sum() / ca.groupby(level=0).sum())).astype("float32")
    del ca
    r12 = past[past["t_dat"] >= t0 - pd.Timedelta(days=84)][["cid", "article_id"]]
    bage = (r12.assign(age=r12["cid"].map(cust_age).to_numpy()).groupby("article_id")["age"].agg(["mean", "std"]))
    c["a_bage"] = c["article_id"].map(bage["mean"]).astype("float32")
    c["age_z"] = ((c["c_age"] - c["a_bage"]) / (c["article_id"].map(bage["std"]) + 1)).astype("float32")
    del r12, bage
    if MEM_TRACE:
        _mem("wc: customer features")
    print(f"  candidates {t0.date()}: {len(c):,} rows in {time.monotonic() - t_wc:.0f}s", flush=True)
    if not c["cid"].is_monotonic_increasing:      # already sorted by (cid, article_id): skip the 3 GB copy
        c = c.sort_values("cid", kind="stable").reset_index(drop=True)
    return c, popular


SOURCES = {"rep": "rep_rank", "pair": "pair_n", "pop": "pop_rank", "pop_age": "pop_age_rank", "pc": "pc_n",
           "trend": "trend_rank", "pt": "pt_rank", "emb": "emb_rank", "seq": "seq_rank", "clip": "clip_rank"}
FEATS = ["rep_n", "rep_days", "rep_rank", "pair_n", "cf", "pop_rank", "pop_age_rank", "pc_n", "trend_rank", "pt_rank", "emb_rank", "emb_cos",
         "seq_rank", "seq_score", "seq_rel", "clip_rank", "clip_cos", "a_n1w", "a_n4w", "c_n6w", "c_age", "c_pt_share", "c_dep_share", "c_col_share", "c_gg_share",
         "a_age", "a_dec", "a_trend", "a_price", "c_price", "c_days", "price_ratio", "c_online", "a_online", "a_disc", "c_rebuy", "a_bage", "age_z",
         "product_type_no", "index_group_no", "garment_group_no", "colour_group_code", "department_no"]
if USE_SEQ_CONF:   # appended only when on: an all-NaN column would still shift colsample's random draws
    FEATS = FEATS + ["c_seq_margin", "c_seq_entropy"]

def _mem(tag):
    """Peak RSS of this process so far (macOS ru_maxrss is in bytes), to see which stage sets the peak."""
    import resource
    print(f"  mem {tag}: peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB", flush=True)


def fit_predict(split):
    global tx, LAST_CANDS
    import lightgbm as lgb   # lazy: the spawned seq worker re-imports this module and must not load libomp twice
    setup(split)
    HS = split.holdout_start
    # ---- training data: label weeks before HS ----
    part_paths = []          # (weeks back, parquet path) of this holdout's sampled training weeks
    # oldest label week first, so the sequence model can be rolled forward one week at a time
    seqm = None
    if USE_SEQ:
        # SASRec seeds are fixed (42, 43, ...) so HM_SEED only changes the ranker and its negative samples
        seqm = hm_seq.client(split.articles["article_id"].to_numpy(), [42 + k for k in range(SEQ_MODELS)])
        seqm.set_holdout(HS)
        seqm.model_at(HS - pd.Timedelta(days=7 * N_TRAIN_WEEKS))
    if not _part_cache and os.path.isdir(PART_DIR):       # first holdout of this run: drop earlier runs' files
        for f in os.listdir(PART_DIR):
            if f.endswith(".parquet"):
                os.remove(os.path.join(PART_DIR, f))
    for w in range(N_TRAIN_WEEKS, 0, -1):
        t0 = HS - pd.Timedelta(days=7 * w)
        if split.sample is None and t0 in _part_cache:
            # same label week as in an earlier holdout of this run: same buyers, history and seq snapshot
            if seqm is not None:
                seqm.step_week(t0)
            part_paths.append((w, _part_cache[t0]))
            print(f"  train week {w}: cached from an earlier holdout", flush=True)
            continue
        lab = tx[(tx["t_dat"] >= t0) & (tx["t_dat"] < t0 + pd.Timedelta(days=7))][["cid", "article_id"]].drop_duplicates()
        if split.sample is not None:
            lab = lab[split.sample[lab["cid"].to_numpy()]]
        c, _ = week_candidates(t0, lab["cid"].unique(), seqm)
        if seqm is not None:
            seqm.step_week(t0)
        # labels by key lookup (c is sorted by (cid, article_id)); same as the old left merge without copying c
        ck = (c["cid"].to_numpy().astype(np.int64) << 30) | c["article_id"].to_numpy().astype(np.int64)
        lk = np.unique((lab["cid"].to_numpy().astype(np.int64) << 30) | lab["article_id"].to_numpy().astype(np.int64))
        y = np.isin(ck, lk).astype("int8")
        del ck, lk
        c["y"] = y
        if w == 1:
            pos = c[c["y"] == 1]
            src = {k: v for k, v in SOURCES.items() if v in c.columns}
            msg = "  ".join(f"{k} {pos[v].notna().sum() / len(lab):.4f}/{c[v].notna().sum() / c['cid'].nunique():.0f}"
                            for k, v in src.items())
            print(f"  sources (recall/cands per cust) wk1: all {len(pos) / len(lab):.4f}/{len(c) / c['cid'].nunique():.0f}  {msg}",
                  flush=True)
            del pos
        # only customers with a positive; seeded by the label week's date, so the sample is the same whichever
        # holdout builds it. RANKER_BAGS disjoint negative samples of NEG_FRAC each; positives are in every bag (-1).
        cids = c["cid"].to_numpy()
        hp = np.isin(cids, np.unique(cids[y == 1]))
        u = np.random.default_rng(SEED + t0.toordinal()).random(int(hp.sum()))
        keep = (y[hp] == 1) | (u < NEG_FRAC * RANKER_BAGS)
        idx = np.flatnonzero(hp)[keep]
        bag = np.where(y[idx] == 1, -1, (u[keep] / NEG_FRAC).astype("int8")).astype("int8")
        del cids, hp, u, keep, y
        c = c.iloc[idx][["cid", "y"] + FEATS]          # one copy, of the sampled rows only
        c["bag"] = bag
        os.makedirs(PART_DIR, exist_ok=True)
        p = os.path.join(PART_DIR, f"{os.getpid()}_{t0.date()}.parquet")
        c.to_parquet(p)
        part_paths.append((w, p))
        if split.sample is None:
            _part_cache[t0] = p
        print(f"  train week {w}: {len(c):,} rows, pos rate {c['y'].mean():.4f}", flush=True)
        del c, lab, idx, bag
        gc.collect()
    _mem("train parts built")
    rankers = []
    for b in range(RANKER_BAGS):
        # this bag's rows only, read back from the parts (the old code held both bags plus copies in memory)
        frames = []
        for w, p in part_paths:
            f = pd.read_parquet(p, filters=[("bag", "in", [-1, b])])
            f["week"] = np.int8(w)
            frames.append(f)
        tb = pd.concat(frames, ignore_index=True).sort_values(["week", "cid"], kind="stable")
        del frames
        groups = tb.groupby(["week", "cid"], sort=False).size().to_numpy()
        wts = (WEEK_DECAY ** (tb["week"].to_numpy() - 1)).astype("float32")   # older label weeks count less
        yb = tb["y"].to_numpy()
        X = tb[FEATS].to_numpy(dtype=np.float32)       # float32 matrix: pandas input became a float64 copy
        n_rows = len(tb)
        del tb
        gc.collect()
        ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=63,
                                min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                eval_at=[12], num_threads=NUM_THREADS, seed=SEED + b, deterministic=True, verbose=-1)
        t_fit = time.monotonic()
        ranker.fit(X, yb, group=groups, sample_weight=wts, feature_name=FEATS)
        print(f"  ranker fit (bag {b}): {n_rows:,} rows in {time.monotonic() - t_fit:.0f}s", flush=True)
        rankers.append(ranker)
        del X, yb, wts, groups
        gc.collect()
    imp = pd.Series(rankers[0].booster_.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
    print("  top gain:", "  ".join(f"{k} {v / imp.sum():.3f}" for k, v in imp.head(12).items()), flush=True)
    oldest = HS - pd.Timedelta(days=7 * N_TRAIN_WEEKS)    # later holdouts never use this label week again
    if oldest in _part_cache:
        os.remove(_part_cache.pop(oldest))
    if split.sample is not None:                          # screening parts are never reused
        for _, p in part_paths:
            if os.path.exists(p):
                os.remove(p)
    gc.collect()

    # ---- inference ----
    _mem("rankers fitted")
    cands, popular = week_candidates(HS, split.target_customers, seqm)
    _mem("inference candidates")
    if seqm is not None:
        print(f"  seq worker peak rss {seqm.child_rss_gb():.2f} GB", flush=True)
    # predict in float32 chunks (predicting the whole frame made a float64 copy of it), rankers summed in order
    score = np.zeros(len(cands), dtype="float32")
    for st in range(0, len(cands), 1_000_000):
        Xc = cands.iloc[st:st + 1_000_000][FEATS].to_numpy(dtype=np.float32)
        for ranker in rankers:
            score[st:st + 1_000_000] += ranker.predict(Xc, num_threads=NUM_THREADS).astype("float32")
        del Xc
    _mem("predicted")
    small = pd.DataFrame({"cid": cands["cid"].to_numpy(), "article_id": cands["article_id"].to_numpy(), "score": score})
    if KEEP_CANDS:   # analyze.py only
        cands["score"] = score
        LAST_CANDS = cands
    del cands, score
    gc.collect()
    small = small.sort_values(["cid", "score"], ascending=[True, False])
    top = small.groupby("cid").head(K)
    lists = top.groupby("cid")["article_id"].apply(list).to_dict()
    pop12 = popular[:K].tolist()
    preds = {}
    for cid in split.target_customers:
        lst = lists.get(int(cid), [])
        if len(lst) < K:
            lst = lst + [a for a in pop12 if a not in lst]
        preds[int(cid)] = lst[:K]

    return preds, small[["cid", "article_id"]]


if __name__ == "__main__":
    run(fit_predict)
