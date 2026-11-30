"""Error analysis on a pre-holdout week (default 2020-08-19..25), so it never reads the check week (08-26..) or the val
weeks. Runs hm_train.fit_predict unchanged, then breaks MAP@12 and candidate recall down by customer segment and by
candidate source.

usage: analyze.py [week_start=2020-08-19] [--log-file path]
"""
import os
import sys

import numpy as np
import pandas as pd

import hm_prepare as hp
import hm_train

args = [a for a in sys.argv[1:] if not a.startswith("--")]
WEEK = pd.Timestamp(args[0] if args else "2020-08-19")
FIRST_GUARDED = pd.Timestamp(min(hp.CHECK_WEEKS + hp.VAL_WEEKS))
assert WEEK + pd.Timedelta(days=hp.HOLDOUT_DAYS) <= FIRST_GUARDED, "analysis week overlaps check/val weeks"
log = None
if "--log-file" in sys.argv:
    log = open(sys.argv[sys.argv.index("--log-file") + 1], "w")


def out(s):
    print(s, flush=True)
    if log:
        log.write(s + "\n")
        log.flush()


tx_all = pd.read_parquet(os.path.join(hp.DATA_DIR, "transactions.parquet"))
tx_all = tx_all[tx_all["t_dat"] < FIRST_GUARDED].reset_index(drop=True)
articles = pd.read_parquet(os.path.join(hp.DATA_DIR, "articles.parquet"))
customers = pd.read_parquet(os.path.join(hp.DATA_DIR, "customers.parquet"))
he = WEEK + pd.Timedelta(days=hp.HOLDOUT_DAYS)
truth = tx_all[(tx_all["t_dat"] >= WEEK) & (tx_all["t_dat"] < he)][["cid", "article_id"]].drop_duplicates()
targets = np.sort(truth["cid"].unique()).astype(np.int32)
tx = tx_all[tx_all["t_dat"] < WEEK].reset_index(drop=True)
del tx_all
split = hp.Split(tx=tx, articles=articles, customers=customers, holdout_start=WEEK, target_customers=targets,
                 mode="val", sample=None)
hm_train.KEEP_CANDS = True
preds, _ = hm_train.fit_predict(split)
cands = hm_train.LAST_CANDS
out(f"week {WEEK.date()}  map12 {hp._map12(preds, truth):.6f}  targets {len(targets):,}")

# ---- per-customer AP and segments ----
tset = truth.groupby("cid")["article_id"].apply(set)
ap = pd.Series({c: hp._apk(s, hp._dedup12(preds.get(int(c), []))) for c, s in tset.items()}, name="ap")
seg = pd.DataFrame(index=ap.index)
h365 = tx[tx["t_dat"] >= WEEK - pd.Timedelta(days=365)]
seg["n365"] = h365.groupby("cid").size().reindex(seg.index).fillna(0)
seg["days"] = (WEEK - tx.groupby("cid")["t_dat"].max()).dt.days.reindex(seg.index)
seg["age"] = customers.set_index("cid")["age"].reindex(seg.index)
seg["n_truth"] = tset.map(len)
seg["ap"] = ap
first = tx.groupby("article_id")["t_dat"].min()


def table(col, bins, labels):
    g = pd.cut(seg[col], bins, labels=labels, right=False)
    t = seg.groupby(g, observed=False)["ap"].agg(["size", "mean"])
    t["share_of_map"] = t["size"] * t["mean"] / seg["ap"].sum()
    out(f"\nby {col}:\n" + t.to_string(float_format=lambda v: f"{v:.4f}"))


table("n365", [0, 1, 3, 6, 11, 21, 51, 1e9], ["0", "1-2", "3-5", "6-10", "11-20", "21-50", "51+"])
seg["days"] = seg["days"].fillna(9999)
table("days", [0, 8, 15, 29, 57, 113, 366, 1e9], ["<=7", "8-14", "15-28", "29-56", "57-112", "113-365", "366+/new"])
table("age", [0, 22, 26, 30, 40, 50, 60, 200], ["<22", "22-25", "26-29", "30-39", "40-49", "50-59", "60+"])
table("n_truth", [1, 2, 3, 5, 9, 1e9], ["1", "2", "3-4", "5-8", "9+"])

# ---- truth items: recall by item novelty and by source ----
t = truth.copy()
t["a_age"] = (WEEK - t["article_id"].map(first)).dt.days
t["novel"] = pd.cut(t["a_age"].fillna(-1), [-2, 0, 8, 29, 91, 1e9], labels=["never sold", "<=7d", "8-28d", "29-90d", "91d+"],
                    right=False)
srcs = [v for v in hm_train.SOURCES.values() if v in cands.columns]
cc = cands[["cid", "article_id", "score"] + srcs].copy()
cc["rank"] = cc.groupby("cid")["score"].rank(ascending=False, method="first")
t = t.merge(cc, on=["cid", "article_id"], how="left")
t["in_cands"] = t["rank"].notna()
t["in_top12"] = t["rank"] <= 12
rb = tx[["cid", "article_id"]].drop_duplicates()
rb["rebuy"] = True
t = t.merge(rb, on=["cid", "article_id"], how="left")
t["rebuy"] = t["rebuy"].fillna(False).astype(bool)
out("\ntruth items by article age: share, recall in cands, in top12\n"
    + t.groupby("novel", observed=False).agg(n=("cid", "size"), recall=("in_cands", "mean"), top12=("in_top12", "mean"))
    .assign(share=lambda d: d["n"] / d["n"].sum()).to_string(float_format=lambda v: f"{v:.4f}"))
out("\ntruth items by rebuy (customer bought it before): share, recall, top12\n"
    + t.groupby("rebuy").agg(n=("cid", "size"), recall=("in_cands", "mean"), top12=("in_top12", "mean"))
    .assign(share=lambda d: d["n"] / d["n"].sum()).to_string(float_format=lambda v: f"{v:.4f}"))
rows = []
for s in srcs:
    has = t[s].notna()
    only = has & (t[srcs].notna().sum(axis=1) == 1)
    rows.append((s, has.mean(), only.mean(), (has & t["in_top12"]).mean()))
out("\nsource: recall, recall only from this source, in top12 via it\n"
    + pd.DataFrame(rows, columns=["source", "recall", "unique", "top12"]).to_string(index=False,
                                                                                    float_format=lambda v: f"{v:.4f}"))
rk = t.loc[t["in_cands"], "rank"]
out("\nrank of found truth items: " + "  ".join(f"<= {k}: {(rk <= k).mean():.3f}" for k in (12, 24, 50, 100, 150)))
