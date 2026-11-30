"""E138: likely stock-outs on full H&M, and an uncensored weekly demand profile for each affected launch.

Usage: python censor_build.py <out csv> <out markdown> <full H&M data dir> [first launch day] [last launch day]
For every article that launches (first sale) between the two dates (default 2019-04-01 .. 2020-08-31):
  s_u   its own sales in life week u (u = 0 launch week, 1..7 = the outcome weeks 2-8, days 7-55)
  sib_u the other colours of the same product_code over the same calendar days
A stock-out starts in outcome week t (1..7) when
  - the pre-drop rate pre = mean(s_{t-2}, s_{t-1}) (s_0 for t = 1) is at least MIN_PRE units a week (strong weeks),
  - s_t <= DROP x pre (near zero, abruptly),
  - the siblings keep selling: sib_t >= SIB_KEEP x their own pre-drop rate, which is at least MIN_SIB a week.
The out weeks run from t while s_u <= 0.5 x pre (until a restock brings sales back). Uncensored demand in an out week:
max(s_u, min(pre, pre x sib_u / sib_pre)), the pre-drop rate carried forward along the siblings' trend, capped at the
pre-drop rate. A launch's uncensored weeks 1-7 total is capped at CAP x its realised total. Outcome: one row per
launch with realised s1..s7 and uncensored u1..u7 (affected launches only), plus summary shares.
"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT, MD, DATA = sys.argv[1:4]
LO = pd.Timestamp(sys.argv[4] if len(sys.argv) > 4 else "2019-04-01")
HI = pd.Timestamp(sys.argv[5] if len(sys.argv) > 5 else "2020-08-31")
MIN_PRE, DROP, SIB_KEEP, MIN_SIB, CAP = 10.0, 0.15, 0.5, 5.0, 2.0
if len(sys.argv) > 6:                        # loose variant: drop share, minimum pre-drop rate, cap
    DROP, MIN_PRE, CAP = float(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8])
D0 = np.datetime64("2018-09-20")

tb = pq.read_table(os.path.join(DATA, "transactions.parquet"), columns=["t_dat", "article_id"])
day = (tb.column("t_dat").to_numpy().astype("datetime64[D]") - D0).astype(np.int32)
aid = tb.column("article_id").to_numpy()
del tb
ND = int(day.max()) + 1
art = pd.read_parquet(os.path.join(DATA, "articles.parquet"), columns=["article_id", "product_code"])
apos = pd.Index(art["article_id"].values)
pos = apos.get_indexer(aid)
pcs, pc_of = np.unique(art["product_code"].values, return_inverse=True)
pc_tx = pc_of[pos].astype(np.int64)
# daily sales per product_code, cumulative over days (row-wise, padded with a 0 column)
M = np.bincount(pc_tx * ND + day, minlength=len(pcs) * ND).reshape(len(pcs), ND).astype(np.int32)
C = np.zeros((len(pcs), ND + 1), np.int32)
np.cumsum(M, axis=1, out=C[:, 1:])
del M
fd = np.full(len(apos), np.iinfo(np.int32).max, np.int64)
np.minimum.at(fd, pos, day)
lo, hi = int((np.datetime64(LO.date()) - D0).astype(int)), int((np.datetime64(HI.date()) - D0).astype(int))
tgt = np.where((fd >= lo) & (fd <= hi))[0]
tix = np.full(len(apos), -1, np.int64)
tix[tgt] = np.arange(len(tgt))
rel = day - fd[pos]
m = (tix[pos] >= 0) & (rel >= 0) & (rel < 56)
S = np.bincount(tix[pos][m] * 8 + rel[m] // 7, minlength=len(tgt) * 8).reshape(len(tgt), 8).astype(float)
del day, aid, pos, pc_tx, rel, m
f = fd[tgt]
p = pc_of[tgt]
SIB = np.zeros((len(tgt), 8))
for u in range(8):
    a, b = np.clip(f + 7 * u, 0, ND), np.clip(f + 7 * u + 7, 0, ND)
    SIB[:, u] = (C[p, b] - C[p, a]) - S[:, u]
U = S.copy()
start = np.zeros(len(tgt), int)
for t in range(1, 8):
    pre = S[:, 0] if t == 1 else S[:, t - 2:t].mean(1)
    spre = SIB[:, 0] if t == 1 else SIB[:, t - 2:t].mean(1)
    hit = (start == 0) & (pre >= MIN_PRE) & (S[:, t] <= DROP * pre) & (spre >= MIN_SIB) & (SIB[:, t] >= SIB_KEEP * spre)
    for i in np.where(hit)[0]:
        start[i] = t
        for u in range(t, 8):
            if u > t and S[i, u] > 0.5 * pre[i]:
                break
            U[i, u] = max(S[i, u], min(pre[i], pre[i] * SIB[i, u] / max(spre[i], 1e-9)))
real, unc = S[:, 1:].sum(1), U[:, 1:].sum(1)
over = unc > CAP * np.maximum(real, 1e-9)
for i in np.where(over & (start > 0))[0]:
    add = U[i, 1:] - S[i, 1:]
    U[i, 1:] = S[i, 1:] + add * (CAP * real[i] - real[i]) / add.sum()
unc = U[:, 1:].sum(1)
aff = (start > 0) & (real > 0)
out = pd.DataFrame({"article_id": apos[tgt][aff], "start": start[aff]})
for u in range(1, 8):
    out[f"s{u}"] = S[aff, u]
    out[f"u{u}"] = U[aff, u]
out.to_csv(OUT, index=False)
sold = real > 0
lines = ["# E138: likely stock-outs on full H&M", "",
         f"Launches with a first sale {LO.date()} .. {HI.date()} and outcome-week sales: {sold.sum()}. Rule: weekly sales "
         f"drop to <= {DROP:.0%} of the two weeks before (>= {MIN_PRE:.0f} a week) while the other colours keep >= "
         f"{SIB_KEEP:.0%} of their rate (>= {MIN_SIB:.0f} a week); out weeks carry the pre-drop rate along the siblings' "
         f"trend, capped at that rate; total capped at {CAP:.0f}x realised.", "",
         "| | value |", "|---|---|",
         f"| launches with a likely stock-out | {aff.sum()} ({100 * aff.sum() / sold.sum():.1f}% of launches) |",
         f"| their share of realised weeks 2-8 units | {100 * real[aff].sum() / real[sold].sum():.1f}% |",
         f"| uncensored demand added, share of all realised units | +{100 * (unc[aff] - real[aff]).sum() / real[sold].sum():.1f}% |",
         f"| uplift on the affected launches | +{100 * (unc[aff] - real[aff]).sum() / real[aff].sum():.0f}% |",
         f"| affected launches hitting the {CAP:.0f}x cap | {int((over & aff).sum())} |", "",
         "Stock-out starts by outcome week (1 = days 7-13):", "",
         "| week | launches |", "|---|---|"] + [f"| {t} | {int((start[aff] == t).sum())} |" for t in range(1, 8)]
# who is affected: by realised-units decile
dec = pd.qcut(pd.Series(real[sold]).rank(method="first"), 10, labels=False).values
aff_s = aff[sold]
lines += ["", "Share of launches with a likely stock-out by decile of realised weeks 2-8 units (10 = best sellers):", "",
          "| decile | share affected | uplift on the decile's units |", "|---|---|---|"]
r_s, u_s = real[sold], unc[sold]
for d in range(10):
    k = dec == d
    lines.append(f"| {d + 1} | {100 * aff_s[k].mean():.1f}% | +{100 * (u_s[k].sum() - r_s[k].sum()) / max(r_s[k].sum(), 1):.1f}% |")
open(MD, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
