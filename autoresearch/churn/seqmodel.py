"""C132: a sequence model for loyal customers who stop (screen mode: the harness's fixed 10% customer sample).

For each active customer at a cutoff, the 52 weeks before it as a sequence of 6 weekly signals: bought (0/1),
log spend, log items, discount share (price below 90% of the article's highest price so far), online share,
log number of departments. A one-layer GRU (hidden 32) on MPS, trained on the same 4 training cutoffs the churn
model uses (labels: no purchase in the next 56 days), scores the test date. Compared with the best gradient-boosted
model (its screen dumps) and two logit blends (GRU weight 0.25, 0.5). Loyal stoppers' segment = 12+ purchase days
in the last 365 days and trailing-180-day spend in the top 20% of the active base. Keep rule: a blend must lift the
loyal segment's PR-AUC on both dates without lowering the overall PR-AUC.

usage: seqmodel.py run <date> ...    (screen dates 2019-12-17, 2020-06-02)
       seqmodel.py report
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

NW = 52
F = 6
DIR = os.path.join(HERE, ".cache", "seqmodel")


def discount_flags(tx, ai):
    o = np.lexsort((tx.day, ai))
    rm = pd.Series(tx.price[o]).groupby(ai[o]).cummax().values
    d = np.empty(len(tx), bool)
    d[o] = tx.price[o] < 0.9 * rm
    return d


def sequences(tx, ai, dept, disc, t, ids):
    a, b = np.searchsorted(tx.day, [t - 7 * NW, t])
    n = int(max(ids.max(), tx.cid.max())) + 1
    pos = np.full(n, -1, np.int64)
    pos[ids] = np.arange(len(ids))
    p = pos[tx.cid[a:b]]
    k = p >= 0
    p = p[k]
    wk = NW - 1 - (t - 1 - tx.day[a:b][k].astype(np.int64)) // 7          # 51 = the most recent week
    idx = p * NW + wk
    m = len(ids) * NW
    items = np.bincount(idx, minlength=m).astype(np.float32)
    spend = np.bincount(idx, weights=tx.price[a:b][k].astype(np.float64), minlength=m).astype(np.float32)
    dsc = np.bincount(idx, weights=disc[a:b][k].astype(np.float64), minlength=m).astype(np.float32)
    onl = np.bincount(idx, weights=(tx.ch[a:b][k] == 2).astype(np.float64), minlength=m).astype(np.float32)
    du = np.unique(idx * 1024 + dept[ai[a:b][k]])
    nd = np.bincount(du // 1024, minlength=m).astype(np.float32)
    has = items > 0
    X = np.stack([has.astype(np.float32), np.log1p(spend * 100), np.log1p(items),
                  np.where(has, dsc / np.maximum(items, 1), 0), np.where(has, onl / np.maximum(items, 1), 0),
                  np.log1p(nd)], -1).reshape(len(ids), NW, F)
    return X


class GRU(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = torch.nn.GRU(F, 32, batch_first=True)
        self.out = torch.nn.Linear(32, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.out(h[-1]).squeeze(-1)


def train_predict(Xtr, ytr, Xte, dev, epochs=3, bs=2048, seed=0, chunks=None):
    """Train on (Xtr, ytr); score Xte, or, with chunks, each array a generator yields (full mode)."""
    torch.manual_seed(seed)
    mu = Xtr.reshape(-1, F).mean(0)
    sd = Xtr.reshape(-1, F).std(0) + 1e-6
    net = GRU().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        order = rng.permutation(len(ytr))
        tot = 0.0
        for s in range(0, len(order), bs):
            j = order[s:s + bs]
            xb = torch.from_numpy((Xtr[j] - mu) / sd).to(dev)
            yb = torch.from_numpy(ytr[j].astype(np.float32)).to(dev)
            opt.zero_grad()
            loss = lossf(net(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        print(f"    epoch {ep + 1}: loss {tot / len(ytr):.4f}", flush=True)
    net.eval()
    out = []
    with torch.no_grad():
        for X in (chunks if chunks is not None else [Xte]):
            for s in range(0, len(X), 8192):
                out.append(torch.sigmoid(net(torch.from_numpy((X[s:s + 8192] - mu) / sd).to(dev))).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def run(dates, seed=0, mode="screen", per_cutoff=100_000):
    cp._watchdog(585)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tx = cp._load(mode)
    cust, art = cp._customers(mode), cp._articles().sort_values("article_id")
    rng = np.random.default_rng(seed)
    aid = art.article_id.values.astype(np.int64)
    ai = np.searchsorted(aid, tx.art)
    dept = art.department_no.astype("category").cat.codes.values.astype(np.int64)
    disc = discount_flags(tx, ai)
    os.makedirs(DIR, exist_ok=True)
    for d in dates:
        t0 = time.time()
        T = cp.day(d)
        ctx = cp.Ctx(tx, T, mode, cust, art)
        ids = ctx.test_ids.astype(np.int64)
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"best_{mode}_{d}_s0.npz"))
        zi = z["ids"].astype(np.int64)
        if np.array_equal(zi, ids):
            p_gbm = z["p_final"].astype(np.float64)
        else:
            p_gbm = z["p_final"].astype(np.float64)[np.searchsorted(zi, ids)]
        Xs, ys = [], []
        for t in ctx.train_cutoffs[-4:]:
            tid = ctx.population(t).astype(np.int64)
            if mode == "full" and len(tid) > per_cutoff:
                tid = np.sort(rng.choice(tid, per_cutoff, replace=False))
            Xs.append(sequences(ctx.tx, ai, dept, disc, t, tid))
            ys.append(ctx.labels(t, tid)[0])
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        del Xs, ys
        y, _ = cp._outcome(tx, T, ids)
        print(f"  {d}: train {len(ytr):,}, test {len(ids):,}, {time.time() - t0:.0f}s", flush=True)
        if mode == "full":
            step = 150_000
            gen = (sequences(ctx.tx, ai, dept, disc, T, ids[s:s + step]) for s in range(0, len(ids), step))
            p_seq = train_predict(Xtr, ytr, None, dev, seed=seed, chunks=gen)
        else:
            p_seq = train_predict(Xtr, ytr, sequences(ctx.tx, ai, dept, disc, T, ids), dev, seed=seed)
        # loyal stoppers' segment
        w = ctx.tx.between(T - 365, T)
        nd = np.bincount(np.unique(w.cid.astype(np.int64) * 2048 + w.day) // 2048, minlength=int(ids.max()) + 1)[ids]
        trail = cp.trailing_spend(ctx.tx, T, ids)
        loyal = (nd >= 12) & (trail >= np.quantile(trail, 0.8))
        res = {"date": d, "seed": seed, "mode": mode, "n": int(len(ids)), "loyal_share": float(loyal.mean()),
               "loyal_churn": float(y[loyal].mean()), "seconds": time.time() - t0}
        for nm, p in (("gbm", p_gbm), ("gru", p_seq),
                      ("blend 0.25", 1 / (1 + np.exp(-(0.75 * logit(p_gbm) + 0.25 * logit(p_seq))))),
                      ("blend 0.5", 1 / (1 + np.exp(-(0.5 * logit(p_gbm) + 0.5 * logit(p_seq)))))):
            res[nm] = {"ap": cp.average_precision(y, p), "ap_loyal": cp.average_precision(y[loyal], p[loyal])}
        tag = ("" if mode == "screen" else f"{mode}_") + d + ("" if seed == 0 else f"_s{seed}")
        json.dump(res, open(os.path.join(DIR, f"{tag}.json"), "w"), indent=1)
        print(f"  {d}: " + "; ".join(f"{k} AP {res[k]['ap']:.4f} loyal {res[k]['ap_loyal']:.4f}"
                                     for k in ("gbm", "gru", "blend 0.25", "blend 0.5"))
              + f" | loyal {loyal.mean():.1%} churn {y[loyal].mean():.1%} | {time.time() - t0:.0f}s", flush=True)


def report(out_md=os.path.join(HERE, "analysis_seqmodel.md")):
    R = [json.load(open(os.path.join(DIR, f))) for f in sorted(os.listdir(DIR))
         if f.endswith(".json") and f != "summary.json"]
    out = []
    say = out.append
    say("# C132: a sequence model for loyal customers who stop")
    say("")
    say("A GRU over each active customer's last 52 weeks (bought, spend, items, discount share, online share, "
        "departments), trained on the churn model's training cutoffs (all customers in screen mode, 100k per cutoff "
        "on full H&M), against the best gradient-boosted model (its dumps) and two logit blends. Loyal stoppers' "
        "segment: 12+ purchase days in the last year and top-20% trailing spend. Keep rule: a blend must lift the "
        "loyal segment's PR-AUC at every date without lowering the overall PR-AUC.")
    say("")
    keep = {}
    for mode, lab in (("screen", "screen mode (10% of customers), two dates, two GRU seeds"),
                      ("full", "full H&M, the six test dates")):
        rows = [r for r in R if r.get("mode", "screen") == mode]
        if not rows:
            continue
        say(f"**{lab}:**")
        say("")
        say("| date (seed) | loyal share / churn | GBM: AP / loyal AP | GRU | blend 0.25 | blend 0.5 |")
        say("|---|---|---|---|---|---|")
        for r in rows:
            say(f"| {r['date']} ({r.get('seed', 0)}) | {r['loyal_share']:.1%} / {r['loyal_churn']:.1%} | " + " | ".join(
                f"{r[k]['ap']:.4f} / {r[k]['ap_loyal']:.4f}" for k in ("gbm", "gru", "blend 0.25", "blend 0.5")) + " |")
        say("")
        for k in ("blend 0.25", "blend 0.5"):
            ok = all(r[k]["ap_loyal"] > r["gbm"]["ap_loyal"] and r[k]["ap"] >= r["gbm"]["ap"] for r in rows)
            dl = np.mean([r[k]["ap_loyal"] - r["gbm"]["ap_loyal"] for r in rows])
            da = np.mean([r[k]["ap"] - r["gbm"]["ap"] for r in rows])
            nl = sum(r[k]["ap_loyal"] > r["gbm"]["ap_loyal"] for r in rows)
            na = sum(r[k]["ap"] >= r["gbm"]["ap"] for r in rows)
            say(f"- {k}: loyal AP {dl:+.4f} (up at {nl}/{len(rows)}), overall AP {da:+.4f} (not lower at "
                f"{na}/{len(rows)}); passes: {'yes' if ok else 'no'}.")
            keep[f"{mode}|{k}"] = {"passes": ok, "d_loyal": float(dl), "d_ap": float(da)}
        say("")
    say("- **Not kept.** On the 10% screen sample the 0.25 blend passes on both dates and both seeds (loyal AP about "
        "+0.004, overall +0.0005), but on full H&M it lowers the overall PR-AUC at four of six dates and the loyal "
        "gain shrinks to about +0.001: the GRU alone ranks worse than the gradient-boosted model everywhere, and the "
        "blend's small loyal lift is not worth a second model. As with the earlier sequence features (C16), the "
        "weekly sequence holds nothing the engineered recency, frequency and decay features do not.")
    say("- **The loyal stoppers stay hard:** PR-AUC 0.24–0.35 within the segment, against a 12–21% churn rate; what "
        "would flag them is not in purchase data (CASE_OUTLINE §10: engagement, service contacts).")
    say("")
    open(out_md, "w").write("\n".join(out) + "\n")
    json.dump({"rows": R, "keep": keep}, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "report"])
    a.add_argument("dates", nargs="*", default=cp.SCREEN_DATES)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--mode", default="screen", choices=["screen", "full"])
    x = a.parse_args()
    if x.cmd == "run":
        run(x.dates, x.seed, x.mode)
    else:
        report()


if __name__ == "__main__":
    main()
