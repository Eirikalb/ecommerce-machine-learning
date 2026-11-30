"""C14: a second harness for a 6-month horizon. churn_prepare.py and its 56-day task are unchanged.

At cutoff T:
  population : customers with >= 1 purchase in the 180 days before T (as in the 56-day task)
  churn6     : no purchase in [T, T + 182)
  value6     : spend in [T, T + 182), i.e. 6-month customer value ("CLV")
Test cutoffs: 2019-10-22, 2019-12-17, 2020-02-11 (as in the 56-day task) and 2020-03-24, the last T with 182 days of
outcome (data end 2020-09-22). Training cutoffs: every 28 days from 2019-03-26 (the first with a full 180-day
lookback), used only if t + 182 <= T; churn_train keeps the 4 most recent. The model is churn_train.fit_predict
unchanged, with the BG/NBD horizon set to 26 weeks.

Scored per window:
  churn6 : AP / ROC / top-decile lift for the model, BG/NBD alone, RFM logistic (6-month labels), recency, and the
           56-day model's P(churn) where its dump exists (does a 56-day model rank 6-month churn as well?)
  value6 : Spearman, the share of actual 6-month spend in the predicted top 10%, and total predicted / actual for
           the model (log and Tweedie), BG/NBD x Gamma-Gamma (the textbook CLV model), RFM ridge, trailing spend
  target : share of the 6-month value at risk (churn6 x trailing-180-day spend x 182/180) covered by 5% and 10%
           lists ranked by expected lost value (model and BG/NBD), P(churn), recency, trailing spend and random;
           worth_saving on the valuable segment (top 20% trailing spend, top 10% of it contacted)

usage: horizon6m.py part <tag> <window> [...] [--seed S]      (pickles to .cache/parts6/<tag>_<w>.pkl)
       horizon6m.py combine <tag> --bet B --desc D --status S [--out analysis_6m.md]
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

H6 = 182
TEST6 = ["2019-10-22", "2019-12-17", "2020-02-11", "2020-03-24"]
GRID6 = [cp.date(cp.day("2019-03-26") + 28 * k) for k in range(14)]
PARTS6 = os.path.join(HERE, ".cache", "parts6")
DUMPS6 = os.path.join(HERE, ".cache", "dumps6")
RESULTS6 = os.path.join(HERE, "results_6m.tsv")
WINDOWS6 = os.path.join(HERE, "results_6m_windows.tsv")
HEADER6 = ["commit", "score", "roc_auc", "top_decile_lift", "value_spearman", "money_total_ratio", "cov5_elv", "ws",
           "peak_rss_gb", "wall_s", "status", "description", "mode", "bet"]
WCOLS = ["n", "churn_rate", "ap_model", "ap_bgnbd", "ap_rfm", "ap_recency", "ap_model_56d", "roc_model", "vsp_model_log",
         "vsp_model_money", "vsp_bgnbd_gg", "top10_model_money", "top10_bgnbd_gg", "total_model_money",
         "total_bgnbd_gg", "cov5_elv_model", "cov5_p_model", "cov5_recency", "cov5_random", "ws_elv_model"]


def outcome(tx, t, ids, h=H6):
    w = tx.between(t, t + h)
    n = int(max(ids.max(), w.cid.max() if len(w) else 0)) + 1
    spend = np.bincount(w.cid, weights=w.price, minlength=n)[ids]
    cnt = np.bincount(w.cid, minlength=n)[ids]
    return (cnt == 0).astype(np.int8), spend.astype(np.float32)


class Ctx6(cp.Ctx):
    def __init__(self, tx_full, T, mode, customers, articles):
        super().__init__(tx_full, T, mode, customers, articles)
        self.train_cutoffs = [cp.day(d) for d in GRID6 if cp.day(d) + H6 <= T]

    def labels(self, t, ids):
        assert t + H6 <= self.T, "outcome window of t reaches past T"
        assert t - cp.LOOKBACK >= 0
        return outcome(self.tx, t, ids)


def top_share(actual, pred, share=0.10):
    k = int(np.ceil(share * len(actual)))
    top = np.argsort(-pred, kind="mergesort")[:k]
    return float(actual[top].sum() / actual.sum())


def worth_saving6(lost, trail, target):
    kv = int(np.ceil(cp.VALUABLE_SHARE * len(trail)))
    val = np.argsort(-trail, kind="mergesort")[:kv]
    k = int(np.ceil(cp.TARGET_SHARE * kv))
    flag = np.argsort(-target[val], kind="mergesort")[:k]
    return float(lost[val][flag].sum() / lost[val].sum())


def run_window(tx, d, cust, art, ct, tag):
    T = cp.day(d)
    t1 = time.time()
    ctx = Ctx6(tx, T, "full", cust, art)
    ids = ctx.test_ids
    out = ct.fit_predict(ctx)
    names, Xt = ct.LAST["names"], ct.LAST["Xt"]
    p = np.asarray(out["p_churn"], np.float64)
    money = ct.LAST["money"].predict(Xt) / 100
    p_bg = Xt[:, names.index("bg_p_churn")].astype(np.float64)
    bg_val = Xt[:, names.index("bg_value")].astype(np.float64) / 100
    R = cp.recency_baseline(ctx)["p_churn"]
    rfm = cp.rfm_baseline(ctx)
    y, spend = outcome(tx, T, ids)
    yf, spend = y.astype(np.float64), spend.astype(np.float64)
    trail = cp.trailing_spend(tx, T, ids).astype(np.float64)
    lost = yf * trail * H6 / cp.LOOKBACK
    r = {"window": d, "n": len(ids), "churn_rate": float(yf.mean()),
         "train_cutoffs": " ".join(cp.date(t) for t in ctx.train_cutoffs[-ct.N_TRAIN_CUTOFFS:])}
    churn = {"model": p, "bgnbd": p_bg, "rfm": rfm["p_churn"], "recency": R}
    f56 = os.path.join(HERE, ".cache", "dumps", f"best_full_{d}_s0.npz")
    if os.path.exists(f56):
        z = np.load(f56)
        if np.array_equal(z["ids"], ids):
            churn["model_56d"] = z["p_final"]
    for k, s in churn.items():
        r[f"ap_{k}"] = cp.average_precision(y, s)
        r[f"roc_{k}"] = cp.roc_auc(y, s)
        r[f"lift_{k}"] = cp.top_decile_lift(y, s)
    vals = {"model_log": out["value"], "model_money": money, "bgnbd_gg": bg_val, "rfm_ridge": rfm["value"],
            "trailing": trail}
    for k, v in vals.items():
        r[f"vsp_{k}"] = cp.spearman(v, spend)
        r[f"top10_{k}"] = top_share(spend, v)
    r["top10_oracle"] = top_share(spend, spend)
    r["total_actual"] = float(spend.sum())
    for k in ("model_money", "bgnbd_gg", "trailing"):
        scale = H6 / cp.LOOKBACK if k == "trailing" else 1.0
        r[f"total_{k}"] = float((vals[k] * scale).sum() / spend.sum())
    rng = np.random.default_rng(0)
    lists = {"elv_model": p * trail, "elv_bgnbd": p_bg * trail, "p_model": p, "recency": R, "trailing": trail,
             "random": rng.random(len(ids))}
    for share in (0.05, 0.10):
        k = int(np.ceil(share * len(ids)))
        for name, s in lists.items():
            top = np.argsort(-s, kind="mergesort")[:k]
            r[f"cov{int(share * 100)}_{name}"] = float(lost[top].sum() / lost.sum())
            r[f"anyway{int(share * 100)}_{name}"] = float(spend[top].sum() / spend.sum())
            r[f"churn{int(share * 100)}_{name}"] = float(yf[top].mean())
    for name in ("elv_model", "p_model", "elv_bgnbd"):
        r[f"ws_{name}"] = worth_saving6(lost, trail, lists[name])
    r["wall_s"] = time.time() - t1
    os.makedirs(DUMPS6, exist_ok=True)
    np.savez(os.path.join(DUMPS6, f"{tag}_{d}_s{ctx.seed}.npz"), ids=ids, p=p, p_bg=p_bg, money=money,
             value_log=out["value"], bg_value=bg_val, p_rfm=rfm["p_churn"], y=y, spend=spend, trail=trail)
    print(f"  {d} n={r['n']} churn6={r['churn_rate']:.3f}: ap {r['ap_model']:.4f} (bg {r['ap_bgnbd']:.4f} rfm "
          f"{r['ap_rfm']:.4f} rec {r['ap_recency']:.4f} 56d {r.get('ap_model_56d', float('nan')):.4f}) | vsp log "
          f"{r['vsp_model_log']:.4f} money {r['vsp_model_money']:.4f} bg {r['vsp_bgnbd_gg']:.4f} | total money "
          f"{r['total_model_money']:.3f} bg {r['total_bgnbd_gg']:.3f} | cov5 elv {r['cov5_elv_model']:.3f} p "
          f"{r['cov5_p_model']:.3f} rec {r['cov5_recency']:.3f} | {r['wall_s']:.0f}s", flush=True)
    return r


def part(tag, windows, seed):
    os.makedirs(PARTS6, exist_ok=True)
    cp.SEED = seed
    cp._watchdog(585)
    import churn_train as ct
    ct.TAU_W = H6 / 7.0                      # BG/NBD P(churn) and expected purchases over 26 weeks
    ct.DUMP_TAG = ""                         # the 56-day dumps stay untouched
    ct.PROD_H = H6                           # C19 product stats only from cutoffs whose 182-day outcome ended
    tx = cp._load("full")
    cust, art = cp._customers("full"), cp._articles()
    for d in windows:
        r = run_window(tx, d, cust, art, ct, tag)
        r["peak"] = max(cp._PEAK[0], cp._rss_gb())
        pickle.dump(r, open(os.path.join(PARTS6, f"{tag}_{d}.pkl"), "wb"))
    print(f"part done: {windows} peak {max(cp._PEAK[0], cp._rss_gb()):.2f} GB, {time.time() - cp._T0[0]:.0f}s")


def _m(res, k):
    v = [r[k] for r in res if k in r]
    return float(np.mean(v)) if v else float("nan")


def combine(tag, bet, desc, status, out):
    res = []
    for d in TEST6:
        f = os.path.join(PARTS6, f"{tag}_{d}.pkl")
        if not os.path.exists(f):
            raise SystemExit(f"missing part {f}")
        res.append(pickle.load(open(f, "rb")))
    commit = cp._commit()
    row = [commit, f"{_m(res, 'ap_model'):.6f}", f"{_m(res, 'roc_model'):.6f}", f"{_m(res, 'lift_model'):.4f}",
           f"{_m(res, 'vsp_model_log'):.4f}", f"{_m(res, 'total_model_money'):.4f}", f"{_m(res, 'cov5_elv_model'):.4f}",
           f"{_m(res, 'ws_elv_model'):.4f}", f"{max(r['peak'] for r in res):.2f}", f"{sum(r['wall_s'] for r in res):.0f}",
           status, desc.replace("\t", " "), "full", bet]
    if not os.path.exists(RESULTS6):
        open(RESULTS6, "w").write("\t".join(HEADER6) + "\n")
    open(RESULTS6, "a").write("\t".join(row) + "\n")
    if not os.path.exists(WINDOWS6):
        open(WINDOWS6, "w").write("\t".join(["commit", "bet", "window"] + WCOLS) + "\n")
    with open(WINDOWS6, "a") as f:
        for r in res:
            f.write("\t".join([commit, bet, r["window"]] + [f"{r.get(k, float('nan')):.6g}" for k in WCOLS]) + "\n")
    L = [f"# C14: 6-month horizon (churn = no purchase in 182 days; value = 6-month spend), bet {bet}\n",
         "Test cutoffs " + ", ".join(TEST6) + "; training cutoffs every 28 days from 2019-03-26 with t + 182 <= T.\n",
         "## Churn in the next 6 months: AP (ROC-AUC)\n",
         "| window | n | churn6 | train cutoffs | model | BG/NBD | RFM logistic | recency | 56-day model |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        c = [f"{r.get('ap_' + k, float('nan')):.4f} ({r.get('roc_' + k, float('nan')):.3f})"
             for k in ("model", "bgnbd", "rfm", "recency", "model_56d")]
        L.append(f"| {r['window']} | {r['n']} | {r['churn_rate']:.3f} | {r['train_cutoffs']} | " + " | ".join(c) + " |")
    c = [f"**{_m(res, 'ap_' + k):.4f}** ({_m(res, 'roc_' + k):.3f})" for k in ("model", "bgnbd", "rfm", "recency")]
    L.append(f"| mean | | {_m(res, 'churn_rate'):.3f} | | " + " | ".join(c) + f" | {_m(res, 'ap_model_56d'):.4f} (first 3) |")
    L += ["\n## 6-month value (CLV): Spearman / share of actual spend in the predicted top 10% / total predicted ÷ "
          "actual\n", "| window | model (log) | model (Tweedie, money) | BG/NBD × Gamma-Gamma | RFM ridge | "
          "trailing spend × 182/180 | oracle top 10% |", "|---|---|---|---|---|---|---|"]
    for r in res + [None]:
        g = (lambda k: _m(res, k)) if r is None else (lambda k, r=r: r.get(k, float("nan")))
        cell = lambda k, tot=True: (f"{g('vsp_' + k):.3f} / {g('top10_' + k):.3f}"           # noqa: E731
                                    + (f" / {g('total_' + k):.2f}" if tot else ""))
        L.append(f"| {'mean' if r is None else r['window']} | {cell('model_log', False)} | {cell('model_money')} | "
                 f"{cell('bgnbd_gg')} | {cell('rfm_ridge', False)} | {cell('trailing')} | {g('top10_oracle'):.3f} |")
    L += ["\n## Targeting: share of the 6-month value at risk covered by a list of 5% / 10% of customers\n",
          "Value at risk = churn6 × trailing-180-day spend × 182/180. In brackets: the list's 6-month churn rate.\n",
          "| list | " + " | ".join(r["window"] for r in res) + " | mean |", "|---|" + "---|" * (len(res) + 1)]
    for name, lab in (("elv_model", "expected lost value (model)"), ("elv_bgnbd", "expected lost value (BG/NBD)"),
                      ("p_model", "P(churn) only"), ("recency", "recency"), ("trailing", "top trailing spend"),
                      ("random", "random")):
        cells = [f"{r['cov5_' + name]:.3f} / {r['cov10_' + name]:.3f} ({r['churn5_' + name]:.2f})" for r in res]
        L.append(f"| {lab} | " + " | ".join(cells) + f" | **{_m(res, 'cov5_' + name):.3f}** / "
                 f"{_m(res, 'cov10_' + name):.3f} |")
    L += ["\nworth_saving (valuable segment, top 10% of it contacted): expected lost value "
          f"{_m(res, 'ws_elv_model'):.3f}, P(churn) only {_m(res, 'ws_p_model'):.3f}, BG/NBD expected lost value "
          f"{_m(res, 'ws_elv_bgnbd'):.3f} (random 0.10)."]
    text = "\n".join(L) + "\n"
    print(text)
    if out:
        open(out, "w").write(text)


def blend(tag):
    """Offline: AP on 6-month churn of a blend of the 6-month model and the 56-day model (same population)."""
    from scipy.special import logit
    ws = [0.0, 0.25, 0.5, 0.75, 1.0]
    rows = []
    for d in TEST6:
        f6 = os.path.join(DUMPS6, f"{tag}_{d}_s0.npz")
        f56 = os.path.join(HERE, ".cache", "dumps", f"best_full_{d}_s0.npz")
        if not (os.path.exists(f6) and os.path.exists(f56)):
            continue
        a, b = np.load(f6), np.load(f56)
        assert np.array_equal(a["ids"], b["ids"])
        y = a["y"]
        l6, l56 = logit(np.clip(a["p"], 1e-6, 1 - 1e-6)), logit(np.clip(b["p_final"], 1e-6, 1 - 1e-6))
        aps = [cp.average_precision(y, w * l6 + (1 - w) * l56) for w in ws]
        trail = a["trail"]
        lost = y * trail
        k = int(np.ceil(0.05 * len(y)))
        cov = []
        for p in (a["p"], b["p_final"]):
            top = np.argsort(-p * trail, kind="mergesort")[:k]
            cov.append(lost[top].sum() / lost.sum())
        rows.append((d, aps, cov))
        print(f"{d}: AP by weight of the 6-month model {ws}: " + " ".join(f"{x:.4f}" for x in aps)
              + f" | cov5 elv 6m {cov[0]:.3f} 56d {cov[1]:.3f}")
    print("mean: " + " ".join(f"{np.mean([r[1][i] for r in rows]):.4f}" for i in range(len(ws)))
          + f" | cov5 6m {np.mean([r[2][0] for r in rows]):.3f} 56d {np.mean([r[2][1] for r in rows]):.3f}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["part", "combine", "blend"])
    a.add_argument("tag")
    a.add_argument("windows", nargs="*")
    a.add_argument("--bet", default="C14")
    a.add_argument("--desc", default="")
    a.add_argument("--status", default="base")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="")
    x = a.parse_args()
    if x.cmd == "part":
        part(x.tag, x.windows or TEST6, x.seed)
    elif x.cmd == "blend":
        blend(x.tag)
    else:
        combine(x.tag, x.bet, x.desc, x.status, x.out)


if __name__ == "__main__":
    main()
