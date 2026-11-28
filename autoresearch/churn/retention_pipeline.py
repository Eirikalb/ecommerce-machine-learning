"""C96: a weekly retention pipeline, demonstrated on the Villoid replica.

One run = one weekly wave at date T:
  1 fit     the churn, log-spend and money models on data before T only (churn_train.py, the C35 configuration)
  2 score   every active customer (bought in the 180 days before T): P(churn in 56 days), predicted 56-day spend,
            expected lost value = P(churn) x trailing-180-day spend x 56/180, the top 3 reasons (SHAP), the segment
            and its playbook action (C76 / C78)
  3 rules   suppress customers listed (either arm) within --cap-days by earlier runs in --out-dir (frequency cap);
            consent: --consent-file (one customer id per line) if given; the replica has no consent data, so the
            log only reports how many hold the newsletter flag
  4 rank    by expected lost value, take the budget (--budget share of the active base or --max-contacts)
  5 split   a stable hashed holdout: sha256(salt:customer id) -> [0, 1), holdout if below --holdout. The same
            customer lands in the same arm every week for a given salt (a persistent control group)
  6 write   <out-dir>/<T>/contacts.csv and holdout.csv (they hold customer ids: keep them out of git),
            run_log.json (aggregates only) and a row in <out-dir>/runs.tsv
  7 readout if the 56 days after T are already in the data (a backtest), the treated-vs-holdout comparison a real
            readout would make (here an A/A check: nobody was actually contacted)

usage: retention_pipeline.py <T YYYY-MM-DD> [--budget 0.05 | --max-contacts N] [--holdout 0.10]
                             [--salt retention-v1] [--cap-days 28] [--out-dir .cache/pipeline] [--data villoid|hm]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

EUR = 409.0
ACTIONS = {"new": "second-purchase nudge in weeks 2–6; no voucher",
           "one-off": "reactivation: new arrivals in their index group",
           "loyal, full price": "newness digest, early access; never a voucher",
           "loyal, deal-seeking": "message timed to the next sale; no voucher",
           "occasional, lapsing": "win-back message; voucher only for the list's top, after the holdout shows it pays",
           "occasional, active": "regular newness message"}
SEGS = list(ACTIONS)


def arm(cids, salt, share):
    u = np.array([int(hashlib.sha256(f"{salt}:{int(c)}".encode()).hexdigest()[:16], 16) / 2 ** 64 for c in cids])
    return u < share


def segments(tx, T, ids, first, flag):
    """C76 rules: new / one-off / loyal full price / loyal deal-seeking / occasional lapsing / active."""
    n = int(tx.cid.max()) + 1
    pos = np.full(n, -1, np.int64)
    pos[ids] = np.arange(len(ids))
    b0, b1 = np.searchsorted(tx.day, [T - 365, T])
    q = pos[tx.cid[b0:b1]]
    k = q >= 0
    q, dy = q[k], tx.day[b0:b1][k].astype(np.int64)
    items = np.bincount(q, minlength=len(ids)).astype(np.float64)
    disc = np.bincount(q, weights=flag[b0:b1][k].astype(np.float64), minlength=len(ids)) / np.maximum(items, 1)
    onl = np.bincount(q, weights=(tx.ch[b0:b1][k] == 2).astype(np.float64), minlength=len(ids)) / np.maximum(items, 1)
    nd = np.bincount(np.unique(q * 1024 + (dy - (T - 400))) // 1024, minlength=len(ids))
    R, _, _ = cp.rfm_features(tx, T, ids)
    new = (T - first[ids]) < 90
    seg = np.where(new, 0, np.where(nd <= 1, 1, np.where(nd >= 6, np.where(disc < 0.3, 2, 3),
                                                          np.where(R >= 60, 4, 5))))
    return np.array(SEGS, dtype=object)[seg], onl


def smd(a, b):
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def main():
    a = argparse.ArgumentParser()
    a.add_argument("date")
    a.add_argument("--budget", type=float, default=0.05)
    a.add_argument("--max-contacts", type=int, default=0)
    a.add_argument("--holdout", type=float, default=0.10)
    a.add_argument("--salt", default="retention-v1")
    a.add_argument("--cap-days", type=int, default=28)
    a.add_argument("--consent-file", default="")
    a.add_argument("--out-dir", default=os.path.join(HERE, ".cache", "pipeline"))
    a.add_argument("--data", default="villoid", choices=["villoid", "hm"])
    x = a.parse_args()
    cp._watchdog(585)
    t0 = time.time()
    if x.data == "villoid":
        cp.DATA = os.path.expanduser("~/.cache/hm_villoid")
        cp.CACHE = os.path.join(HERE, ".cache", "villoid")
    import churn_train as ct
    import promo
    from target_customers import READABLE
    ct.DUMP_TAG = ""
    tx = cp._load("full")
    cust, art = cp._customers("full"), cp._articles()
    T = cp.day(x.date)
    log = {"run": f"{x.data}-{x.date}", "T": x.date, "data_through": cp.date(int(tx.day.max())),
           "code_commit": subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True,
                                         cwd=HERE).stdout.strip(),
           "params": {"budget": x.budget, "max_contacts": x.max_contacts, "holdout": x.holdout, "salt": x.salt,
                      "cap_days": x.cap_days, "consent_file": x.consent_file or None}}
    # 1-2 fit and score
    ctx = cp.Ctx(tx, T, "full", cust, art)
    out = ct.fit_predict(ctx)
    ids = ctx.test_ids.astype(np.int64)
    p = np.asarray(out["p_churn"], np.float64)
    trail = cp.trailing_spend(ctx.tx, T, ids).astype(np.float64) * EUR
    money = ct.LAST["money"].predict(ct.LAST["Xt"]) / 100 * EUR
    elv = p * trail * cp.HORIZON / cp.LOOKBACK
    log["model"] = {"training_cutoffs": [cp.date(t) for t in ctx.train_cutoffs[-ct.N_TRAIN_CUTOFFS:]],
                    "fit_and_score_seconds": round(time.time() - t0, 1)}
    aid = art.sort_values("article_id").article_id.values.astype(np.int64)
    flag = promo.discount_flags(tx, aid)
    first = np.full(int(tx.cid.max()) + 1, 1 << 20, np.int64)
    np.minimum.at(first, tx.cid, tx.day.astype(np.int64))
    seg, onl = segments(ctx.tx, T, ids, first, flag)
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    log["scores"] = {"active_customers": int(len(ids)), "mean_p_churn": float(p.mean()),
                     "p_churn_quantiles": dict(zip(map(str, qs), map(float, np.quantile(p, qs)))),
                     "expected_churners": float(p.sum()), "expected_lost_value_eur": float(elv.sum()),
                     "segment_mix": {s: float((seg == s).mean()) for s in SEGS},
                     "key_feature_means": {k: float(ct.LAST["Xt"][:, ct.LAST["names"].index(k)].astype(np.float64).mean())
                                           for k in ("recency", "F180", "M180", "bg_p_churn", "online_share",
                                                     "disc_share_180", "mkt_online_28", "mkt_yoy_28")}}
    # 3 rules: frequency cap from earlier runs, consent
    elig = np.ones(len(ids), bool)
    capped = set()
    if os.path.isdir(x.out_dir):
        for d in sorted(os.listdir(x.out_dir)):
            # both arms: a holdout customer "would have been contacted"; capping only the treated lets last week's
            # holdout back onto the top of this week's list and unbalances the arms (found in the first demo run)
            for fname in ("contacts.csv", "holdout.csv"):
                f = os.path.join(x.out_dir, d, fname)
                if d < x.date and os.path.exists(f) and 0 < T - cp.day(d) <= x.cap_days:
                    capped |= {int(line.split(",")[1]) for line in open(f).read().splitlines()[1:]}
    if capped:
        elig &= ~np.isin(ids, np.fromiter(capped, np.int64))
    n_cap = int(len(ids) - elig.sum())
    n_consent = 0
    if x.consent_file:
        ok = np.fromiter((int(s) for s in open(x.consent_file).read().split()), np.int64)
        before = elig.sum()
        elig &= np.isin(ids, ok)
        n_consent = int(before - elig.sum())
    cu = cust.set_index("cid").reindex(ids)
    news = (cu.FN.values == 1)
    log["rules"] = {"suppressed_frequency_cap": n_cap, "suppressed_no_consent": n_consent,
                    "consent_data": "file" if x.consent_file else "none in the replica: every customer assumed reachable",
                    "share_with_newsletter_flag": float(news.mean()),
                    "eligible": int(elig.sum())}
    # 4 rank and budget
    k = x.max_contacts or int(np.ceil(x.budget * len(ids)))
    order = np.argsort(-np.where(elig, elv, -1.0), kind="mergesort")
    top = order[:min(k, int(elig.sum()))]
    # 5 split
    hold = arm(ids[top], x.salt, x.holdout)
    names = ct.LAST["names"]
    contrib = ct.LAST["clf"].predict(ct.LAST["Xt"][top], pred_contrib=True)[:, :-1]
    reasons = ["; ".join(READABLE.get(names[i], names[i]) for i in np.argsort(-row)[:3] if row[i] > 0)
               for row in contrib]
    # 6 write
    od = os.path.join(x.out_dir, x.date)
    os.makedirs(od, exist_ok=True)
    head = ("rank,customer_id,arm,segment,action,p_churn,pred_spend_56d_eur,trailing_spend_180d_eur,"
            "expected_lost_value_eur,reasons\n")
    for fname, want in (("contacts.csv", False), ("holdout.csv", True)):
        with open(os.path.join(od, fname), "w") as f:
            f.write(head)
            for r, (i, h, why) in enumerate(zip(top, hold, reasons), 1):
                if h == want:
                    f.write(f"{r},{ids[i]},{'holdout' if h else 'treated'},\"{seg[i]}\",\"{ACTIONS[seg[i]]}\",{p[i]:.4f},"
                            f"{money[i]:.2f},{trail[i]:.2f},{elv[i]:.2f},\"{why}\"\n")
    tr, ho = top[~hold], top[hold]
    rc = Counter(r for s in reasons for r in s.split("; ") if r)
    log["list"] = {"size": int(len(top)), "treated": int(len(tr)), "holdout": int(len(ho)),
                   "share_of_expected_lost_value": float(elv[top].sum() / elv.sum()),
                   "mean_p_churn": float(p[top].mean()), "expected_churners": float(p[top].sum()),
                   "expected_lost_value_eur": float(elv[top].sum()),
                   "predicted_spend_56d_eur": float(money[top].sum()),
                   "segment_mix": {s: float((seg[top] == s).mean()) for s in SEGS},
                   "online_share_mean": float(onl[top].mean()),
                   "top_reasons": {r: v / len(top) for r, v in rc.most_common(6)},
                   "balance_treated_vs_holdout": {
                       "mean_p_churn": [float(p[tr].mean()), float(p[ho].mean())],
                       "mean_elv_eur": [float(elv[tr].mean()), float(elv[ho].mean())],
                       "std_mean_diff_p": smd(p[tr], p[ho]), "std_mean_diff_elv": smd(elv[tr], elv[ho])},
                   "readout_due": cp.date(T + cp.HORIZON)}
    # 7 readout when the outcome is in the data (backtest; nobody was contacted, so this is an A/A check)
    if T + cp.HORIZON <= int(tx.day.max()) + 1:
        y, spend = cp._outcome(tx, T, ids)
        y = y.astype(np.float64)
        lost = y * trail * cp.HORIZON / cp.LOOKBACK
        se = np.sqrt(y[tr].mean() * (1 - y[tr].mean()) / len(tr) + y[ho].mean() * (1 - y[ho].mean()) / len(ho))
        log["readout"] = {"kind": "backtest A/A (no contact was made)",
                          "churn_treated": float(y[tr].mean()), "churn_holdout": float(y[ho].mean()),
                          "difference": float(y[ho].mean() - y[tr].mean()), "difference_se": float(se),
                          "list_share_of_value_at_risk": float(lost[top].sum() / lost.sum()),
                          "realised_churn_all": float(y.mean()), "predicted_churn_all": float(p.mean()),
                          "list_spend_56d_eur": float(spend[top].sum() * EUR)}
    log["seconds"] = round(time.time() - t0, 1)
    json.dump(log, open(os.path.join(od, "run_log.json"), "w"), indent=1)
    tsv = os.path.join(x.out_dir, "runs.tsv")
    cols = ["run", "T", "code_commit", "active", "eligible", "capped", "list", "treated", "holdout", "mean_p_list",
            "elv_list_eur", "share_elv", "readout_due", "aa_churn_treated", "aa_churn_holdout"]
    row = [log["run"], x.date, log["code_commit"], len(ids), log["rules"]["eligible"], n_cap, len(top), len(tr), len(ho),
           f"{p[top].mean():.4f}", f"{elv[top].sum():.0f}", f"{log['list']['share_of_expected_lost_value']:.4f}",
           log["list"]["readout_due"], f"{log.get('readout', {}).get('churn_treated', float('nan')):.4f}",
           f"{log.get('readout', {}).get('churn_holdout', float('nan')):.4f}"]
    new = not os.path.exists(tsv)
    with open(tsv, "a") as f:
        if new:
            f.write("\t".join(cols) + "\n")
        f.write("\t".join(map(str, row)) + "\n")
    print(json.dumps({k: v for k, v in log.items() if k != "scores"}, indent=1))
    print(f"wrote {od}/contacts.csv ({len(tr)}), holdout.csv ({len(ho)}), run_log.json; {log['seconds']}s")


if __name__ == "__main__":
    main()
