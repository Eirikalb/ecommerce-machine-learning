"""Who to contact at a cutoff: the ranked retention list with reasons.

Fits the current churn_train model at cutoff T (training only on data before T, exactly as in the harness), ranks
customers by expected lost value = P(churn) x trailing-180-day spend x 56/180, and writes the top share of customers
as a CSV with P(churn), predicted 56-day spend (Tweedie, money), expected lost value and the three features that
push this customer's P(churn) up the most (LightGBM SHAP contributions).

If the 56 days after T are in the data, it also scores the list against what happened: the share of the
next-56-day spend at risk (lost value of churners) it covers, against a random list and a recency list of the same
size, plus the spend of listed customers who bought anyway.

usage: target_customers.py <cutoff YYYY-MM-DD> <budget share, e.g. 0.05> [--mode full|screen] [--out list.csv]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import churn_train as ct  # noqa: E402

READABLE = {
    "bg_p_churn": "BG/NBD churn probability high", "bg_p_alive": "probably no longer active (BG/NBD)",
    "recency": "long since last purchase", "overdue": "overdue vs own usual gap",
    "overdue_last": "overdue vs last gap", "overdue_rate": "overdue vs purchase rate",
    "overdue_z": "unusually long silence", "n_days_365": "few purchase days in the year",
    "ddays_hl90": "few recent visits (90-day decay)", "ddays_hl28": "few recent visits (28-day decay)",
    "ddays_hl7": "no visit in the last weeks", "tenure": "short tenure",
    "fav_dept_trend": "favourite department fading", "mix_trend": "bought departments fading",
    "disc_share_180": "buys mostly on discount", "price_rel_180": "buys below full price",
    "age": "age group with high churn", "fashion_news_frequency": "no newsletter",
    "club_member_status": "club status", "Active": "not flagged active", "FN": "no FN flag",
    "pc_churn_te": "neighbours (postal code) churn a lot", "pc_size": "postal-code size",
    "ly_out_days": "did not buy in this season last year", "online_share_90": "channel mix",
    "online_shift": "channel shift", "last_gap": "last gap long", "mean_gap": "long usual gap",
    "ly_out_spend": "little spend in this season last year", "ly_pre_days": "quiet before this season last year",
    "items_per_day": "small baskets", "spend_per_day": "low spend per visit", "cv_gap": "irregular visits",
    "std_gap": "irregular visits", "rate_365": "low purchase rate", "spend_365": "low yearly spend",
    "dspend_hl90": "spend falling (90-day decay)", "n_depts": "narrow range of departments",
    "gg_mean": "low spend per visit (Gamma-Gamma)", "bg_e_purch": "few expected purchases (BG/NBD)",
    "bg_value": "low expected value (BG/NBD)", "prod_te_mean": "buys products whose buyers often lapse",
    "prod_te_last": "last basket: products whose buyers often lapse", "prod_te_max": "a product whose buyers lapse",
    "art_te_mean": "buys items whose buyers often lapse", "art_te_last": "last basket: items whose buyers lapse",
    "F180": "few purchase days in 180 days", "F56": "few purchase days in 56 days", "M180": "low 180-day spend",
    "spend_4w": "little spend in the last 4 weeks", "days_4w": "few visits in the last 4 weeks",
    "spend_8w": "little spend in the last 8 weeks", "days_8w": "few visits in the last 8 weeks",
}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cutoff")
    a.add_argument("budget", type=float)
    a.add_argument("--mode", default="full")
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(580)
    t0 = time.time()
    tx = cp._load(x.mode)
    cust, art = cp._customers(x.mode), cp._articles()
    T = cp.day(x.cutoff)
    ctx = cp.Ctx(tx, T, x.mode, cust, art)
    ct.DUMP_TAG = ""
    out = ct.fit_predict(ctx)
    ids = ctx.test_ids
    p = np.asarray(out["p_churn"], np.float64)
    trail = cp.trailing_spend(ctx.tx, T, ids).astype(np.float64)         # price units
    money = ct.LAST["money"].predict(ct.LAST["Xt"]) / 100 if ct.LAST.get("money") is not None else None
    elv = p * trail * cp.HORIZON / cp.LOOKBACK
    k = int(np.ceil(x.budget * len(ids)))
    order = np.argsort(-elv, kind="mergesort")
    top = order[:k]
    # reasons: top 3 positive SHAP contributions to the churn log-odds
    names = ct.LAST["names"]
    contrib = ct.LAST["clf"].predict(ct.LAST["Xt"][top], pred_contrib=True)[:, :-1]
    reasons = []
    for row in contrib:
        j = np.argsort(-row)[:3]
        reasons.append("; ".join(READABLE.get(names[i], names[i]) for i in j if row[i] > 0))
    path = x.out or os.path.join(HERE, f"target_list_{x.cutoff}_{int(x.budget * 100)}pct.csv")
    with open(path, "w") as f:
        f.write("rank,customer_id,p_churn,pred_spend_56d,trailing_spend_180d,expected_lost_value,reasons\n")
        for r, (i, why) in enumerate(zip(top, reasons), 1):
            ps = f"{money[i]:.4f}" if money is not None else ""
            f.write(f"{r},{ids[i]},{p[i]:.4f},{ps},{trail[i]:.4f},{elv[i]:.4f},\"{why}\"\n")
    print(f"{x.cutoff}: {len(ids)} customers in scope, list = top {x.budget:.0%} = {k} by expected lost value -> {path}")
    print(f"list mean P(churn) {p[top].mean():.3f} (all {p.mean():.3f}); expected lost value in list "
          f"{elv[top].sum() / elv.sum():.1%} of the total")
    # reason frequencies in the list
    from collections import Counter
    c = Counter(r for s in reasons for r in s.split("; ") if r)
    print("most common reasons: " + ", ".join(f"{k_} ({v / len(top):.0%})" for k_, v in c.most_common(6)))
    if T + cp.HORIZON <= int(tx.day.max()) + 1:
        y, spend = cp._outcome(tx, T, ids)
        y = y.astype(np.float64)
        spend = spend.astype(np.float64)
        lost = y * trail * cp.HORIZON / cp.LOOKBACK
        R, _, _ = cp.rfm_features(ctx.tx, T, ids)
        rng = np.random.default_rng(0)
        lists = {"this list (expected lost value)": top,
                 "P(churn) only": np.argsort(-p, kind="mergesort")[:k],
                 "recency (longest silence)": np.argsort(-R, kind="mergesort")[:k],
                 "top trailing spend": np.argsort(-trail, kind="mergesort")[:k],
                 "random": rng.choice(len(ids), k, replace=False)}
        print(f"\noutcome check ({x.cutoff} + 56 days): spend at risk = trailing spend x 56/180 of customers who churned")
        print(f"{'list':34s} {'share of spend at risk':>22s} {'churn rate':>10s} {'bought anyway: spend share':>27s}")
        for name, sel in lists.items():
            print(f"{name:34s} {lost[sel].sum() / lost.sum():22.1%} {y[sel].mean():10.3f} "
                  f"{spend[sel].sum() / spend.sum():27.1%}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
