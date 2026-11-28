"""C91: numbers for MODEL_CARD.md, from the best model's prediction dumps (.cache/dumps/best_full_<date>_s0.npz, written
by `run_part.py part <tag> <date> --dump-tag best`).

Per test date: PR-AUC with a 95% Poisson-bootstrap interval (200 draws), ROC-AUC, churn rate and mean predicted
churn (level), expected calibration error (10 equal-count bins), the share of the value at risk reached by the top
5% by expected lost value, value-model Spearman with 56-day spend, and the money model's total against actual spend.
Slices (pooled over the six dates): age, purchase days in the last 180 days, online share, club membership, fashion
news, the placeholder postal code. For each: share of the base, churn rate, mean predicted churn, PR-AUC and ROC-AUC
within the slice, and its share of the 5% value-ranked list against its share of the value at risk.

usage: modelcard.py [--out analysis_modelcard.md]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def ece(y, p, bins=10):
    o = np.argsort(p)
    parts = np.array_split(o, bins)
    return float(sum(len(b) * abs(y[b].mean() - p[b].mean()) for b in parts) / len(y))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="")
    x = a.parse_args()
    cp._watchdog(585)
    tx = cp._load("full")
    cu = pd.read_parquet(os.path.join(cp.DATA, "customers.parquet"),
                         columns=["cid", "age", "club_member_status", "fashion_news_frequency", "postal_code"])
    cu = cu.set_index("cid")
    ph = cu.postal_code.value_counts().index[0]                       # the 120k-customer placeholder code
    rows, S = [], []
    for d in cp.TEST_DATES:
        T = cp.day(d)
        z = np.load(os.path.join(HERE, ".cache", "dumps", f"best_full_{d}_s0.npz"))
        ids, p, value, value_raw = z["ids"], z["p_final"].astype(np.float64), z["value"], z["value_raw"]
        y, spend = cp._outcome(tx, T, ids)
        trail = cp.trailing_spend(tx, T, ids).astype(np.float64)
        ci = cp.bootstrap(y, {"model": p}, B=200)["model"]
        lost = y * trail
        tgt = p * trail
        sel = np.zeros(len(y), bool)
        sel[np.argsort(-tgt, kind="mergesort")[:int(np.ceil(0.05 * len(y)))]] = True
        rows.append(dict(date=d, n=len(y), churn=y.mean(), p=p.mean(), ap=cp.average_precision(y, p), lo=ci[0],
                         hi=ci[1], auc=cp.roc_auc(y, p), ece=ece(y, p), reach=lost[sel].sum() / lost.sum(),
                         vsp=cp.spearman(value, spend), money=value_raw.sum() / max(spend.sum() * 100, 1e-9)))
        R, F, M = cp.rfm_features(tx, T, ids)
        w = tx.between(T - cp.LOOKBACK, T)
        n = int(max(ids.max(), w.cid.max())) + 1
        on = np.bincount(w.cid, weights=(w.ch == 2).astype(np.float64), minlength=n)[ids] / np.maximum(
            np.bincount(w.cid, minlength=n)[ids], 1)
        c = cu.reindex(ids)
        S.append(pd.DataFrame({"y": y, "p": p, "lost": lost, "sel": sel, "F": F, "online": on,
                               "age": c.age.values, "club": c.club_member_status.astype(str).values,
                               "news": c.fashion_news_frequency.astype(str).values,
                               "ph": (c.postal_code.values == ph)}))
        print(f"  {d}: ap {rows[-1]['ap']:.4f}", flush=True)
    R_ = pd.DataFrame(rows)
    say("# C91: churn and value model, numbers for the model card (H&M, full data, seed 0)\n")
    say("| date | customers | churn rate | mean predicted | PR-AUC [95% interval] | ROC-AUC | calibration error (ECE) | "
        "5% list reach | value Spearman | money model total / actual |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        say(f"| {r['date']} | {r['n']:,} | {r['churn']:.3f} | {r['p']:.3f} | {r['ap']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}] | "
            f"{r['auc']:.4f} | {r['ece']:.3f} | {r['reach']:.1%} | {r['vsp']:.3f} | {r['money']:.2f} |")
    say(f"| mean | | {R_.churn.mean():.3f} | {R_.p.mean():.3f} | {R_.ap.mean():.4f} | {R_.auc.mean():.4f} | "
        f"{R_.ece.mean():.3f} | {R_.reach.mean():.1%} | {R_.vsp.mean():.3f} | |")
    D = pd.concat(S, ignore_index=True)
    say("\n## Slices (pooled over the six dates)\n")
    say("| slice | share of base | churn rate | mean predicted | PR-AUC | ROC-AUC | share of the 5% list | share of the "
        "value at risk |\n|---|---|---|---|---|---|---|---|")
    groups = [
        ("age < 25", D.age < 25), ("age 25–39", (D.age >= 25) & (D.age < 40)), ("age 40–59", (D.age >= 40) & (D.age < 60)),
        ("age 60+", D.age >= 60), ("age missing", D.age.isna()),
        ("1 purchase day in 180", D.F == 1), ("2–3 days", (D.F >= 2) & (D.F <= 3)), ("4–7 days", (D.F >= 4) & (D.F <= 7)),
        ("8+ days", D.F >= 8),
        ("mostly online (≥ 50% of items)", D.online >= 0.5), ("mostly in store", D.online < 0.5),
        ("club ACTIVE", D.club == "ACTIVE"), ("club PRE-CREATE / LEFT / missing", D.club != "ACTIVE"),
        ("fashion news regularly", D.news == "Regularly"), ("no fashion news / missing", D.news != "Regularly"),
        ("placeholder postal code", D.ph), ("other postal codes", ~D.ph)]
    lost_tot, sel_tot = D.lost.sum(), D.sel.sum()
    for nm, m in groups:
        m = m.values
        if m.sum() < 100:
            continue
        g = D[m]
        ap = cp.average_precision(g.y.values, g.p.values) if 0 < g.y.mean() < 1 else float("nan")
        auc = cp.roc_auc(g.y.values, g.p.values) if 0 < g.y.mean() < 1 else float("nan")
        say(f"| {nm} | {m.mean():.1%} | {g.y.mean():.1%} | {g.p.mean():.1%} | {ap:.3f} | {auc:.3f} | "
            f"{g.sel.sum() / sel_tot:.1%} | {g.lost.sum() / lost_tot:.1%} |")
    if x.out:
        open(x.out, "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
