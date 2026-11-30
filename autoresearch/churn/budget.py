"""C143: budget scenarios for a market shift, and a rule for when to re-plan.

scenarios  Villoid replica, five samples, the C112 year's 13 four-weekly waves. The plan is the churn model's
           probabilities p. The true probabilities are p shifted by one logit constant so the base's churn level is
           the plan's +-5 or +-10 points. Per scenario:
             - value at risk per 8-week window: sum of P(churn) x usual 56-day spend, EUR 409 per unit, net of 35%
               returns, the mean over the waves;
             - the 5% value list (cadence (a), 28-day cap, 10% holdout), still picked by the plan: the value at
               risk it reaches and its margin a year at 10% win-back (50% margin);
             - customers a EUR 1 contact pays for (paid social, C118): expected lost value x 10% x 50% > EUR 1, per
               wave, judged at the true level against what the plan says.
replan     full H&M, C131's weekly level series (Tuesdays, Oct 2019 - Jul 2020) and C141's Friday series. The plan
           is the market nowcast at T. One week into the window the first-week nowcast is known; re-plan to it when
           it differs from the plan by more than theta points. Per theta: how often it fires, the level error
           before and after, and how many of the weeks the plan missed by more than 5 points it catches.

usage: budget.py scenarios | replan <tuesday|friday> | report
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402

DIR = os.path.join(HERE, ".cache", "budget")
DELTAS = (-0.10, -0.05, 0.0, 0.05, 0.10)
THETAS = (2.0, 3.0, 4.0)
START = {"tuesday": "2019-03-19", "friday": "2019-03-22"}


def scenarios():
    import annual as an
    from borrow import shift_to
    os.makedirs(DIR, exist_ok=True)
    res = {}
    for s in range(5):
        W = an.load_weeks(s)
        d = an.setup(s)
        L, _ = an.run_cadence(W, 4, 0.05, 28)
        tr = L[L.treated]
        r = {}
        for dl in DELTAS:
            var, lst, worth_true, worth_plan = [], 0.0, [], []
            for w in W[::4]:
                p = np.load(os.path.join(d, f"{cp.date(w['T'])}.npz"))["p"].astype(np.float64)
                q = shift_to(p, float(p.mean()) + dl) if dl else p
                v = w["rate"] * an.H * (1 - an.RET) * an.EUR          # usual 56-day spend, EUR, net of returns
                var.append(float((q * v).sum()))
                on = np.isin(w["ids"], tr.cid.values[tr["T"].values == w["T"]])
                lst += float((q[on] * v[on]).sum())
                worth_true.append(int((q * v * 0.10 * an.MARGIN > 1.0).sum()))
                worth_plan.append(int((p * v * 0.10 * an.MARGIN > 1.0).sum()))
            r[f"{dl:+.2f}"] = {"var_window": float(np.mean(var)), "list_var_year": lst,
                               "list_margin_10": lst * 0.10 * an.MARGIN, "worth_true": float(np.mean(worth_true)),
                               "worth_plan": float(np.mean(worth_plan)),
                               "level_plan": float(np.mean([np.load(os.path.join(d, f"{cp.date(w['T'])}.npz"))["p"].mean()
                                                            for w in W[::4]]))}
        res[str(s)] = r
        print(f"s{s}: " + "; ".join(f"{k}: VaR {v['var_window'] / 1e3:.0f}k list margin {v['list_margin_10'] / 1e3:.1f}k "
                                    f"worth {v['worth_true']:.0f}" for k, v in r.items()), flush=True)
    json.dump(res, open(os.path.join(DIR, "scenarios.json"), "w"), indent=1)


def replan(anchor):
    import nowcast as nc
    os.makedirs(DIR, exist_ok=True)
    tx = cp._load("full")
    R = nc.series(tx, start=START[anchor])
    weeks = [r["t"] for r in R if r["t"] >= cp.day("2019-10-22") - (0 if anchor == "tuesday" else 3)]
    rows = []
    for T in weeks:
        plan = nc.fit_predict(R, T, nc.SETS["market"], 0)[0]
        sig = nc.fit_predict(R, T, nc.SETS["first 7 days alone"], 7)[0]
        if np.isfinite(plan) and np.isfinite(sig):
            rows.append({"T": cp.date(T), "actual": nc.value(R, T, "r"), "plan": plan, "signal": sig})
    json.dump(rows, open(os.path.join(DIR, f"replan_{anchor}.json"), "w"), indent=1)
    print(f"{anchor}: {len(rows)} weeks", flush=True)


def report(out_md=os.path.join(HERE, "BUDGET_SCENARIOS.md")):
    S = json.load(open(os.path.join(DIR, "scenarios.json")))
    g = lambda k, f: np.array([S[s][k][f] for s in S])   # noqa: E731
    base_var, base_m = g("+0.00", "var_window"), g("+0.00", "list_margin_10")
    out = []
    say = out.append
    say("# Budget scenarios for a market shift")
    say("")
    say("*For the CRM lead. Villoid replica, five samples, the C112 year's 13 four-weekly waves of the 5% value list "
        "(28-day cap, 10% holdout), 10% win-back, 50% margin, 35% returns, €409 per data unit. "
        "\"Plan\" = the churn model's level. \"True\" = the level the market actually delivers. The list is picked "
        "by the plan, as it would be. Sources: `budget.py`, `analysis_fresh_level.md` (C141), `analysis_nowcast.md` "
        "(C131).*")
    say("")
    say(f"The plan's churn level averages {np.mean(g('+0.00', 'level_plan')):.0%} of the active base. On the four fresh "
        "dates the true level was off by −11 to +7 points in the two COVID windows (C141).")
    say("")
    say("| true level vs plan | value at risk per 8-week window | the 5% list: margin a year at 10% | customers a €1 "
        "contact pays for, per wave | what the plan says |")
    say("|---|---|---|---|---|")
    for k, lab in (("-0.10", "10 points lower"), ("-0.05", "5 points lower"), ("+0.00", "as planned"),
                   ("+0.05", "5 points higher"), ("+0.10", "10 points higher")):
        var, m = g(k, "var_window"), g(k, "list_margin_10")
        wt, wp = g(k, "worth_true"), g(k, "worth_plan")
        say(f"| {lab} | €{var.mean() / 1e3:,.0f}k ({(var / base_var - 1).mean():+.0%}; €{var.min() / 1e3:,.0f}k – "
            f"€{var.max() / 1e3:,.0f}k) | €{m.mean() / 1e3:,.1f}k ({(m / base_m - 1).mean():+.0%}; €{m.min() / 1e3:,.1f}k – "
            f"€{m.max() / 1e3:,.1f}k) | {wt.mean():,.0f} ({wt.min():,.0f} – {wt.max():,.0f}) | {wp.mean():,.0f} |")
    say("")
    say("In brackets: the change against the plan, and the lowest and highest of the five samples.")
    say("")
    R = {a: json.load(open(os.path.join(DIR, f"replan_{a}.json"))) for a in ("tuesday", "friday")
         if os.path.exists(os.path.join(DIR, f"replan_{a}.json"))}
    rows = R.get("tuesday", [])
    fr = R.get("friday", [])
    act = np.array([r["actual"] for r in rows])
    plan = np.array([r["plan"] for r in rows])
    sig = np.array([r["signal"] for r in rows])
    big = np.abs(plan - act) > 0.05
    say("**When to re-plan** (full H&M, weekly from Oct 2019 to Jul 2020; the plan is the market nowcast at the "
        "window's start. A week in, the share of the active base that has bought again gives the first-week "
        "nowcast. Re-plan to it when it differs from the plan by more than θ):")
    say("")
    say(f"| θ (points) | weeks it fires ({len(rows)}) | level error before → after (mean, points) | of the {int(big.sum())} weeks "
        "the plan missed by > 5 points, caught |")
    say("|---|---|---|---|")
    summ = {}
    for th in THETAS:
        fire = np.abs(sig - plan) > th / 100
        after = np.where(fire, sig, plan)
        say(f"| {th:.0f} | {int(fire.sum())} ({fire.mean():.0%}) | {100 * np.abs(plan - act).mean():.1f} → "
            f"{100 * np.abs(after - act).mean():.1f} | {int((fire & big).sum())} |")
        summ[th] = {"fires": int(fire.sum()), "mae_before": float(100 * np.abs(plan - act).mean()),
                    "mae_after": float(100 * np.abs(after - act).mean()), "caught": int((fire & big).sum())}
    say("")
    if fr:
        FRESH = ["2019-11-22", "2020-01-17", "2020-03-13", "2020-05-08"]
        f4 = [r for r in fr if r["T"] in FRESH]
        say("On the four fresh dates (C141), with θ = 3: " + "; ".join(
            f"{r['T']}: plan {100 * (r['plan'] - r['actual']):+.1f}, signal {100 * (r['signal'] - r['actual']):+.1f}"
            f" → {'re-plan' if abs(r['signal'] - r['plan']) > 0.03 else 'keep the plan'}" for r in f4) + " (points against the "
            "actual level).")
        say("")
    t3 = summ[3.0]
    lo, hi = g("-0.10", "list_margin_10"), g("+0.10", "list_margin_10")
    say("**The rule:**")
    say("1. **Budget a range, not a point.** Plan the level from the market nowcast, or from the same weeks last "
        "year where they exist. Carry the ±10-point rows as the low and high case: value at risk −21% to +24% a "
        f"window, and the 5% list's margin €{lo.mean() / 1e3:,.1f}k to €{hi.mean() / 1e3:,.1f}k a year at 10% "
        "win-back.")
    say("2. **One week into each 8-week window, re-check.** Compare the first-week nowcast, built from the share of "
        "the active base that has bought again, with the plan.")
    say(f"   - If it is more than **3 points** away, re-plan the window's value at risk and the size of any paid contact "
        f"list.")
    say(f"   - On H&M that fired in {t3['fires']} of {len(rows)} weeks and cut the level error from "
        f"{t3['mae_before']:.1f} to {t3['mae_after']:.1f} points. It caught {t3['caught']} of the {int(big.sum())} "
        "weeks the plan missed by more than 5 points.")
    say("3. **Do not expect it to catch a shock.** At the lockdown date the first week still looked like the plan "
        "(−7.6 against −10.1 points), so the rule did not fire on any fresh date. The range in point 1 is the real "
        "protection.")
    say("4. **Keep the list itself.** Who is on it does not depend on the level; only its euro value does, and the "
        "number of customers worth a paid contact. That number moves from about 1,000 to 2,400 a wave across ±10 "
        "points, so re-size a paid-social budget, not the email list.")
    say("")
    json.dump({"scenarios": S, "replan": summ, "big": int(big.sum()), "weeks": len(rows)},
              open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["scenarios", "replan", "report"])
    a.add_argument("anchor", nargs="?", default="tuesday")
    x = a.parse_args()
    cp._watchdog(585)
    {"scenarios": scenarios, "replan": lambda: replan(x.anchor), "report": report}[x.cmd]()


if __name__ == "__main__":
    main()
