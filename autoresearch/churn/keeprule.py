"""C144: the early-winner loop's six-part keep rule (autoresearch/early/program.md on claude/early-v3-ca58e3,
"Added in E131") applied to this loop's kept steps, from the per-window logs (results_windows.tsv) and C140.

Translated to this loop (six test windows, merge bar +0.0005, full-run seed sd 0.00019):
  1 two seeds   the step and its base judged on the mean of seeds 0 and 1 (+0.0005, at most 2 of 6 windows down)
  2 breadth     at least 5 of 6 windows up on that mean
  3 recency     a gain on the mean of the last two windows (2020-06-02, 2020-07-28)
  4 part by part  a bundle of separable parts is judged part by part (only where the parts were logged)
  5 second scoring at the deployment's design: the Villoid replica (five samples x four fresh dates, C140; the step
                removed from the final model). Fails if the step's mean gain there is <= 0.
  6 fresh period  the four fresh dates on full H&M (C140): fails if the final model without the step scores higher
Verdict as in the early loop: fail 1-3 -> rejected; pass 1-3, fail 5 -> to rule 6; then rule 6 decides.
Caveats: rules 5 and 6 use ablations from the final model (overlap shrinks early steps); seed 1 was logged for
only some steps.

usage: keeprule.py [--out analysis_keeprule.md]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# step: (label, base runs {seed: (commit, bet)}, step runs {seed: (commit, bet)}, C140 key, bundle note)
STEPS = [
    ("C1", "lifetime model as input (BG/NBD)", {0: ("61e1364", "base"), 1: ("61e1364", "noise")},
     {0: ("8e206d9", "C1")}, "no_lifetime", "5 BG/NBD outputs, one model: not separable"),
    ("C2", "rich RFM (windows, decay, gaps, overdue)", {0: ("8e206d9", "C1")}, {0: ("4a65282", "C2")}, None,
     "bundle of 4 families, parts not logged"),
    ("C4", "what they buy (mix)", {0: ("4a65282", "C2")}, {0: ("15c2bfa", "C4")}, "no_mix",
     "bundle (discount, price, online share, departments, fading department), parts not logged"),
    ("C5", "customer attributes", {0: ("15c2bfa", "C4")}, {0: ("97cff2e", "C5")}, "no_attributes",
     "parts logged: age alone +0.0016, flags on top +0.0018 (both over the bar)"),
    ("C9", "same season last year", {0: ("b558392", "C7")}, {0: ("155543f", "C9")}, "no_season",
     "one block of 5 related features"),
    ("C10c", "neighbours (postal-code churn)", {0: ("155543f", "C9")},
     {0: ("e27c371", "C10"), 1: ("009006a", "C10")}, "no_neighbours", "rate and code size; size not logged apart"),
    ("C19b", "co-buyers (product and article churn)", {0: ("e27c371", "C10"), 1: ("009006a", "C10")},
     {0: ("297c261", "C19"), 1: ("297c261", "C19")}, "no_cobuyers",
     "parts logged: product level alone (C19) +0.0005, article level on top +0.0001"),
    ("C20", "postal rate over the whole population", {0: ("297c261", "C19"), 1: ("297c261", "C19")},
     {0: ("c32b09e", "C20"), 1: ("28e86d6", "C20")}, "no_neighbours", "a change of computation, not a bundle"),
    ("C25/C29", "DART boosting", {0: ("c32b09e", "C20"), 1: ("28e86d6", "C20")},
     {0: ("b6b12cf", "C29"), 1: ("d274068", "C29")}, "no_dart", "DART plus the placeholder-NaN fix (C29, +0.0000)"),
    ("C35", "market state", {0: ("b6b12cf", "C29"), 1: ("d274068", "C29")},
     {0: ("3d631ad", "C35"), 1: ("4ca39de", "C35")}, "no_market", "2 features: online share, units vs a year earlier"),
]
LAST2 = ["2020-06-02", "2020-07-28"]


def load():
    R = {}
    for r in csv.DictReader(open(os.path.join(HERE, "results_windows.tsv")), delimiter="\t"):
        if r["mode"] == "full":
            R[(r["commit"], r["bet"], int(r["seed"]), r["window"])] = float(r["ap"])
    return R


def series(R, runs, windows):
    """Per-window AP, mean over the seeds given."""
    return np.array([np.mean([R[(c, b, s, w)] for s, (c, b) in runs.items()]) for w in windows]), sorted(runs)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=os.path.join(HERE, "analysis_keeprule.md"))
    x = a.parse_args()
    R = load()
    windows = sorted({k[3] for k in R})
    F = json.load(open(os.path.join(HERE, ".cache", "fresh", "summary.json")))["steps"]
    out = []
    say = out.append
    say("# C144: the early-winner loop's keep rule applied to this loop's kept steps")
    say("")
    say("The rule of `autoresearch/early/program.md` (E131), translated to six windows and this loop's merge bar "
        "(+0.0005): 1 two seeds, 2 at least 5 of 6 windows up, 3 a gain on the last two windows, 4 bundles part by "
        "part, 5 a second scoring at the deployment's design (the replica, C140), 6 a fresh-period check (the four "
        "fresh dates, C140). Rules 1–3 replay the logged per-window results. Where seed 1 was not logged, the seed-0 "
        "figures are used and rule 1 is marked as not checked.")
    say("")
    say("| step | seeds (base / step) | gain, 2-seed mean | windows up | last two windows | 1–3 | 4 (parts) | 5: replica | 6: fresh H&M | verdict |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    summ = []
    for key, lab, base, step, fk, note in STEPS:
        common = sorted(set(base) & set(step)) or [0]
        b, _ = series(R, {s: base[s] for s in common}, windows)
        t, _ = series(R, {s: step[s] for s in common}, windows)
        d = t - b
        gain, up, down = float(d.mean()), int((d > 0).sum()), int((d < 0).sum())
        rec = float(d[[windows.index(w) for w in LAST2]].mean())
        two = len(common) == 2
        r1 = gain >= 0.0005 and down <= 2
        r2 = up >= 5
        r3 = rec > 0
        p13 = r1 and r2 and r3
        r5 = F[fk]["fresh_replica"] if fk else None
        r6 = F[fk]["fresh_hm"] if fk else None
        if not p13:
            verdict = "rejected (" + ", ".join(n for n, ok in (("1", r1), ("2", r2), ("3", r3)) if not ok) + ")"
        elif r5 is not None and r5 <= 0:
            verdict = "to rule 6: " + ("switched off" if r6 is not None and r6 < 0 else "kept")
        elif r6 is not None and r6 < 0:
            verdict = "rule 6 fails: switch off"
        else:
            verdict = "kept" + ("" if fk else " (no fresh-date check)")
        say(f"| {key} {lab} | {'0+1' if two else '0 only'} | {gain:+.4f} | {up}/6 | {rec:+.4f} | "
            f"{'pass' if p13 else 'fail'}{'' if two else ' (1 not checked)'} | {note} | "
            f"{'–' if r5 is None else f'{r5:+.4f}'} | {'–' if r6 is None else f'{r6:+.4f}'} | {verdict} |")
        summ.append({"step": key, "label": lab, "two_seeds": two, "gain": gain, "up": up, "down": down,
                     "last2": rec, "r1": r1, "r2": r2, "r3": r3, "replica": r5, "fresh": r6, "verdict": verdict})
    say("")
    rej = [s["step"] for s in summ if s["verdict"].startswith("rejected")]
    off = [s["step"] for s in summ if "switch" in s["verdict"]]
    n1 = sum(not s["two_seeds"] for s in summ)
    say(f"- **Rules 1–3 would have rejected:** {', '.join(rej) if rej else 'none'}. Rule 1 could not be checked for "
        f"{n1} of {len(summ)} steps: seed 1 was logged only from C10c on, and for C10c only on the step's side. "
        "C9 passes rule 3 by +0.0001 only.")
    say("- **Rule 4 would have rejected one part:** C19b's article-level churn, +0.0001 on top of the product level "
        "(+0.0005). C5's two parts (age, flags) each clear the bar. For C2 and C4 the parts were never logged.")
    say("- **Rule 5 (the replica) fails nothing:** every step is positive at Villoid's size, DART most (+0.0063).")
    say(f"- **Rule 6 (the fresh dates) would switch off {', '.join(off) if off else 'none'}:** same season, DART and "
        "market state, the three steps whose logged gains were nearest the bar. As the early loop found (E132), "
        "the whole model the verdict implies must then be checked, not each part alone: that is C142's "
        "pre-registered test.")
    json.dump(summ, open(os.path.join(HERE, ".cache", "fresh", "keeprule_summary.json"), "w"), indent=1)
    open(x.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {x.out}")


if __name__ == "__main__":
    main()
