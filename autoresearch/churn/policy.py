"""C137 (SIMULATION): choosing the action per customer. Villoid replica, five samples, the 13 four-weekly waves of
the C112 year (28-day cap, the 10% holdout never contacted).

Each active customer i in a wave has q = the churn model's P(churn) (taken as the truth, as in C102) and
v = the usual 56-day spend net of 35% returns (C119): trailing-180-day spend x 56/180 x EUR 409 x 0.65. A message
raises the 56-day return probability by tau = a g(q), g one of C102's three shapes (mid-risk 4q(1-q), risk q,
sleeping dogs 4q(1-q) - 0.6(1-q)^3), a set so the wave's mean tau is 3 points, tau kept within the probability
range. Actions and their expected margin (50% gross margin):
  nothing   0
  email     0.5 tau v - EUR 0.002                         (only customers with the newsletter flag, C121's proxy)
  voucher   0.5 tau_v v - 0.002 - 5 (1 - q + tau_v)       a EUR 5 voucher by email (flagged only); tau_v = 2 tau
                                                          (assumed), paid by everyone who buys in the window (C72)
  social    0.5 tau v - EUR 1.00                          paid social (C118's mid cost), anyone
Policies, each a table over cells (risk band x value band: quintiles of q and of v, flagged and unflagged apart)
giving the action with the highest mean expected margin in the cell:
  A   email the 5% value list (cadence (a)), the flagged on it; vouchers never        (today's recommendation)
  A+  email every flagged customer whenever the cap allows (the table with email or nothing, built on the case's
      assumption that win-back is a share of the value at risk, i.e. uplift proportional to q)
  U   the full table (nothing / email / voucher / social) built on that same assumption: action choice without
      knowing uplift
  Ke  email or nothing, built on the true shape: whom not to email, once uplift is known
  K   the full table built on the true shape: action choice once uplift is known
Each policy's year is evaluated under each true shape. The nudge is left out (it is the same in every policy).

usage: policy.py run | report
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import churn_prepare as cp  # noqa: E402
import annual as an  # noqa: E402

DIR = os.path.join(HERE, ".cache", "policy")
SHAPES = {"mid-risk": lambda q: 4 * q * (1 - q), "risk": lambda q: q,
          "sleeping dogs": lambda q: 4 * q * (1 - q) - 0.6 * (1 - q) ** 3}
MEAN_TAU, VM, VOUCHER, SOCIAL, EMAIL, MARGIN = 0.03, 2.0, 5.0, 1.0, 0.002, 0.5
ACTIONS = ["nothing", "email", "voucher", "social"]
NB = 5


def tau(q, shape):
    g = SHAPES[shape](q)
    t = MEAN_TAU / g.mean() * g
    return np.clip(t, -(1 - q), q)


def margins(q, v, shape, vm=VM):
    t = tau(q, shape)
    tv = np.clip(vm * t, -(1 - q), q)
    return np.column_stack([np.zeros_like(q), MARGIN * t * v - EMAIL,
                            MARGIN * tv * v - EMAIL - VOUCHER * (1 - q + tv), MARGIN * t * v - SOCIAL])


def waves(s):
    W = an.load_weeks(s)
    d = an.setup(s)
    flag = an.consent_flag()
    out = []
    for w in W[::4]:
        z = np.load(os.path.join(d, f"{cp.date(w['T'])}.npz"))
        q = z["p"].astype(np.float64)
        v = z["trail"].astype(np.float64) * cp.HORIZON / cp.LOOKBACK * an.EUR * (1 - an.RET)
        out.append({"T": w["T"], "ids": w["ids"], "q": q, "v": v, "hold": w["hold"],
                    "flag": flag[np.minimum(w["ids"], len(flag) - 1)], "elv": w["elv"]})
    return W, out


def cells(V):
    qa = np.concatenate([w["q"] for w in V])
    va = np.concatenate([w["v"] for w in V])
    qe, ve = np.quantile(qa, np.linspace(0, 1, NB + 1)[1:-1]), np.quantile(va, np.linspace(0, 1, NB + 1)[1:-1])
    for w in V:
        w["cell"] = np.digitize(w["q"], qe) * NB + np.digitize(w["v"], ve) + NB * NB * w["flag"].astype(int)
    return qe, ve


def table(V, shape, allowed, vm=VM):
    """Per cell (2 x NB x NB), the allowed action with the highest mean expected margin under `shape`."""
    S = np.zeros((2 * NB * NB, 4))
    C = np.zeros(2 * NB * NB)
    for w in V:
        M = margins(w["q"], w["v"], shape, vm)
        np.add.at(S, w["cell"], M)
        np.add.at(C, w["cell"], 1)
    mean = S / np.maximum(C, 1)[:, None]
    ok = np.zeros((2 * NB * NB, 4), bool)
    ok[:, 0] = True
    for a in allowed:
        j = ACTIONS.index(a)
        ok[:, j] = True
        if a in ("email", "voucher"):
            ok[:NB * NB, j] = False                       # unflagged cells: no email
    return np.argmax(np.where(ok, mean, -np.inf), axis=1)


def evaluate(V, act_of, shape, vm=VM):
    """act_of(w, eligible) -> action index per customer; the year's margin under the true shape, with the cap."""
    last, total, n = {}, 0.0, np.zeros(4, int)
    for w in V:
        ll = np.array([last.get(int(c), -10 ** 6) for c in w["ids"]])
        elig = ~w["hold"] & ~((w["T"] - ll > 0) & (w["T"] - ll <= 28))
        a = np.where(elig, act_of(w, elig), 0)
        M = margins(w["q"], w["v"], shape, vm)
        total += float(M[np.arange(len(a)), a].sum())
        n += np.bincount(a, minlength=4)
        for c in w["ids"][a > 0]:
            last[int(c)] = w["T"]
    return total, n


def value_list_actions(W, V):
    L, _ = an.run_cadence(W[::4], 1, 0.05, 28)
    byT = {T: set(map(int, g.cid[g.treated])) for T, g in L.groupby("T")}

    def act(w, elig):
        on = np.array([int(c) in byT.get(w["T"], ()) for c in w["ids"]])
        return np.where(on & w["flag"], 1, 0)
    return act


def run():
    os.makedirs(DIR, exist_ok=True)
    res = {}
    for s in range(5):
        W, V = waves(s)
        cells(V)
        r = {}
        tabs = {}
        for vm in (VM, 3.0):
            tabs[f"A+|{vm}"] = table(V, "risk", ["email"], vm)
            tabs[f"U|{vm}"] = table(V, "risk", ["email", "voucher", "social"], vm)
            for sh in SHAPES:
                tabs[f"Ke|{sh}|{vm}"] = table(V, sh, ["email"], vm)
                tabs[f"K|{sh}|{vm}"] = table(V, sh, ["email", "voucher", "social"], vm)
        A = value_list_actions(W, V)
        for vm in (VM, 3.0):
            for sh in SHAPES:
                pol = {"A": A, "A+": lambda w, e, t=tabs[f"A+|{vm}"]: t[w["cell"]],
                       "U": lambda w, e, t=tabs[f"U|{vm}"]: t[w["cell"]],
                       "Ke": lambda w, e, t=tabs[f"Ke|{sh}|{vm}"]: t[w["cell"]],
                       "K": lambda w, e, t=tabs[f"K|{sh}|{vm}"]: t[w["cell"]]}
                for nm, f in pol.items():
                    tot, n = evaluate(V, f, sh, vm)
                    r[f"{nm}|{sh}|{vm}"] = {"margin": tot, "actions": n.tolist()}
        res[str(s)] = r
        if s == 0:
            json.dump({k: v.tolist() for k, v in tabs.items()}, open(os.path.join(DIR, "tables_s0.json"), "w"))
        print(f"s{s}: " + "; ".join(f"{sh}: " + " ".join(f"{nm} {r[f'{nm}|{sh}|{VM}']['margin'] / 1e3:.1f}k"
                                                          for nm in ("A", "A+", "U", "Ke", "K")) for sh in SHAPES),
              flush=True)
    json.dump(res, open(os.path.join(DIR, "run.json"), "w"), indent=1)


def report(out_md=os.path.join(HERE, "analysis_policy.md")):
    R = json.load(open(os.path.join(DIR, "run.json")))
    T = json.load(open(os.path.join(DIR, "tables_s0.json")))
    ss = list(R)
    g = lambda k: np.array([R[s][k]["margin"] for s in ss])   # noqa: E731
    out = []
    say = out.append
    say("# C137 (SIMULATION): choosing the action per customer")
    say("")
    say("Villoid replica, five samples, the C112 year's 13 four-weekly waves (28-day cap, 10% holdout). The churn "
        "model's P(churn) taken as the truth; a message's uplift follows one of C102's three shapes (mean 3 points); "
        "a €5 voucher doubles it and is paid by everyone who buys; value net of 35% returns; email €0.002 to the "
        "newsletter-flagged only, paid social €1 to anyone. Policies are tables over 50 cells (5 risk bands × 5 value "
        "bands × flagged or not). Margin a year, mean of the samples (lowest – highest), the nudge left out.")
    say("")
    lab = {"A": "A: email the 5% value list (today)", "A+": "A+: email every flagged customer the cap allows",
           "U": "U: action table on the case's assumption (uplift ∝ risk)", "Ke": "Ke: email or not, true uplift known",
           "K": "K: action table, true uplift known"}
    say("| policy | " + " | ".join(f"true shape: {sh}" for sh in SHAPES) + " |")
    say("|---|---|---|---|")
    summ = {}
    for nm in ("A", "A+", "U", "Ke", "K"):
        cells_ = []
        for sh in SHAPES:
            m = g(f"{nm}|{sh}|{VM}")
            d = m - g(f"A|{sh}|{VM}")
            cells_.append(f"€{m.mean() / 1e3:,.1f}k" + ("" if nm == "A" else f" ({d.mean() / 1e3:+,.1f}k)"))
            summ[f"{nm}|{sh}"] = {"margin": float(m.mean()), "min": float(m.min()), "max": float(m.max()),
                                  "vs_A": float(d.mean())}
        say(f"| {lab[nm]} | " + " | ".join(cells_) + " |")
    say("")
    say("In brackets: against A. With the voucher tripling the message's effect instead of doubling it: " + "; ".join(
        f"{sh}: U {g(f'U|{sh}|3.0').mean() / 1e3:,.1f}k, K {g(f'K|{sh}|3.0').mean() / 1e3:,.1f}k" for sh in SHAPES)
        + ".")
    say("")
    acts = {nm: np.array([R[s][f"{nm}|mid-risk|{VM}"]["actions"] for s in ss]).mean(0) for nm in ("A", "A+", "U", "K")}
    say("Contacts a year under the mid-risk shape (email / voucher / paid social, mean of the samples): " + "; ".join(
        f"{nm} {int(a[1]):,} / {int(a[2]):,} / {int(a[3]):,}" for nm, a in acts.items()) + ".")
    say("")
    d = lambda a, b, sh: g(f"{a}|{sh}|{VM}") - g(f"{b}|{sh}|{VM}")   # noqa: E731
    say(f"- **Most of the gain over today's list is depth, not action choice.** Emailing every flagged customer the "
        f"cap allows (A+) earns {d('A+', 'A', 'mid-risk').mean() / 1e3:+,.1f}k, {d('A+', 'A', 'risk').mean() / 1e3:+,.1f}k "
        f"and {d('A+', 'A', 'sleeping dogs').mean() / 1e3:+,.1f}k a year over the 5% list under the three shapes, as "
        "CASE_NUMBERS §9 and §12 found with a flat win-back: email is nearly free, so whoever responds at all is "
        "worth an email. This rests on uplift reaching beyond the top 5%, which only a test can show.")
    say(f"- **Choosing the action without knowing uplift adds nothing:** the table built on the case's assumption (U) "
        f"against A+: €{d('U', 'A+', 'mid-risk').mean():+,.0f}, €{d('U', 'A+', 'risk').mean():+,.0f} and "
        f"€{d('U', 'A+', 'sleeping dogs').mean():+,.0f} a year. It sends paid social and a few vouchers to the "
        "highest-risk, highest-value cells, which is right only if uplift rises with risk.")
    say(f"- **Once uplift is known, the choice adds €{d('K', 'A+', 'mid-risk').mean() / 1e3:,.1f}k a year under the "
        f"mid-risk shape and €{d('K', 'A+', 'sleeping dogs').mean() / 1e3:,.1f}k under sleeping dogs** "
        f"(+{d('K', 'A+', 'mid-risk').mean() / g(f'A+|mid-risk|{VM}').mean():.0%} and "
        f"+{d('K', 'A+', 'sleeping dogs').mean() / g(f'A+|sleeping dogs|{VM}').mean():.0%}), and "
        f"€{d('K', 'A+', 'risk').mean():+,.0f} under the risk shape. Nearly all of it is paid social to unflagged "
        "high-value customers in the bands that respond (low and middle risk under mid-risk). Whom not to email "
        "(Ke) adds nothing: no cell's average email loses money, even with sleeping dogs.")
    say("- **The €5 voucher does not pay its way** on this base: every buyer redeems it. With the voucher doubling "
        "the message's effect it wins only the top risk and value cell, and only if uplift rises with risk; tripling "
        "it, it wins the top value band in the upper two or three risk bands, yet the year's margin moves by less "
        "than €0.1k.")
    say("- **Order of work:** email every consented customer first (the depth gain needs no uplift model, only the "
        "holdout to confirm it), then randomise paid social and vouchers by cell to learn uplift (C102: the waves "
        "needed), and only then let the table choose actions.")
    say("")
    letter = {0: "·", 1: "E", 2: "V", 3: "S"}
    for key, title in ((f"U|{VM}", "U (case's assumption)"), (f"K|mid-risk|{VM}", "K, mid-risk"),
                       (f"K|risk|{VM}", "K, risk"), (f"K|sleeping dogs|{VM}", "K, sleeping dogs")):
        t = np.array(T[key])
        say(f"**{title}** (sample 0; rows: risk band, lowest first; columns: value band, lowest first; flagged | "
            "unflagged; · nothing, E email, V voucher, S paid social):")
        say("")
        say("| risk band | flagged | unflagged |")
        say("|---|---|---|")
        for qb in range(NB):
            fl = "".join(letter[t[NB * NB + qb * NB + vb]] for vb in range(NB))
            un = "".join(letter[t[qb * NB + vb]] for vb in range(NB))
            say(f"| {qb + 1} | `{fl}` | `{un}` |")
        say("")
    json.dump(summ, open(os.path.join(DIR, "summary.json"), "w"), indent=1)
    open(out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {out_md}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["run", "report"])
    x = a.parse_args()
    cp._watchdog(585)
    run() if x.cmd == "run" else report()


if __name__ == "__main__":
    main()
