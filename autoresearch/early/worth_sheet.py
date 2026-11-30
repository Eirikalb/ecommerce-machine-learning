"""E115: the five-sample margin gains as inputs for a Villoid-accounts calculation (VILLOID_WORTH.md table).

Usage: python worth_sheet.py <out markdown> shape=<csv> shape_nohm=<csv> combo=<csv> combo_nohm=<csv>
       ds=<csv> ds_nohm=<csv>
Inputs are the per-sample levels written by shape_sim.py / combo_sim.py / dropship_sim.py with --csv (each launch's own
weekly sales). Per scenario and sample: the counting rule's margin and the model's margin, as % of the best possible
season margin; gain = model - counting (points); ratio = model / counting - 1. Flat valuation (price 1, cost 0.40,
outlet 0.20) is the accounts-like one; the lookup ratio adds the churn study's new-customer value and is shown apart.
Ranges are min-max over the five samples.
"""
import sys

import pandas as pd

OUT = sys.argv[1]
F = dict(a.split("=", 1) for a in sys.argv[2:])
GM = 244.4   # MNOK, Villoid's 2025 gross margin as given for the case page
# E118 (optional): per-sample scope shares (scope_share.py, calendar 2019, sales value) for the scope-adjusted column
SCOPE = {}
if "scope" in F:
    _s = pd.read_csv(F["scope"])
    _s = _s[(_s["year"] == "2019") & _s["data"].str.startswith("replica")]
    _s["sample"] = _s["data"].str.split().str[-1].astype(int)
    SCOPE = {k: _s[_s["category"] == c].set_index("sample")["value_share"]
             for k, c in (("core", "new, weeks 2-8, in sim scope"), ("broad", "new, weeks 1-8"))}


def best(df, keys, rule_col="rule"):
    """per-sample levels at the share that is best on the mean over samples"""
    m = df.groupby(keys + ["f"])["pct"].mean()
    fb = m.groupby(level=keys).idxmax().map(lambda t: t[-1])
    out = df.merge(fb.rename("fb").reset_index(), on=keys)
    return out[out["f"] == out["fb"]]


rows = []
for tag, model in (("", "full"), ("_nohm", "conservative")):
    sh = pd.read_csv(F["shape" + tag])
    sh = sh[sh["shape"] == "own"]
    b = best(sh, ["val", "L", "rule"])
    for L in (2, 4):
        for val in ("flat", "lookup"):
            n = b[(b["val"] == val) & (b["L"] == L) & (b["rule"] == "naive")].set_index("sample")
            mo = b[(b["val"] == val) & (b["L"] == L) & (b["rule"] == "model")].set_index("sample")
            rows.append({"scenario": "today's terms: department totals right, model buying within departments",
                         "model": model, "lead": f"{L} weeks", "val": val, "naive": n["pct"], "mdl": mo["pct"],
                         "fn": n["f"].iloc[0], "fm": mo["f"].iloc[0]})
    co = pd.read_csv(F["combo" + tag])
    co = co[co["shape"] == "own"]
    for L in (2, 4):
        for val in ("flat", "lookup"):
            n = co[(co["val"] == val) & (co["L"] == L) & (co["rule"] == "naive") & (co["share"] == "ly")].set_index("sample")
            mo = co[(co["val"] == val) & (co["L"] == L) & (co["rule"] == "model") & (co["share"] == "fc")].set_index("sample")
            rows.append({"scenario": "with open-to-buy: department budgets by the forecast (vs last year's shares) "
                                     "+ model buying (windows 2-6)", "model": model, "lead": f"{L} weeks", "val": val,
                         "naive": n["pct"], "mdl": mo["pct"], "fn": n["f"].iloc[0], "fm": mo["f"].iloc[0]})
    ds = pd.read_csv(F["ds" + tag])
    ds = ds[(ds["shape"] == "own") & (ds["f"] == 1.0)]
    for share in (0.4, 1.0):
        for val in ("flat", "lookup"):
            d = ds[(ds["val"] == val) & (ds["share"] == share)].set_index("sample")
            rows.append({"scenario": f"{share:.0%} of departments on drop-ship terms (others: 4-week reorders, "
                                     "100% pre-buy)", "model": model, "lead": "4 weeks / drop-ship", "val": val,
                         "naive": d["naive"], "mdl": d["model"], "fn": 1.0, "fm": 1.0})


def rg(v, fmt):
    return f"{fmt.format(v.mean())} ({fmt.format(v.min())} to {fmt.format(v.max())})"


sc_h = (" | scope-adjusted: 244.4 x core scope x ratio | 244.4 x broad scope x ratio" if SCOPE else "")
lines = ["| scenario | model | lead time | counting rule, % of max | model, % of max | gain, points | "
         "ratio model / counting - 1 | same ratio incl. new-customer value (lookup) | 244.4 MNOK x ratio" + sc_h + " |",
         "|---|---|---|---|---|---|---|---|---|" + ("---|---|" if SCOPE else "")]
for r in [r for r in rows if r["val"] == "flat"]:
    lk = next(x for x in rows if x["val"] == "lookup" and x["scenario"] == r["scenario"] and x["model"] == r["model"]
              and x["lead"] == r["lead"])
    ratio = r["mdl"] / r["naive"] - 1
    ratio_l = lk["mdl"] / lk["naive"] - 1
    sc_c = (f" | {rg(GM * SCOPE['core'] * ratio, '{:.1f}')} | {rg(GM * SCOPE['broad'] * ratio, '{:.1f}')}"
            if SCOPE else "")
    lines.append(f"| {r['scenario']} | {r['model']} | {r['lead']} | {rg(r['naive'], '{:.1f}%')} | "
                 f"{rg(r['mdl'], '{:.1f}%')} | {rg(r['mdl'] - r['naive'], '{:+.2f}')} | "
                 f"{rg(100 * ratio, '{:+.1f}%')} | {rg(100 * ratio_l, '{:+.1f}%')} | "
                 f"{rg(GM * ratio, '{:.1f}')}{sc_c} |")
if SCOPE:
    lines += ["", f"Scope shares (calendar 2019, sales value, replica): core = new launches in weeks 2-8 in the "
              f"simulated departments {rg(100 * SCOPE['core'], '{:.1f}%')}; broad = all new launches in their first 8 "
              f"weeks {rg(100 * SCOPE['broad'], '{:.1f}%')}. Each sample's scope is paired with the same sample's ratio."]

# E119: the counting retailer's department plan (the model keeps forecast budgets); per-sample, own weeks, flat
lines += ["", "Which department plan the counting retailer has today (E119; windows 2-6, own weeks, flat; the model "
          "uses forecast budgets):", "", "| model | lead time | counting retailer's plan | counting base | "
          "ratio model / counting - 1 |" + (" scope-adjusted, core | broad |" if SCOPE else ""),
          "|---|---|---|---|---|" + ("---|---|" if SCOPE else "")]
for tag, model in (("", "full"), ("_nohm", "conservative")):
    co = pd.read_csv(F["combo" + tag])
    co = co[(co["shape"] == "own") & (co["val"] == "flat")]
    for L in (2, 4):
        mo = co[(co["L"] == L) & (co["rule"] == "model") & (co["share"] == "fc")].set_index("sample")["pct"]
        for sh, lab in (("ly", "last year's shares"), ("trend", "last year's shares x 8-week trend"),
                        ("blend", "half last year's shares, half the forecast"), ("fc", "the forecast's shares")):
            n = co[(co["L"] == L) & (co["rule"] == "naive") & (co["share"] == sh)].set_index("sample")["pct"]
            if n.empty:
                continue
            ratio = mo / n - 1
            sc_c = (f" {rg(GM * SCOPE['core'] * ratio, '{:.1f}')} | {rg(GM * SCOPE['broad'] * ratio, '{:.1f}')} |"
                    if SCOPE else "")
            lines.append(f"| {model} | {L} weeks | {lab} | {rg(n, '{:.1f}%')} | {rg(100 * ratio, '{:+.1f}%')} |" + sc_c)

# E123 (optional): other unit economics, per-sample levels from econ_sim.py (econ=<csv>, econ_nohm=<csv>)
if SCOPE and "econ" in F:
    lines += ["", "Unit economics (E123; windows 2-6, own weeks, flat): ratio and scope-adjusted MNOK (core) by unit cost "
              "and outlet salvage:", "", "| model | unit cost | salvage | lead time | A: ratio | A: MNOK | B: ratio | "
              "B: MNOK |", "|---|---|---|---|---|---|---|---|"]
    for tag, model in (("", "full"), ("_nohm", "conservative")):
        if "econ" + tag not in F:
            continue
        E = pd.read_csv(F["econ" + tag])
        for (c, s, L), g in E.groupby(["cost", "salv", "L"], sort=False):
            g = g.set_index("sample")
            ra, rb = g["A_model"] / g["A_naive"] - 1, g["B_model"] / g["B_naive"] - 1
            lines.append(f"| {model} | {c:.3f} | {s:.2f} | {L} weeks | {rg(100 * ra, '{:+.1f}%')} | "
                         f"{rg(GM * SCOPE['core'] * ra, '{:.1f}')} | {rg(100 * rb, '{:+.1f}%')} | "
                         f"{rg(GM * SCOPE['core'] * rb, '{:.1f}')} |")

# E116 (optional): departments with 30+ launches, this loop's model vs the images study's model with / without photos
EXTRA = [("this loop's model", "shape_own30", "combo_own30"), ("images study model, with photos", "shape_img",
                                                                   "combo_img"),
         ("images study model, no photos", "shape_noimg", "combo_noimg")]
if all(k in F for _, a, b in EXTRA for k in (a, b)):
    lines += ["", "Departments with 30+ launches per window (the images study's scope), flat valuation:", "",
              "| model | scenario | lead time | counting base | gain, points | ratio model / counting - 1 | "
              "incl. new-customer value | 244.4 MNOK x ratio |", "|---|---|---|---|---|---|---|---|"]
    for lab, a, bk in EXTRA:
        sh = pd.read_csv(F[a]); sh = sh[sh["shape"] == "own"]
        bb = best(sh, ["val", "L", "rule"])
        co = pd.read_csv(F[bk]); co = co[co["shape"] == "own"]
        for scen in ("A", "B"):
            for L in (2, 4):
                res = {}
                for val in ("flat", "lookup"):
                    if scen == "A":
                        n = bb[(bb["val"] == val) & (bb["L"] == L) & (bb["rule"] == "naive")].set_index("sample")["pct"]
                        mo = bb[(bb["val"] == val) & (bb["L"] == L) & (bb["rule"] == "model")].set_index("sample")["pct"]
                    else:
                        n = co[(co["val"] == val) & (co["L"] == L) & (co["rule"] == "naive")
                               & (co["share"] == "ly")].set_index("sample")["pct"]
                        mo = co[(co["val"] == val) & (co["L"] == L) & (co["rule"] == "model")
                                & (co["share"] == "fc")].set_index("sample")["pct"]
                    res[val] = (n, mo)
                n, mo = res["flat"]
                nl, ml = res["lookup"]
                lines.append(f"| {lab} | {'A, department totals right' if scen == 'A' else 'B, with open-to-buy'} | "
                             f"{L} weeks | {rg(n, '{:.1f}%')} | {rg(mo - n, '{:+.2f}')} | "
                             f"{rg(100 * (mo / n - 1), '{:+.1f}%')} | {rg(100 * (ml / nl - 1), '{:+.1f}%')} | "
                             f"{rg(GM * (mo / n - 1), '{:.1f}')} |")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
