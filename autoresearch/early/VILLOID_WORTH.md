# VILLOID_WORTH: inputs for a calculation on Villoid's 2025 accounts (E115)

This sheet turns the final five-sample margin gains into the inputs a calculation on Villoid's accounts needs.
It uses only the three Villoid figures the case page works from: revenue 518.1 MNOK, gross margin 244.4 MNOK, a
47.2% gross-margin rate. It adds no other Villoid figure. The table of every margin figure is `CASE_NUMBERS.md`.

## 1. What the simulation's numbers are

- **Margin, % of max.** The season's gross margin as a share of the best possible: every unit of demand sold at
  full price with perfect stock. **It is not a gross-margin rate.** The counting rule's 47.5% happens to sit next to
  Villoid's 47.2% rate, but they measure different things. Do not compare them.
- **Gain, points.** Model minus counting rule, both in % of max, for the same assortment and the same season budget.
- **Ratio = model ÷ counting − 1.** The relative change in season gross margin when that assortment is bought by the
  model instead of by counting. This is the form to apply to accounts. The conversion is

  > uplift (MNOK) = gross margin in scope (MNOK) × ratio = gross margin in scope × gain ÷ counting base.

  The two forms are the same number. The check column below applies the ratio to all 244.4 MNOK, an upper bound.
  The scope-adjusted columns apply it only to the share of sales the simulation covers (§2b, E118). **Use the
  scope-adjusted figures.**
- **Apply the ratio to gross-margin kroner, not to the 47.2% rate.** The model sells more units at full price and
  fewer at the outlet, so revenue moves too. The rate does not simply scale by (1 + ratio).

## 2. The inputs, five samples (range = min–max over the samples)

All rows use each product's real weekly sales and each rule at its best pre-buy share: 90% with a 2-week supplier,
100% with a 4-week one. Valuation is flat (price 1, cost 0.40, outlet 0.20), the accounts-like one. The "incl.
new-customer value" column is the churn study's lookup, which adds the future value of the new customers a unit
brings. That value does not show up in one year's gross margin.

**The model is the default, the one before E117.** E117 (the images study's photo features) won the 7 test
periods but lost the untouched August 2020 period at every seed, so it is not used (E126). Its figures are in
`samples/worth_table.md` and side by side in §2f; they are 0.1–0.6 percentage points of the ratio higher. These
tables use unit cost 0.40; **§2f gives the planning figures at Villoid's calibrated cost.**

**Planning case: the conservative model** (product and customer signals only, none of H&M's own decisions)

| scenario | lead time | counting base, % of max | gain, points | **ratio** | ratio incl. new-customer value | check: 244.4 × ratio, MNOK | **scope-adjusted, MNOK: core** | broad scope |
|---|---|---|---|---|---|---|---|---|
| A. Today's terms, department totals right; the model buys within departments | 2 weeks | 47.5% (47.2–47.8) | +2.54 (2.40–2.77) | **+5.4% (5.1–5.8)** | +4.7% (4.4–5.4) | 13.1 (12.4–14.2) | **4.2 (4.0–4.6)** | 5.7 (5.4–6.2) |
| A. same | 4 weeks | 47.4% (47.0–47.7) | +2.09 (2.01–2.28) | **+4.4% (4.3–4.8)** | +4.0% (3.5–4.5) | 10.8 (10.4–11.8) | **3.5 (3.4–3.8)** | 4.7 (4.5–5.1) |
| B. With open-to-buy: department budgets by the forecast instead of last year's shares, plus model buying | 2 weeks | 42.4% (41.8–43.0) | +4.94 (4.61–5.51) | **+11.7% (10.8–13.1)** | +11.1% (10.5–12.3) | 28.5 (26.4–32.0) | **9.2 (8.4–10.4)** | 12.4 (11.3–13.9) |
| B. same | 4 weeks | 42.3% (41.7–43.0) | +4.39 (4.01–4.98) | **+10.4% (9.4–11.8)** | +10.0% (9.5–11.2) | 25.3 (23.0–28.9) | **8.2 (7.4–9.4)** | 11.0 (9.9–12.6) |
| C. 40% of departments on drop-ship terms; the rest 4-week, 100% pre-buy | 4 weeks / drop-ship | 49.4% (49.0–49.9) | +3.27 (2.92–3.84) | **+6.6% (5.9–7.8)** | +5.9% (5.1–7.2) | 16.2 (14.4–18.9) | **5.2 (4.7–6.1)** | 7.0 (6.3–8.2) |
| D. All departments on drop-ship terms | drop-ship | 52.7% (52.6–53.2) | +4.87 (4.64–5.18) | **+9.2% (8.8–9.9)** | +8.2% (7.6–9.2) | 22.6 (21.6–24.1) | **7.3 (7.0–7.7)** | 9.8 (9.4–10.4) |

**Upside: the full model** (adds the launch-wave, online-share and earlier-colour signals)

| scenario | lead time | counting base | gain, points | **ratio** | incl. new-customer value | check: 244.4 × ratio | **scope-adjusted: core** | broad |
|---|---|---|---|---|---|---|---|---|
| A | 2 weeks | 47.5% | +2.81 (2.68–2.98) | **+5.9% (5.7–6.3)** | +5.2% (4.9–5.8) | 14.5 (13.9–15.4) | **4.7 (4.5–4.9)** | 6.3 (6.0–6.7) |
| A | 4 weeks | 47.4% | +2.24 (2.16–2.35) | **+4.7% (4.6–5.0)** | +4.2% (3.8–4.7) | 11.5 (11.2–12.1) | **3.7 (3.6–3.9)** | 5.0 (4.9–5.2) |
| B | 2 weeks | 42.4% | +5.20 (4.96–5.79) | **+12.3% (11.6–13.7)** | +11.6% (10.9–12.9) | 30.0 (28.3–33.6) | **9.7 (9.1–11.0)** | 13.0 (12.2–14.6) |
| B | 4 weeks | 42.3% | +4.60 (4.25–5.14) | **+10.9% (9.9–12.2)** | +10.5% (9.6–11.5) | 26.6 (24.2–29.9) | **8.6 (7.8–9.7)** | 11.5 (10.5–13.0) |
| C | 4 weeks / drop-ship | 49.4% | +3.49 (3.06–3.99) | **+7.1% (6.2–8.1)** | +6.2% (5.4–7.5) | 17.3 (15.1–19.7) | **5.6 (4.9–6.3)** | 7.5 (6.6–8.5) |
| D | drop-ship | 52.7% | +5.27 (5.10–5.53) | **+10.0% (9.6–10.5)** | +8.9% (8.4–9.6) | 24.4 (23.5–25.7) | **7.9 (7.5–8.3)** | 10.6 (10.1–11.1) |

The scope-adjusted figures are 244.4 MNOK × scope share × ratio, with each sample's scope paired with the same
sample's ratio. The core scope is 32.4% of sales value: new launches in their weeks 2–8, in departments the
simulation covers. The broad scope is 43.4%: all new launches in their first 8 weeks. See §2b.

Scenario B runs on windows 2–6, the periods with a same-period last year; the rest run on all 7 windows. In C and D,
the counting rule works under the same supplier terms as the model. So the ratio is the model's own contribution.
The value of moving brands to drop-ship itself (the counting rule goes from 47.4% to 52.7%) is not included.

## 2b. Which share of sales the ratio applies to (E118)

The simulation prices what happens to new launches in their weeks 2–8, in departments with 15+ launches per
two-month period. On H&M, that is the following share of a year's sales value (`scope_share.py`, `scope_share.md`):

| share of the year's sales value (calendar 2019) | replica (Villoid-sized), five samples | full H&M |
|---|---|---|
| **core: new launches, weeks 2–8, in the simulated departments** | **32.4% (32.0–32.7)** | 24.2% (30+ launch threshold) |
| broad: all new launches in their first 8 weeks | 43.4% (43.0–43.6) | 41.4% |
| first season: new launches in their first 26 weeks | 72.7% | 72.3% |
| carry-over: 26+ weeks old, or older than the log | 27.3% | 27.7% |
| never-out-of-stock: sold in 40+ of the year's 52 weeks | 29.3% | 30.0% |

- **Method.** Age is counted from the article's first sale on full H&M. Articles first sold in the log's first 8
  weeks count as older stock.
- **The last 52 weeks** (Sep 2019 – Sep 2020, with the lockdown) give a core of 27.7% and a broad scope of 42.1%.
- **By index group (replica, core):**
  - Ladieswear 37% of its sales, and Ladieswear is 67% of all sales;
  - Divided 27%; Sport 25%; Baby/Children 10%;
  - Menswear 7%: its departments are mostly too small, and 43% of its sales are carry-over.

  Per-department shares are in `samples/scope_share_groups.csv`.
- **Why the core is the right base.** Use the core for the estimate. The broad scope adds week-1 sales and launches
  in small departments, which the stock rules touch but the simulation does not price.
- **What stays out.** The first season beyond week 8 and carry-over basics are outside both. The simulation sends
  leftovers to the outlet after week 8, so it says nothing about them.
- **Sales value stands in for gross margin.** The log has no costs. New launches mostly sell at full price, so their
  share of margin is likely a little higher than their share of sales value. The core share is a floor in that
  sense.
- **Villoid's own mix may differ.** Its brands, basics share and catalogue depth are not in the H&M log. The case
  page can swap in Villoid's own share of gross margin from new-season launches if it has one.

## 2c. Between "plan already right" and "last year's shares" (E119)

How good is the counting retailer's department plan today? The model side always uses forecast budgets. Windows
2–6, own weeks, flat valuation (cost 0.40), conservative default model:

| counting retailer's department plan | lead time | counting base | **ratio** | **scope-adjusted (core), MNOK** | broad scope, MNOK |
|---|---|---|---|---|---|
| last year's shares | 2 weeks | 42.4% (41.8–43.0) | **+11.7% (10.8–13.1)** | **9.2 (8.4–10.4)** | 12.4 (11.3–13.9) |
| last year's shares | 4 weeks | 42.3% (41.7–43.0) | **+10.4% (9.4–11.8)** | **8.2 (7.4–9.4)** | 11.0 (9.9–12.6) |
| last year's shares × the department's last-8-week trend | 2 weeks | 41.3% (40.8–41.7) | +14.5% (13.6–15.7) | 11.5 (10.6–12.5) | 15.4 (14.3–16.7) |
| last year's shares × the department's last-8-week trend | 4 weeks | 41.3% (40.7–41.8) | +13.1% (12.0–14.4) | 10.4 (9.3–11.5) | 13.9 (12.6–15.3) |
| half last year's shares, half a forecast | 2 weeks | 44.6% (44.0–44.9) | **+6.2% (5.5–6.8)** | **4.9 (4.3–5.4)** | 6.6 (5.8–7.2) |
| half last year's shares, half a forecast | 4 weeks | 44.5% (43.9–44.9) | **+5.0% (4.1–5.5)** | **4.0 (3.2–4.4)** | 5.3 (4.3–5.9) |
| plan already right (row A: the retailer keeps its plan, the model buys within departments) | 2 weeks | 47.5% | **+5.4% (5.1–5.8)** | **4.2 (4.0–4.6)** | 5.7 (5.4–6.2) |
| plan already right | 4 weeks | 47.4% | **+4.4% (4.3–4.8)** | **3.5 (3.4–3.8)** | 4.7 (4.5–5.1) |

- **A simple trend correction makes last year's shares worse.** The base falls from 42.4% to 41.3%: at Villoid's
  size, 8 weeks of a department's sales are noisy, and the window includes the lockdown. So "last year's shares"
  is not the low end of what a counting retailer might do.
- **A retailer already half-way to a forecast-based plan** gains +5.0–6.2%, close to the plan-right case.
- **The realistic range for the case: +4.4% to +11.7%** of in-scope gross margin, or **3.5–9.2 MNOK** scope-adjusted
  (core) at cost 0.40. At Villoid's calibrated cost it is **2.6–8.1 MNOK** (§2f). The full model adds about 0.5
  percentage points (`samples/worth_table_pre_e117.md`).

## 2d. Villoid cost structure (E123)

The simulation's unit economics are price 1, unit cost 0.40 and outlet 0.20. What happens to the ratio under
Villoid's? The table below was run with the E117 conservative model, windows 2–6, own weeks, flat (`econ_sim.py`,
`samples/econ_l14n.md`, `econ_l14.md`). The default model's version is `samples/econ_pre_nohm.md`, and §2f has
both side by side. The pattern across costs and salvage is the same for both.

| unit cost | outlet salvage | counting retailer's realised gross margin on revenue (B) | A: ratio, 2 / 4 weeks | A: MNOK (core) | B: ratio, 2 / 4 weeks | B: MNOK (core) |
|---|---|---|---|---|---|---|
| 0.40 (simulation default) | 0.20 | 38.8% | +5.2% / +4.2% | 4.1 / 3.3 | +11.7% / +10.7% | 9.3 / 8.5 |
| 0.40 | 0.10 | 34.4% | +6.7% / +5.4% | 5.3 / 4.3 | +15.9% / +14.5% | 12.5 / 11.5 |
| 0.40 | 0.30 | 42.6% | +4.0% / +3.2% | 3.1 / 2.5 | +8.7% / +8.0% | 6.9 / 6.3 |
| 0.53 (a 47% full-price margin) | 0.10 | 13.1% | +13.9% / +11.2% | 11.0 / 8.9 | +41.3% / +37.9% | 32.7 / 30.0 |
| 0.53 | 0.20 | 18.9% | +9.3% / +7.6% | 7.4 / 6.0 | +23.9% / +21.9% | 18.9 / 17.3 |
| 0.53 | 0.30 | 23.9% | +6.6% / +5.3% | 5.2 / 4.2 | +15.5% / +14.2% | 12.3 / 11.2 |
| **0.365 (realised margin = 47.2%)** | **0.20** | 44.1% | **+4.6% / +3.7%** | **3.6 / 2.9** | **+10.3% / +9.4%** | **8.1 / 7.4** |
| 0.345 (same, at 0.10 salvage) | 0.10 | 43.4% | +5.5% / +4.4% | 4.3 / 3.5 | +12.6% / +11.5% | 9.9 / 9.1 |
| 0.385 (same, at 0.30 salvage) | 0.30 | 44.7% | +3.8% / +3.1% | 3.0 / 2.4 | +8.3% / +7.6% | 6.6 / 6.0 |

- **Which cost to use.** Villoid's 47.2% is a *realised* gross margin, after markdowns and outlet sales. A unit cost
  of 0.53 sets the *full-price* margin to 47%. The simulated counting retailer would then realise only 13–24% on
  these launches, about half of Villoid's actual rate. Its leftovers would weigh far more, and the ratio would
  balloon (B +22–24%).
- **The consistent calibration** picks the unit cost at which the counting retailer realises 47.2% on revenue:
  about **0.365 at salvage 0.20** (0.345 at 0.10, 0.385 at 0.30). That is a 63–66% intake margin, normal for
  fashion. The costs are matched in the plan-right world (A). In the last-year's-shares world the same costs
  realise 43–45%.
- **At the calibrated cost the ratios are a little below the simulation default:** for E117, A +4.6% / +3.7%, B
  +10.3% / +9.4%, or 2.9–8.1 MNOK scope-adjusted (conservative, 2–4-week suppliers, plan-right to last-year's
  shares), against 3.3–9.3 at cost 0.40. **For the default model it is 2.6–8.1 MNOK** (§2f).
- **Salvage matters about as much as cost.** A weaker outlet (0.10) raises every ratio by a third; a stronger one
  (0.30) lowers it by a quarter. The model's gain comes from leftovers it avoids, so the worse leftovers are, the
  more it is worth. **The case page should use Villoid's own outlet recovery rate if known.**
- **Window note.** Row A here runs on windows 2–6 at department level, to match B. For E117 its 0.40 / 0.20 ratio
  (+5.2% / +4.2%) is a little below the E117 7-window figure (+5.9% / +5.0%); for the default model it is +4.7% /
  +3.7% against +5.4% / +4.4%.
- **The full model** is about 0.3–1.1 percentage points higher in every row (`samples/worth_table.md`).

## 2f. The planning figures: Villoid's calibrated cost, both models side by side (E127)

Unit cost 0.365 and outlet 0.20: the cost at which the counting retailer realises Villoid's 47.2% gross margin
(§2d). Five samples, windows 2–6, own weeks, flat, scope-adjusted with the core scope (32.4%). The default model is
the one to plan with; E117 is shown because it was the default until E126.

| model | scenario | lead time | **default model: ratio** | **default: MNOK (core)** | E117: ratio | E117: MNOK |
|---|---|---|---|---|---|---|
| conservative | A, plan right | 2 weeks | **+4.2% (3.9–4.6)** | **3.3 (3.1–3.6)** | +4.6% (4.1–5.2) | 3.6 (3.2–4.1) |
| conservative | A, plan right | 4 weeks | **+3.3% (2.9–3.6)** | **2.6 (2.3–2.8)** | +3.7% (3.1–4.2) | 2.9 (2.4–3.4) |
| conservative | B, last year's shares | 2 weeks | **+10.3% (9.5–11.5)** | **8.1 (7.4–9.2)** | +10.3% (9.6–11.8) | 8.1 (7.6–9.5) |
| conservative | B, last year's shares | 4 weeks | **+9.1% (8.3–10.4)** | **7.2 (6.5–8.3)** | +9.4% (8.5–10.8) | 7.4 (6.7–8.6) |
| full | A, plan right | 2 weeks | +4.7% (4.3–5.1) | 3.7 (3.4–4.0) | +4.9% (4.3–5.5) | 3.9 (3.4–4.4) |
| full | A, plan right | 4 weeks | +3.5% (3.2–3.8) | 2.8 (2.5–3.0) | +3.9% (3.2–4.4) | 3.1 (2.5–3.4) |
| full | B, last year's shares | 2 weeks | +10.8% (10.2–12.1) | 8.5 (8.0–9.6) | +10.7% (10.1–12.1) | 8.5 (7.9–9.6) |
| full | B, last year's shares | 4 weeks | +9.6% (8.7–10.7) | 7.6 (6.8–8.6) | +9.7% (9.0–10.8) | 7.7 (7.1–8.6) |

- **Plan with 2.6–8.1 MNOK a year:** the conservative default model, 2–4-week suppliers, from a department plan
  that is already right (A) to one built on last year's shares (B). The full model adds 0.2–0.4 MNOK.
- **The choice of model hardly matters for the money:** E117 adds at most 0.3 MNOK, and nothing in B. The holdout
  verdict on E117 changes the ranking score, not the business case.
- **Outlet recovery moves it most.** At salvage 0.10 / 0.30, with the cost recalibrated to the same 47.2%, B is
  +12.5% / +8.3% for the default model (`samples/econ_pre_nohm.md`).
  - In money (mean ratios × 79.2 MNOK, the core scope's share of 244.4) the planning range becomes about
    **3.1–9.9 MNOK at salvage 0.10** and **2.1–6.6 MNOK at 0.30**, against 2.6–8.1 at 0.20.
  - Use Villoid's own recovery rate.
- **Row A here runs on windows 2–6,** to match B. On all 7 windows at cost 0.40, A is +5.4% / +4.4% (§2).
- **The lean model (E132)** drops the launch waves, weather and buyer signals. It is the model the E131 keep rule
  would have built. Its money is the same:
  - conservative: A +4.2% / +3.3%, B +10.3% / +9.1%;
  - full: A +4.5% / +3.5%, B +10.7% / +9.6% (`samples/econ_rule_nohm.md`, `econ_rule.md`).
  - So the planning range stays 2.6–8.1 MNOK. It scores a little lower on ranking (−0.002 on the 7 windows, −0.008
    in August 2020), so the default stays. The lean model is the fallback if Villoid has no weather feed or
    customer-level order data.
- **Before any of this counts, run a month of shadow mode** (`SHADOW.md`). A full month at Villoid's size reads
  +2.4 points (sd 1.4) with 2-week suppliers, and its interval clears zero in about 4 months of 5 (E134).

## 2g. Assumption sensitivity: stock-outs, returns, outlet (E138, E139)

The §2f range rests on three assumptions about the season sim: sales equal demand, nothing is returned, and the
outlet recovers 20%. Conservative default model, five samples, windows 2–6, own weeks. Each row re-calibrates the unit
cost so the counting retailer realises Villoid's 47.2%, unless stated. MNOK = mean ratio × 79.2 (the core scope's
share of 244.4 MNOK), from plan right with 4-week suppliers to last year's shares with 2-week suppliers.

| assumption | unit cost | A, plan right: ratio 2w / 4w | B, last year's shares: ratio 2w / 4w | MNOK a year |
|---|---|---|---|---|
| **§2f: sales = demand, no returns, outlet 0.20** | 0.365 | +4.2% / +3.3% | +10.3% / +9.1% | **2.6–8.1** |
| stock-outs uncensored, strict rule | 0.365 | +4.4% / +3.5% | +10.6% / +9.5% | 2.8–8.4 |
| stock-outs uncensored, loose rule | 0.366 | +4.7% / +3.8% | +11.0% / +9.9% | 3.0–8.7 |
| 25% of units returned | 0.325 | +3.1% / +2.2% | +9.1% / +8.1% | 1.7–7.2 |
| **35% returned** (the churn study's assumption) | 0.304 | +2.4% / +1.8% | +8.2% / +7.5% | **1.4–6.5** |
| 35% returned, 50% for full-body garments | 0.297 | +2.4% / +1.8% | +7.8% / +7.2% | 1.4–6.2 |
| 50% returned | 0.266 | +1.4% / +1.1% | +6.7% / +6.4% | 0.9–5.3 |
| 35% returned, cost kept at 0.365 (not consistent with 47.2%) | 0.365 | +3.1% / +2.3% | +11.0% / +10.1% | 1.8–8.7 |
| outlet 0.10 / 0.30 instead of 0.20 (§2f) | 0.345 / 0.385 | +5.0% / +3.9%; +3.5% / +2.7% | +12.5% / +11.2%; +8.3% / +7.4% | 3.1–9.9; 2.1–6.6 |

**Stock-outs (E138, `censor_build.py`, `censor_build.md`).** H&M's sales stop when a product sells out, so demand for
those weeks is understated.
- **Detection, on full H&M:** a launch's weekly sales drop to near zero after strong weeks while its other colours
  keep selling. The out weeks carry the pre-drop rate forward along the other colours' trend, capped at that rate.
- **How much:**
  - strict rule: 2.7% of launches and 3.1% of units, adding 1.7% to demand (+57% on the affected launches);
  - loose rule: 10.4% of launches and 11.1% of units, adding 5.8%.
  - Mostly good sellers, not the very top: the best sellers are probably restocked quickly.
- **The gain rises** by 0.2–0.8 percentage points of ratio. The model already buys deeper on these products, so more
  demand there is more upside for it.
- **This is a lower bound for the real effect:** a stock-out that started before week 2, or that never shows as an
  abrupt drop, is not found.

**Returns (E139).** The H&M data has no returns.
- **How they are modelled:** a share r of each week's sales comes back two weeks later and can be sold again. Returns
  arriving after week 8 go to the outlet, and every return is refunded.
- **Returns cut the gain more than any other assumption here.** Returned units that come back in season are resold,
  so they partly fill the counting rule's stock-outs on winners, where the model makes its money.
- **The cost recalibration adds to it.** Villoid's 47.2% is realised after its returns, so with 35% returns the unit
  cost consistent with it is 0.304, not 0.365.
- **The model's buying rule ignores returns.** A reorder rule that counts returns coming back is untested and could
  recover part of the loss.
- **If Villoid's return rate is 25–35%, plan with about 1.4–7.2 MNOK.** The rate is the most important number Villoid
  can provide.

**The full model** (all features) under the same assumptions, ratio 2w / 4w:
- **As sold:** A +4.7% / +3.5%, B +10.8% / +9.6% (§2f).
- **Stock-outs uncensored:** strict A +4.9% / +3.8%, B +11.1% / +9.9%; loose A +5.2% / +4.1%, B +11.5% / +10.4%.
- **35% returned:** at cost 0.304, A +2.8% / +2.0% and B +8.6% / +7.9%, or 1.6–6.8 MNOK. Kept at 0.365 it is A
  +3.6% / +2.6%, B +11.5% / +10.6%.
- **Sources:** `samples/econ_unc.md`, `econ_uncl.md`, `econ_ret35c.md`.

## 2e. Where to start (E124)

Departments ranked by their share of the conservative model's gain (`dept_gain.py`, `dept_gain.md`; plan right,
own weeks, five samples):
- **Top departments:** the top 5 (Blouse, Swimwear, Dress, Jersey fancy, Trouser) carry about **60–64% of the gain**
  on a third of the demand. The top 20% (24 of 122) carry 93–98% on 73% of demand. Both are picked on the same
  windows they are scored on; picked from other seasons they carry about 50% and 75–80% (E128 below).
- **Departments that lose:** 35–41 departments lose on average, together 9–16% of demand. Start without them.
- **Size does not decide it:** the gain is +2.2 to +2.8 points in every size bucket.
- **Product group and price do:**
  - upper-body garments carry 45% of the gain on 38% of demand; lower body 23%; swimwear 12%;
  - underwear, nightwear and accessories are about zero;
  - the cheapest two-fifths of each department carry 63% of the gain; the most expensive fifth 2–3%.
- **By index group:** Ladieswear 77% of the gain (72% of demand); Sport gains the most per unit of demand.

**Does the top 5 hold from season to season? (E128, `dept_stab.py`, `dept_stab.md`).** Default conservative model,
4-week supplier:
- **Only in part.** In every window a few departments carry most of the gain: the window's own top 5 carry 73% or
  more. But which departments it is changes with the season.
- **Picked from other seasons, the top 5 carry about half the gain, not 60%:** 53% when picked on the other 6
  windows, 47% when picked on earlier windows only (the case a rollout is in). Per sample that is 32–68%.
- **Some seasons have a different top 5:** in Oct–Nov 2019 the E124 top 5 carry 23%. Swimwear gives 0–2% of the gain
  in Jun–Nov 2019, 30% in Dec–Jan and 22% in Jun–Jul 2020.
- **On the August 2020 holdout** (full H&M, weeks 2–5, four seeds), the replica's top 5 carry 71% (64–78) of the
  gain. Full H&M's own 7-window top 5 carry 42% (39–45).
- **The top 20% is stable:** 21–22 departments, about 70% of demand, carry 76–80% of the gain when picked on other
  windows and 72% (65–77) on the holdout.
- **Recurring departments:** Dress, Blouse, Trouser, Jersey fancy and Jersey make a window's top 5 most often (17–23
  of 35 sample-windows).
- With a 2-week supplier the replica figures are within 3 points of these. On the holdout the replica's top 5 carry
  55% at 2 weeks, and the top 20% 75% (`dept_stab.md`).

**A phased rollout:** start with the top 20% of departments by past gain, mostly Ladieswear tops, dresses and
trousers and Sport. That is about 70% of demand and three-quarters of the gain. A 5-department pilot gets about half
the gain, and it should be picked by season (swimwear only for the winter–spring buy).

**But don't switch the model off in the weak segments (E136, `scope_sim.md`).** Handing underwear, nightwear,
accessories and the premium fifth wholly to the counting rule lowers the gain from +2.4 to +1.6 points (2-week
suppliers; +2.0 to +1.3 at 4 weeks), although the model touches 74% of demand. The model's value there is the budget
it moves out of those segments. Let the model set each segment's total and let the buyer pick the items inside it:
that keeps +2.2 / +1.9.

**Buyer plus model (E135, `CASE_NUMBERS.md` §7b).** Here the buyer is proxied by H&M's store rollout.
- On full H&M the model alone does best.
- On the Villoid replica, letting each launch take the larger of the model's and the buyer's quantity, scaled back
  to the department budget, adds +0.3 / +0.8 points. Protecting the buyer's depth instead does not help (−0.6 /
  +0.0).
- The proxy flatters the buyer, so treat the extra as an upper bound. Measure it with Villoid's real decisions in
  shadow mode.

**Upside: the images study's photo model (E114, E116).** This is the photo model of the images study (`W0_RECIPE.md`
on `claude/images-v3-f88f7c`: a stronger photo embedding and a photo + text network), with the same rules. It only
exists for departments with 30+ launches per period, so the rows compare like with like on that scope. Flat
valuation:

| model (30+ launch departments) | scenario | lead time | counting base | gain, points | **ratio** | check: 244.4 × ratio |
|---|---|---|---|---|---|---|
| this sheet's model (full) | A | 2 weeks | 48.4% | +2.90 (2.66–3.15) | **+6.0% (5.5–6.5)** | 14.7 |
| this sheet's model (full) | A | 4 weeks | 48.2% | +2.30 (2.11–2.45) | **+4.8% (4.4–5.1)** | 11.7 |
| images study model | A | 2 weeks | 48.4% | +3.22 (2.84–3.58) | **+6.7% (5.9–7.4)** | 16.3 |
| images study model | A | 4 weeks | 48.2% | +3.20 (2.88–3.52) | **+6.6% (6.0–7.3)** | 16.3 |
| this sheet's model (full) | B | 2 weeks | 44.7% | +4.35 (3.77–4.89) | **+9.7% (8.3–11.0)** | 23.8 |
| this sheet's model (full) | B | 4 weeks | 44.6% | +3.67 (3.19–4.11) | **+8.2% (7.1–9.2)** | 20.1 |
| images study model | B | 2 weeks | 44.7% | +4.58 (4.20–5.22) | **+10.2% (9.3–11.7)** | 25.0 |
| images study model | B | 4 weeks | 44.6% | +4.53 (4.25–4.99) | **+10.2% (9.4–11.2)** | 24.8 |
| images study model, photos removed | B | 4 weeks | 44.6% | +3.75 (3.42–4.41) | +8.4% (7.6–9.9) | 20.5 |

- **With 4-week suppliers the better photo model adds about 2 percentage points to the ratio** (A: +4.8% → +6.6%;
  B: +8.2% → +10.2%). At 100% pre-buy everything rests on the pre-launch forecast.
- **The photos themselves are worth about 1.8 percentage points of the ratio at 4 weeks** (B: +8.4% without them,
  +10.2% with).
- **On this narrower scope, open-to-buy adds less** (B +9.7% vs +12.3% with all 15+ departments). Small departments
  are where last year's shares are furthest off.
- **E117 ported the images study's photo features into this sheet's model.** On all 15+ launch departments, the
  full model's ratios moved from +5.9% / +4.7% to +6.2% / +5.2% (A), and the conservative model's from +5.4% / +4.4%
  to +5.9% / +5.0%. B was about unchanged. But E117 lost the untouched August 2020 holdout (E126), so it is switched
  off and §2 uses the model before it. The photos alone, without the photo + text network, held up on the holdout
  but not on the 7 windows (0.618 vs 0.619 over four seeds, E129), so they are not used either. Every figure on
  this sheet is the default model's.
- The rest of the images study's lead (30+ departments, rows above) lies in other parts of its pre-launch model,
  not yet ported.

Sources: `samples/worth_table.md` (second table), `samples/combo_levels_{img_full,img_noimg,own30}.csv`,
`samples/photo_levels_{full,noimg,own30}.csv`.

## 3. Which row is Villoid

- **How are department budgets set today?** If from last year's shares (the usual open-to-buy), the baseline is
  row B, base 42.4%. If the department plan is already close to right, it is row A, base 47.5%. A real plan sits
  between the two. B is what both levers together are worth: the two add up (E113).
- **Supplier lead time.** 2 or 4 weeks from the decision to delivery. Use 4 weeks when unsure.
- **Supplier terms.** Rows C and D if part of the range is or will be on drop-ship or consignment terms.
- **Planning case vs upside.** Plan with the conservative model. The full model needs signals Villoid may not
  have in the same form.

## 4. Assumptions the case page inherits

- **Scope.** The simulation covers new launches in their weeks 2–8, in departments with 15 or more launches per
  two-month period: 32.4% of a year's sales value on the H&M replica (§2b). Departments with 3–14 launches gain less:
  about +1.3 points at 2 weeks and +1.0 at 4 weeks (E112). Use the scope-adjusted columns. Swap in Villoid's own
  share of gross margin from new-season launches if it is known; this sheet takes the share from H&M.
- **The stand-in.** H&M's public sales log, shrunk to online purchases by 2% of customers (Villoid-sized), in five
  independent samples. It is not Villoid's data. The ranges show sampling spread only, not how different Villoid is.
- **Simulation economics.**
  - Price 1, unit cost 0.40 (60% intake margin), outlet 0.20 for anything left after week 8.
  - The season's total budget equals true demand; only the department split, the product split and the timing differ.
  - No markdowns. Early markdowns lose margin (E105).
  - Weekly demand is H&M's own weekly sales, which H&M's stock already capped.
- **Margin basis.** The ratio is on season gross margin before overheads, for the merchandise bought.
- **Model version.** The tables use the default model. E117 beat it by +0.011 on the 7-window ranking score over
  four seeds (E120). But it lost the untouched August 2020 period at every seed: 0.621 vs 0.658, rule of thumb 0.527
  (E126). So it is not used. Its money is 0–0.3 MNOK higher (§2f).

## 5. Sources

- `worth_sheet.py` builds this table from the per-sample levels in `samples/`:
  - `shape_levels*.csv` from `shape_sim.py --csv` (E108);
  - `combo_levels*.csv` from `combo_sim.py --csv` (E113);
  - `dropship_levels*.csv` from `dropship_sim.py --csv` (E106).
- Full output: `samples/worth_table.md`.
