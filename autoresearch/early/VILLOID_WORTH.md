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

**The model is the current default** (E117: with the images study's photo features), refreshed in E121. The
figures before E117 are in `samples/worth_table_pre_e117.md`; they were 0.1–0.6 percentage points of the ratio
lower. Section 4 has the seed spread (E120) and the held-out period (E122).

**Planning case: the conservative model** (product and customer signals only, none of H&M's own decisions)

| scenario | lead time | counting base, % of max | gain, points | **ratio** | ratio incl. new-customer value | check: 244.4 × ratio, MNOK | **scope-adjusted, MNOK: core** | broad scope |
|---|---|---|---|---|---|---|---|---|
| A. Today's terms, department totals right; the model buys within departments | 2 weeks | 47.5% (47.2–47.8) | +2.82 (2.73–2.95) | **+5.9% (5.7–6.2)** | +5.2% (5.1–5.4) | 14.5 (14.0–15.2) | **4.7 (4.5–5.0)** | 6.3 (6.0–6.6) |
| A. same | 4 weeks | 47.4% (47.0–47.7) | +2.37 (2.28–2.47) | **+5.0% (4.8–5.2)** | +4.4% (4.1–4.6) | 12.2 (11.7–12.8) | **4.0 (3.7–4.2)** | 5.3 (5.0–5.6) |
| B. With open-to-buy: department budgets by the forecast instead of last year's shares, plus model buying | 2 weeks | 42.4% (41.8–43.0) | +4.96 (4.70–5.68) | **+11.7% (11.0–13.5)** | +11.1% (10.3–12.7) | 28.6 (26.8–33.0) | **9.3 (8.6–10.8)** | 12.4 (11.6–14.4) |
| B. same | 4 weeks | 42.3% (41.7–43.0) | +4.52 (4.17–5.19) | **+10.7% (9.7–12.3)** | +10.2% (9.3–11.6) | 26.1 (23.7–30.1) | **8.5 (7.6–9.8)** | 11.3 (10.3–13.1) |
| C. 40% of departments on drop-ship terms; the rest 4-week, 100% pre-buy | 4 weeks / drop-ship | 49.4% (49.0–49.9) | +3.63 (3.32–4.01) | **+7.3% (6.7–8.1)** | +6.4% (5.9–7.5) | 18.0 (16.4–19.8) | **5.8 (5.3–6.4)** | 7.8 (7.1–8.6) |
| D. All departments on drop-ship terms | drop-ship | 52.7% (52.6–53.2) | +5.43 (5.15–5.72) | **+10.3% (9.7–10.9)** | +9.1% (8.5–10.0) | 25.2 (23.6–26.6) | **8.1 (7.6–8.6)** | 10.9 (10.2–11.5) |

**Upside: the full model** (adds the launch-wave, online-share and earlier-colour signals)

| scenario | lead time | counting base | gain, points | **ratio** | incl. new-customer value | check: 244.4 × ratio | **scope-adjusted: core** | broad |
|---|---|---|---|---|---|---|---|---|
| A | 2 weeks | 47.5% | +2.96 (2.82–3.13) | **+6.2% (6.0–6.6)** | +5.4% (5.2–5.9) | 15.2 (14.6–16.1) | **4.9 (4.7–5.3)** | 6.6 (6.3–7.0) |
| A | 4 weeks | 47.4% | +2.47 (2.36–2.60) | **+5.2% (4.9–5.5)** | +4.6% (4.2–5.1) | 12.7 (12.1–13.4) | **4.1 (3.9–4.3)** | 5.5 (5.2–5.8) |
| B | 2 weeks | 42.4% | +5.16 (4.92–5.79) | **+12.2% (11.5–13.7)** | +11.5% (10.8–12.8) | 29.7 (28.1–33.6) | **9.6 (9.0–11.0)** | 12.9 (12.1–14.6) |
| B | 4 weeks | 42.3% | +4.66 (4.39–5.16) | **+11.0% (10.2–12.2)** | +10.5% (9.8–11.4) | 26.9 (25.0–29.9) | **8.7 (8.0–9.8)** | 11.7 (10.8–13.0) |
| C | 4 weeks / drop-ship | 49.4% | +3.81 (3.35–4.25) | **+7.7% (6.8–8.6)** | +6.8% (5.9–7.9) | 18.8 (16.5–21.0) | **6.1 (5.4–6.8)** | 8.2 (7.2–9.1) |
| D | drop-ship | 52.7% | +5.56 (5.24–5.97) | **+10.5% (9.8–11.3)** | +9.4% (8.7–10.0) | 25.8 (24.1–27.7) | **8.3 (7.7–9.1)** | 11.2 (10.4–12.1) |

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
2–6, own weeks, flat valuation, conservative model (E117 version):

| counting retailer's department plan | lead time | counting base | **ratio** | **scope-adjusted (core), MNOK** | broad scope, MNOK |
|---|---|---|---|---|---|
| last year's shares | 2 weeks | 42.4% (41.8–43.0) | **+11.7% (11.0–13.5)** | **9.3 (8.6–10.8)** | 12.4 (11.6–14.4) |
| last year's shares | 4 weeks | 42.3% (41.7–43.0) | **+10.7% (9.7–12.3)** | **8.5 (7.6–9.8)** | 11.3 (10.3–13.1) |
| last year's shares × the department's last-8-week trend | 2 weeks | 41.3% (40.8–41.7) | +14.6% (13.9–16.1) | 11.5 (10.9–12.8) | 15.4 (14.6–17.1) |
| last year's shares × the department's last-8-week trend | 4 weeks | 41.3% (40.7–41.8) | +13.5% (12.5–14.9) | 10.6 (9.8–11.9) | 14.3 (13.1–15.9) |
| half last year's shares, half a forecast | 2 weeks | 44.5% (43.9–45.0) | **+6.4% (5.6–7.3)** | **5.0 (4.4–5.8)** | 6.7 (5.9–7.7) |
| half last year's shares, half a forecast | 4 weeks | 44.4% (43.8–44.8) | **+5.4% (4.4–6.1)** | **4.3 (3.5–4.9)** | 5.7 (4.6–6.5) |
| plan already right (row A: the retailer keeps its plan, the model buys within departments) | 2 weeks | 47.5% | **+5.9% (5.7–6.2)** | **4.7 (4.5–5.0)** | 6.3 (6.0–6.6) |
| plan already right | 4 weeks | 47.4% | **+5.0% (4.8–5.2)** | **4.0 (3.7–4.2)** | 5.3 (5.0–5.6) |

- **A simple trend correction makes last year's shares worse.** The base falls from 42.4% to 41.3%: at Villoid's
  size, 8 weeks of a department's sales are noisy, and the window includes the lockdown. So "last year's shares"
  is not the low end of what a counting retailer might do.
- **A retailer already half-way to a forecast-based plan** gains +5.4–6.4%, close to the plan-right case.
- **The realistic range for the case: +5.0% to +11.7%** of in-scope gross margin, or **4.0–9.3 MNOK** scope-adjusted
  (core). The full model adds 0.2–0.5 percentage points (`samples/worth_table.md`). Before E117 the range was +4.4%
  to +11.7%, or 3.5–9.2 MNOK.

## 2d. Villoid cost structure (E123)

The simulation's unit economics are price 1, unit cost 0.40 and outlet 0.20. What happens to the ratio under
Villoid's? Conservative model, windows 2–6, own weeks, flat (`econ_sim.py`, `samples/econ_l14n.md`, `econ_l14.md`):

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
- **At the calibrated cost the ratios are a little below the simulation default:** A +4.6% / +3.7%, B +10.3% /
  +9.4%. Scope-adjusted that is **2.9–8.1 MNOK** (conservative, 2–4-week suppliers, plan-right to last-year's
  shares), against 3.3–9.3 at cost 0.40.
- **Salvage matters about as much as cost.** A weaker outlet (0.10) raises every ratio by a third; a stronger one
  (0.30) lowers it by a quarter. The model's gain comes from leftovers it avoids, so the worse leftovers are, the
  more it is worth. **The case page should use Villoid's own outlet recovery rate if known.**
- **Window note.** Row A here runs on windows 2–6 at department level, to match B. Its 0.40 / 0.20 ratio (+5.2% /
  +4.2%) is a little below the 7-window §2 figure (+5.9% / +5.0%).
- **The full model** is about 0.3–1.1 percentage points higher in every row (`samples/worth_table.md`).

## 2e. Where to start (E124)

Departments ranked by their share of the conservative model's gain (`dept_gain.py`, `dept_gain.md`; plan right,
own weeks, five samples):
- **Top departments:** the top 5 (Blouse, Swimwear, Dress, Jersey fancy, Trouser) carry about **60–64% of the gain**
  on a third of the demand. The top 20% (24 of 122) carry 93–98% on 73% of demand.
- **Departments that lose:** 35–41 departments lose on average, together 9–16% of demand. Start without them.
- **Size does not decide it:** the gain is +2.2 to +2.8 points in every size bucket.
- **Product group and price do:**
  - upper-body garments carry 45% of the gain on 38% of demand; lower body 23%; swimwear 12%;
  - underwear, nightwear and accessories are about zero;
  - the cheapest two-fifths of each department carry 63% of the gain; the most expensive fifth 2–3%.
- **By index group:** Ladieswear 77% of the gain (72% of demand); Sport gains the most per unit of demand.
- **A phased rollout:** start with Ladieswear tops, dresses and trousers and Sport. Leave underwear, nightwear,
  accessories and the premium end of each range to the buyer.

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
- **E117 ported the images study's photo features into this sheet's model** (now the default, used in §2 and
  §2c). On all 15+ launch departments, the full model's ratios move from +5.9% / +4.7% to +6.2% / +5.2% (A), and the
  conservative model's from +5.4% / +4.4% to +5.9% / +5.0%. B is about unchanged.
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
- **Model version and its robustness.** The tables use the E117 model. Over four seeds it beats the model before
  it by +0.011 on the 7-window ranking score (interval +0.002 to +0.020; E120). On the one untouched later period,
  August 2020, it scores lower than the model before it: 0.604 vs 0.649, rule of thumb 0.527 (E122). That period is
  small and noisy, but it is a reason to plan with the conservative rows. The pre-E117 figures are 0.1–0.6
  percentage points of the ratio lower (`samples/worth_table_pre_e117.md`).

## 5. Sources

- `worth_sheet.py` builds this table from the per-sample levels in `samples/`:
  - `shape_levels*.csv` from `shape_sim.py --csv` (E108);
  - `combo_levels*.csv` from `combo_sim.py --csv` (E113);
  - `dropship_levels*.csv` from `dropship_sim.py --csv` (E106).
- Full output: `samples/worth_table.md`.
