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

  The two forms are the same number. The last column below applies the ratio to all 244.4 MNOK, as a check and an
  upper bound.
- **Apply the ratio to gross-margin kroner, not to the 47.2% rate.** The model sells more units at full price and
  fewer at the outlet, so revenue moves too. The rate does not simply scale by (1 + ratio).

## 2. The inputs, five samples (range = min–max over the samples)

All rows use each product's real weekly sales and each rule at its best pre-buy share: 90% with a 2-week supplier,
100% with a 4-week one. Valuation is flat (price 1, cost 0.40, outlet 0.20), the accounts-like one. The "incl.
new-customer value" column is the churn study's lookup, which adds the future value of the new customers a unit
brings. That value does not show up in one year's gross margin.

**Planning case: the conservative model** (product and customer signals only, none of H&M's own decisions)

| scenario | lead time | counting base, % of max | gain, points | **ratio** | ratio incl. new-customer value | check: 244.4 × ratio, MNOK |
|---|---|---|---|---|---|---|
| A. Today's terms, department totals right; the model buys within departments | 2 weeks | 47.5% (47.2–47.8) | +2.54 (2.40–2.77) | **+5.4% (5.1–5.8)** | +4.7% (4.4–5.4) | 13.1 (12.4–14.2) |
| A. same | 4 weeks | 47.4% (47.0–47.7) | +2.09 (2.01–2.28) | **+4.4% (4.3–4.8)** | +4.0% (3.5–4.5) | 10.8 (10.4–11.8) |
| B. With open-to-buy: department budgets by the forecast instead of last year's shares, plus model buying | 2 weeks | 42.4% (41.8–43.0) | +4.94 (4.61–5.51) | **+11.7% (10.8–13.1)** | +11.1% (10.5–12.3) | 28.5 (26.4–32.0) |
| B. same | 4 weeks | 42.3% (41.7–43.0) | +4.39 (4.01–4.98) | **+10.4% (9.4–11.8)** | +10.0% (9.5–11.2) | 25.3 (23.0–28.9) |
| C. 40% of departments on drop-ship terms; the rest 4-week, 100% pre-buy | 4 weeks / drop-ship | 49.4% (49.0–49.9) | +3.27 (2.92–3.84) | **+6.6% (5.9–7.8)** | +5.9% (5.1–7.2) | 16.2 (14.4–18.9) |
| D. All departments on drop-ship terms | drop-ship | 52.7% (52.6–53.2) | +4.87 (4.64–5.18) | **+9.2% (8.8–9.9)** | +8.2% (7.6–9.2) | 22.6 (21.6–24.1) |

**Upside: the full model** (adds the launch-wave, online-share and earlier-colour signals)

| scenario | lead time | counting base | gain, points | **ratio** | incl. new-customer value | check: 244.4 × ratio |
|---|---|---|---|---|---|---|
| A | 2 weeks | 47.5% | +2.81 (2.68–2.98) | **+5.9% (5.7–6.3)** | +5.2% (4.9–5.8) | 14.5 (13.9–15.4) |
| A | 4 weeks | 47.4% | +2.24 (2.16–2.35) | **+4.7% (4.6–5.0)** | +4.2% (3.8–4.7) | 11.5 (11.2–12.1) |
| B | 2 weeks | 42.4% | +5.20 (4.96–5.79) | **+12.3% (11.6–13.7)** | +11.6% (10.9–12.9) | 30.0 (28.3–33.6) |
| B | 4 weeks | 42.3% | +4.60 (4.25–5.14) | **+10.9% (9.9–12.2)** | +10.5% (9.6–11.5) | 26.6 (24.2–29.9) |
| C | 4 weeks / drop-ship | 49.4% | +3.49 (3.06–3.99) | **+7.1% (6.2–8.1)** | +6.2% (5.4–7.5) | 17.3 (15.1–19.7) |
| D | drop-ship | 52.7% | +5.27 (5.10–5.53) | **+10.0% (9.6–10.5)** | +8.9% (8.4–9.6) | 24.4 (23.5–25.7) |

Scenario B runs on windows 2–6, the periods with a same-period last year; the rest run on all 7 windows. In C and D,
the counting rule works under the same supplier terms as the model. So the ratio is the model's own contribution.
The value of moving brands to drop-ship itself (the counting rule goes from 47.4% to 52.7%) is not included.

## 3. Which row is Villoid

- **How are department budgets set today?** If from last year's shares (the usual open-to-buy), the baseline is
  row B, base 42.4%. If the department plan is already close to right, it is row A, base 47.5%. A real plan sits
  between the two. B is what both levers together are worth: the two add up (E113).
- **Supplier lead time.** 2 or 4 weeks from the decision to delivery. Use 4 weeks when unsure.
- **Supplier terms.** Rows C and D if part of the range is or will be on drop-ship or consignment terms.
- **Planning case vs upside.** Plan with the conservative model. The full model needs signals Villoid may not
  have in the same form.

## 4. Assumptions the case page inherits

- **Scope.** The simulation covers new launches in departments with 15 or more launches per two-month period.
  Departments with 3–14 launches gain less: about +1.3 points at 2 weeks and +1.0 at 4 weeks (E112). Applying a ratio
  to all 244.4 MNOK assumes all of Villoid's gross margin comes from products bought this way. If part of it comes
  from continuing lines, services or other income, apply the ratio to the in-scope part only. This sheet does not
  know that share.
- **The stand-in.** H&M's public sales log, shrunk to online purchases by 2% of customers (Villoid-sized), in five
  independent samples. It is not Villoid's data. The ranges show sampling spread only, not how different Villoid is.
- **Simulation economics.**
  - Price 1, unit cost 0.40 (60% intake margin), outlet 0.20 for anything left after week 8.
  - The season's total budget equals true demand; only the department split, the product split and the timing differ.
  - No markdowns. Early markdowns lose margin (E105).
  - Weekly demand is H&M's own weekly sales, which H&M's stock already capped.
- **Margin basis.** The ratio is on season gross margin before overheads, for the merchandise bought.

## 5. Sources

- `worth_sheet.py` builds this table from the per-sample levels in `samples/`:
  - `shape_levels*.csv` from `shape_sim.py --csv` (E108);
  - `combo_levels*.csv` from `combo_sim.py --csv` (E113);
  - `dropship_levels*.csv` from `dropship_sim.py --csv` (E106).
- Full output: `samples/worth_table.md`.
