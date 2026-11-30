# CASE_NUMBERS: every headline margin figure in one place (E106)

**What a figure means.** Unless stated otherwise, a figure is *points of season gross margin*: the margin as a
share of the best possible (perfect stock, every unit sold at full price), model rules minus the rule of thumb.
- Price 1, unit cost 0.40, leftovers to an outlet at 0.20 after week 8.
- Each department buys exactly its true weeks 2–8 total, so only *which products* and *when* differ.
- Pre-buy is the share bought before launch. The rest is reordered after 2 days of sales and arrives 2 or 4 weeks
  later.
- The rule of thumb splits the pre-buy evenly and reorders by 2-day units. The model splits the pre-buy by its
  pre-launch (W=0) forecast and reorders by a Poisson newsvendor (CR 0.6) around its day-2 forecast.

**Valuation.** *Flat*: every unit is worth price 1. *Lookup*: each unit is worth its margin × (1 + new-customer
share), from the churn study's C111 table by product group × price band (`product_value_per_unit.csv`).

**Weekly demand.** *Even*: weeks 2–8 demand spread evenly over the seven weeks, the assumption behind every figure
before E108. *Own weeks*: each launch's own weekly sales on the replica. These are front-loaded (21% of the seven
weeks' units in week 2, 10% in week 8) and noisy at one or two units.

**Ranges.** Five samples = the original Villoid replica (`~/.cache/hm_villoid`) plus the churn loop's four
independent 2% samples (`~/.cache/hm_villoid_s1..s4`). A range is the min–max of the per-sample means over 7 launch
windows (Jun 2019 – Jul 2020). The *full* model is the default `early_train.py`. The *conservative* model (E90)
drops the H&M-decision signals: launch waves, online share, earlier colours' sales.

Plan dumps: `plan_dump.py 0,1,2,3,4,5,6 <dir> --data <replica> --min-group 15` (add `--flags` with the E90
switches for the conservative `_nohm` dirs).

## 1. The figure to plan with (Villoid)

**The model to plan with is the default, the one before E117.** E117 won the 7 windows but lost the untouched
holdout at every seed (§8c, E126).

| default model | 2-week reorders | 4-week reorders | best pre-buy (both rules) |
|---|---|---|---|
| **Within departments only, department totals right for both rules (§2)** | | | |
| conservative model, lookup valuation, own weeks (floor) | **+2.3 (2.2–2.6)** | **+1.9 (1.7–2.2)** | 90% / 100% |
| full model, flat valuation, own weeks | +2.8 (2.7–3.0) | +2.2 (2.2–2.3) | 90% / 100% |
| **Both levers: department budgets by the forecast + model rule, vs counting + last year's shares (§5b)** | | | |
| conservative, lookup (floor) | **+4.9 (4.6–5.4)** | **+4.4 (4.2–4.9)** | 90% / 100% |
| full, flat | +5.2 (5.0–5.8) | +4.6 (4.3–5.1) | 90% / 100% |

Which figure to plan with:
- **+1.9 to +2.8 points** from the within-department rules, when the department plan is already right;
- **+4.4 to +5.2 points** for a retailer that today plans departments by last year's shares and buys by counting.

In accounts form at Villoid's calibrated unit cost (0.365, outlet 0.20) that is **2.6–8.1 MNOK** a year,
scope-adjusted (`VILLOID_WORTH.md` §2f). That assumes nothing is returned. With 25–35% of units returned it is about
**1.4–7.2 MNOK**. With stock-outs uncensored it is 2.8–8.7 MNOK (§5f, `VILLOID_WORTH.md` §2g).

**E132 and E134.** The lean model the E131 keep rule implies has the same money at the calibrated cost. It is the
default without launch waves, weather and buyer signals. Its ratios, conservative / full, plan right and last
year's shares:
- conservative: A +4.2% / +3.3%, B +10.3% / +9.1%;
- full: A +4.5% / +3.5%, B +10.7% / +9.6%.

It ranks slightly worse: 0.618 against 0.619 on the 7 windows over four seeds (−0.0019), and 0.650 against 0.658 in
August 2020 (−0.008), lower at every seed.
So the default stays, and the range is unchanged.

Before the money counts, a month of shadow mode (`SHADOW.md`). In the backtest a full month at Villoid's size reads
+2.4 points (sd across months 1.4, standard error 0.95) with 2-week suppliers (E134).

For comparison only, E117 (not used) gives:

| E117 (not used) | 2-week reorders | 4-week reorders |
|---|---|---|
| conservative, lookup, within departments | +2.5 (2.5–2.7) | +2.1 (2.0–2.2) |
| full, flat, within departments | +3.0 (2.8–3.1) | +2.5 (2.4–2.6) |
| conservative, lookup, both levers | +4.9 (4.6–5.5) | +4.5 (4.1–5.1) |
| full, flat, both levers | +5.2 (4.9–5.8) | +4.7 (4.4–5.2) |

Both hold at 2–4-week supplier lead times. With 100% pre-buy at 4 weeks, the model's whole within-department gain
is pre-launch allocation. At 4 weeks the model is ahead in 35/35 sample-windows
(conservative, lookup) and 34/35 (full, flat); the 2-week window counts were not tallied. Best shares are chosen
on the mean over the five samples from a 50–100% grid for both rules.

## 2. Stock gain on the Villoid replica, five samples

| model | valuation | weekly demand | pre-buy (rule of thumb / model) | 2-week reorders | 4-week reorders | source run |
|---|---|---|---|---|---|---|
| full | flat | even | each rule's best per sample, 30–100% | +3.1 (2.9–3.4) | +2.9 (2.8–3.1) | E97: `views_curve.py`, `villoid_samples_e47.md` |
| full | flat | even | 90% / 70% (E47 shares) | +3.3 (3.1–3.4) | +2.8 (2.6–3.0) | E108: `shape_sim.py`, `shape_sim.md` |
| full | lookup | even | 90% / 70% | +2.9 (2.8–3.2) | +2.5 (2.4–2.8) | E108 (E100, original sample: +2.8 / +2.4, `value_sim.md`) |
| full | flat | own weeks | best: 90/90 (2w), 100/100 (4w) | **+2.8 (2.7–3.0)** | **+2.2 (2.2–2.3)** | E108 `shape_sim.md` |
| full | lookup | own weeks | best: 90/90, 100/100 | +2.6 (2.4–2.8) | +2.1 (1.9–2.3) | E108 `shape_sim.md` |
| full | flat | own weeks | 90% / 70% (old shares) | +2.0 (1.8–2.1) | **−1.2 (−1.4 to −1.1)** | E108 `shape_sim.md` |
| conservative | flat | even | each rule's best per sample | +2.8 (2.5–3.0) | +2.7 (2.5–2.9) | E101: `views_curve.py`, `villoid_samples_conservative.md` |
| conservative | flat | even | 90% / 70% | +2.9 (2.7–3.1) | +2.4 (2.3–2.6) | E104 = E108 `shape_sim_nohm.md` |
| conservative | lookup | even | 90% / 70% | +2.6 (2.4–2.9) | +2.2 (2.0–2.5) | E104 = E108 `shape_sim_nohm.md` |
| conservative | flat | own weeks | best: 90/90, 100/100 | +2.5 (2.4–2.8) | +2.1 (2.0–2.3) | E108 `shape_sim_nohm.md` |
| conservative | lookup | own weeks | best: 90/90, 100/100 | **+2.3 (2.2–2.6)** | **+1.9 (1.7–2.2)** | E108 `shape_sim_nohm.md` |
| conservative | lookup | own weeks | 90% / 70% (old shares) | +1.4 (1.2–1.6) | −1.7 (−1.9 to −1.4) | E108 `shape_sim_nohm.md` |

- **Why the first two rows differ.** Row 1 picks each rule's best share per sample from 30/50/70/90/100%; the rule
  of thumb is best at 70% in four of five samples. Row 2 fixes the shares at 90 / 70%.
- **Even vs own weeks.** At 2 weeks, the department's average weekly profile alone leaves the gain at +3.1–3.2;
  the cost comes from launch-level noise. At 4 weeks the decay costs: a week-6 reorder lands after most of the
  demand has gone.
- **The trap.** The 70% pre-buy recommended under even demand loses money at 4 weeks with real weekly sales.

## 3. Drop-ship / consignment mixes (E52 set-up), five samples

Drop-ship departments buy everything after 2 days, delivered for week 2, with unsold units returned at 0.32.
Other departments pre-buy f and reorder with a 4-week lead time. Windows ahead are 35/35 in every cell except two
at 0%: full flat own weeks 34/35, conservative flat own weeks 33/35.

| model | valuation | weekly demand | f (others) | 0% | 20% | 40% | 60% | 100% | source run |
|---|---|---|---|---|---|---|---|---|---|
| full | flat | even | 90% | +2.9 (2.8–3.1) | +3.5 (3.1–3.9) | +3.9 (3.5–4.4) | +4.6 (4.4–4.9) | +5.3 (5.1–5.5) | `dropship_sim.py`, `dropship_sim.md` |
| full | flat | even | 90%, W=0 = v_both | +2.8 (2.7–3.0) | | +4.0 (3.9–4.1) | | +5.3 (5.1–5.5) | E97: `plan_sim2.py`, `samples/s*_e52.md`, `villoid_plan_sim2.md` |
| full | flat | own weeks | 100% (best) | **+2.2 (2.2–2.3)** | +2.9 (2.5–3.3) | **+3.5 (3.1–4.0)** | +4.4 (4.2–4.6) | **+5.3 (5.1–5.5)** | `dropship_sim.md` |
| full | lookup | own weeks | 100% | +2.1 (1.9–2.3) | +2.6 (2.2–3.1) | +3.2 (2.8–3.8) | +3.9 (3.7–4.3) | +4.8 (4.5–5.1) | `dropship_sim.md` |
| conservative | flat | even | 90% | +2.7 (2.5–2.9) | +3.2 (2.9–3.7) | +3.6 (3.3–4.2) | +4.3 (4.0–4.6) | +4.9 (4.6–5.2) | `dropship_sim_nohm.md` |
| conservative | flat | own weeks | 100% | +2.1 (2.0–2.3) | +2.7 (2.3–3.2) | +3.3 (2.9–3.8) | +4.0 (3.8–4.4) | +4.9 (4.6–5.2) | `dropship_sim_nohm.md` |
| conservative | lookup | own weeks | 100% | +1.9 (1.7–2.2) | +2.4 (2.0–3.0) | +3.0 (2.6–3.7) | +3.7 (3.4–4.2) | **+4.4 (4.1–4.9)** | `dropship_sim_nohm.md` |

- **All drop-ship does not depend on the weekly shape.** Every unit is on hand from week 2.
- **Margin levels** (full model, flat, own weeks, f 100%): rule of thumb 47.4% → 52.7%, model 49.6% → 58.0% from
  0% to 100% drop-ship.
- **At a 90% pre-buy for both rules,** the own-weeks gains are +2.5 / +3.1 / +3.7 / +4.4 / +5.3, because the rule
  of thumb suffers more at 90% than at 100%. The table uses each rule at its best share.

## 4. Small departments (E98, E102), five samples

The full model, flat valuation.

| department size (launches per window) | share of demand | even weeks, E47 shares, 2w | **own weeks, 90/90%, 2w** | **own weeks, 100/100%, 4w** | original sample, even (E98) |
|---|---|---|---|---|---|
| 3–14 | 7% | +1.5 (1.0–2.0) | **+1.3 (0.4–1.8)** | **+1.0 (−0.2 to +1.7)** | +2.0 |
| 15–29 | 19% | +2.8 (2.5–3.2) | +2.3 (2.0–2.8) | +1.8 (1.3–2.3) | +2.5 |
| 30+ | 74% | +3.4 (3.1–3.7) | +2.9 (2.7–3.2) | +2.3 (2.2–2.5) | +3.5 |

Source: `dept_weekly.py`, `dept_weekly.md` (E112). The even column reproduces `dept_size.py` over the five
samples (`samples/ds_s1..s4.md`). With a 4-week supplier, small departments gain about +1 point, and one sample
is slightly negative.

**Pooling small departments' reorders** by product group (E102) adds, in the small departments themselves:
- +0.44 (0.34–0.50) at 2 weeks (original sample +0.49);
- +0.34 (0.23–0.41) at 4 weeks (original sample +0.41).

Overall it adds +0.04 (0.03–0.04).

Sources: `dept_size.py`, `pool_sim.py`; `dept_size.md`, `pool_sim.md` (original sample) and
`samples/ds_s1..s4.md`, `samples/pool_s1..s4.md`.

## 5. Open-to-buy across departments (E50 / E107), five samples

Department budgets for windows 2–6, everything bought before launch, split within a department by the W=0
forecast. Because nothing is reordered, the weekly shape does not matter.

| department budget split | flat, vs last year's shares | lookup | windows ahead | budget misplaced |
|---|---|---|---|---|
| last year's department shares | (44.0% of max) | (45.3%) | | 19.3% |
| **W=0 forecast** | **+2.9 (2.5–3.2)** | +3.1 (2.5–3.4) | 24/25 | 14.5% |
| half last year, half forecast | +2.3 (1.9–2.5) | +2.3 (1.9–2.6) | 25/25 | 15.7% |
| perfect (actual demand) | +6.2 (5.6–6.5) | +6.1 (5.4–6.5) | 25/25 | 0% |

Source: `otb_sim.py`, `otb_sim.md`. The original sample alone (E69) gave +3.2.

## 5b. Both levers together (E113), five samples, real weekly sales

Department budgets come from the W=0 forecast, and the model rule runs within each department. The comparison is
against counting with last year's department shares. Windows 2–6, own weeks, each arm at its best pre-buy share
(90% at 2 weeks, 100% at 4 weeks).

| model | valuation | lead time | open-to-buy only | reorder rule only | **both** | sum of the two | windows |
|---|---|---|---|---|---|---|---|
| full | flat | 2 weeks | +2.80 (2.41–3.17) | +2.24 (1.94–2.58) | **+5.20 (4.96–5.79)** | +5.04 | 25/25 |
| full | flat | 4 weeks | +2.80 | +1.67 (1.43–1.94) | **+4.60 (4.25–5.14)** | +4.47 | 25/25 |
| full | lookup | 2 weeks | +2.92 | +2.01 | +5.10 (4.84–5.60) | +4.93 | 25/25 |
| full | lookup | 4 weeks | +2.92 | +1.52 | +4.58 (4.25–5.02) | +4.43 | 25/25 |
| conservative | flat | 2 weeks | +2.80 | +1.97 | **+4.94 (4.61–5.51)** | +4.77 | 25/25 |
| conservative | flat | 4 weeks | +2.79 | +1.46 | **+4.39 (4.01–4.98)** | +4.25 | 25/25 |
| conservative | lookup | 2 weeks | +2.94 | +1.76 | +4.88 (4.62–5.37) | +4.70 | 25/25 |
| conservative | lookup | 4 weeks | +2.92 | +1.32 | **+4.39 (4.16–4.88)** | +4.24 | 25/25 |

- **Open-to-buy only** is the rule of thumb with department budgets by the forecast. **Reorder rule only** is the
  model rule with last year's budgets.
- **The two levers are additive, slightly more.** The combination beats the sum of its parts by 0.13–0.22 points
  in every cell. A better department budget gives the within-department forecast the right amount to place.
- The counting + last-year baseline is 42.4% of max (flat). A perfect department plan plus the model rule would
  reach +8.5 / +7.9 (full) and +8.2 / +7.7 (conservative).
- On these five windows the reorder rule with perfect department totals is worth +2.5 / +1.9 (full) and
  +2.3 / +1.8 (conservative). That is a little below the 7-window figures in §2.
- **Under even demand** the combined gain is +5.5 / +5.4 (full, flat).

Sources: `combo_sim.py`, `combo_sim.md`, `combo_sim_nohm.md`. Per-sample levels: `samples/combo_levels*.csv`.

## 5c. In accounts form (E115)

`VILLOID_WORTH.md` restates §2, §3 and §5b for an accounts calculation. For each scenario it gives the counting
rule's base (% of max), the gain in points and the ratio model ÷ counting − 1, each with its five-sample range.
Conservative model, flat valuation:
- department plan already right: +5.4% / +4.4% of season gross margin (2 / 4 weeks);
- with open-to-buy: +11.7% / +10.4%;
- 40% / all drop-ship: +6.6% / +9.2%.

## 5d. Scope share and the counting retailer's department plan (E118, E119)

**Scope (E118, `scope_share.py`, `scope_share.md`).** Shares of a year's sales value (calendar 2019), with age from
the article's first sale on full H&M:

| | replica | full H&M |
|---|---|---|
| new launches, weeks 2–8, in the simulated departments (the core scope) | 32.4% (32.0–32.7) | 24.2% |
| all new launches, first 8 weeks | 43.4% | 41.4% |
| first 26 weeks | 72.7% | 72.3% |
| carry-over | 27.3% | 27.7% |
| never-out-of-stock | 29.3% | 30.0% |

Over the last 52 weeks the core is 27.7%. Scope-adjusted figures (244.4 MNOK × core scope × ratio, paired per
sample), conservative model:
- department plan right: 4.2 / 3.5 MNOK (2 / 4 weeks);
- with open-to-buy: 9.2 / 8.2;
- 40% / all drop-ship: 5.2 / 7.3.

**Department plan (E119, `combo_sim.py`).** The model keeps forecast budgets. Conservative model, ratios at 2 / 4
weeks by the counting retailer's plan:
- last year's shares: +11.7% / +10.4%;
- last year × 8-week trend: +14.5% / +13.1% (the trend makes the plan worse: base 41.3% vs 42.4%);
- 50/50 last year and forecast: +6.2% / +5.0%;
- plan right (row A): +5.4% / +4.4%.

So the realistic range is **+4.4% to +11.7%, or 3.5–9.2 MNOK** scope-adjusted at cost 0.40, with the default model
(the one before E117). At Villoid's calibrated cost it is 2.6–8.1 MNOK (§5e). With E117 (E121, not used) it was
+5.0% to +11.7%, or 4.0–9.3 MNOK. Tables: `VILLOID_WORTH.md` §2b, §2c, §2f.

## 5e. Unit economics (E123) and where the gain sits (E124)

**Unit economics, default model (E127, `samples/econ_pre_nohm.md`).** Conservative model at the calibrated cost
(0.365, outlet 0.20):
- plan right (A): +4.2% / +3.3%, or 3.3 / 2.6 MNOK;
- last year's shares (B): +10.3% / +9.1%, or 8.1 / 7.2 MNOK.

**This is the planning range: 2.6–8.1 MNOK.** At cost 0.40 the same model gives A +4.7% / +3.7% and B +11.7% /
+10.4% on these windows.

**Unit economics, E117 (not used)** (`econ_sim.py`; conservative E117, windows 2–6). Moving the unit cost from 0.40 to 0.53, a 47%
full-price margin, inflates the ratio:
- plan right (A): +9.3% / +7.6%;
- with last year's shares (B): +23.9% / +21.9%.

That is because the simulated counting retailer would then realise only 19% gross margin on revenue. Calibrating
the cost so that it realises Villoid's 47.2% (0.365 at salvage 0.20) gives A +4.6% / +3.7% and B +10.3% / +9.4%, or
2.9–8.1 MNOK scope-adjusted. Salvage matters about as much as cost: at cost 0.40, B is +15.9% at salvage 0.10 and
+8.7% at 0.30. Table: `VILLOID_WORTH.md` §2d.

**Where the gain sits** (`dept_gain.py`, `dept_gain.md`):
- the top 5 departments carry 60–64% of the gain on 33% of demand, the top 20% carry 93–98% on 73% (in-sample; see
  E128 below);
- upper-body garments carry 45% of the gain, and the cheapest two price fifths 63%;
- department size does not matter much.

**Is it stable? (E128, `dept_stab.py`, `dept_stab.md`).** The E124 shares pick the departments on the same 7 windows
they are scored on. Default conservative model, plan right, 4-week supplier (2-week in brackets):

| top departments, picked on | share of the gain, replica (5 samples × 7 windows) | Aug 2020 holdout, full H&M (4 seeds) |
|---|---|---|
| the same windows (E124, in-sample), top 5 | 63% (59%) | – |
| each window's own top 5 (in-sample) | 89% (77%) | 103% (78%) |
| the other 6 windows, top 5 | **53% (53%)**, by sample 37–68% | – |
| earlier windows only, top 5 | **47% (50%)**, by sample 32–54% | – |
| the replica's 7 windows, top 5 | – | **71% (55%)** |
| full H&M's 7 windows, top 5 | – | **42% (48%)** |
| other windows / full H&M's 7 windows, top 20% | **80% (83%)** | **72% (75%)** |
| earlier windows only, top 20% | 76% (77%) | – |

- Every window has a few departments that carry most of its gain. **Which ones changes with the season.** The E124
  top 5 carry only 23% in Oct–Nov 2019; in that window 0.6 of its own top 5 are in the pooled top 5.
- Swimwear gives 0–2% of the gain in Jun–Nov 2019, 30% in Dec–Jan and 22% in Jun–Jul 2020. Blouse gives 29% in
  Jun–Jul 2019 and −4% in Oct–Nov.
- Dress (top 5 in 23 of 35 sample-windows), Blouse (20), Trouser (19), Jersey fancy (17) and Jersey (17) recur.
- **The top 20% (21–22 departments, about 70% of demand) carry 72–83% of the gain out of sample**, in each case.
- The gain itself holds on the holdout: 2.8 points (2.4–3.2) at 4 weeks, 3.6 (3.3–4.0) at 2 weeks, every seed.

Rollout order: `VILLOID_WORTH.md` §2e.

## 5f. The season sim's own assumptions: stock-outs and returns (E138, E139), five samples

Conservative default model, windows 2–6, own weeks, outlet 0.20. Each row re-calibrates the unit cost so that the
counting retailer realises Villoid's 47.2%. Ratio over counting, 2-week / 4-week suppliers; points = row A gain. Full
table with MNOK: `VILLOID_WORTH.md` §2g.

| assumption | cost | A ratio | B ratio | A, points | MNOK |
|---|---|---|---|---|---|
| sales = demand, no returns (E127) | 0.365 | +4.2% / +3.3% | +10.3% / +9.1% | +2.15 / +1.67 | 2.6–8.1 |
| stock-outs uncensored, strict | 0.365 | +4.4% / +3.5% | +10.6% / +9.5% | +2.27 / +1.81 | 2.8–8.4 |
| stock-outs uncensored, loose | 0.366 | +4.7% / +3.8% | +11.0% / +9.9% | +2.39 / +1.93 | 3.0–8.7 |
| 25% returned | 0.325 | +3.1% / +2.2% | +9.1% / +8.1% | +1.31 / +0.95 | 1.7–7.2 |
| 35% returned | 0.304 | +2.4% / +1.8% | +8.2% / +7.5% | +0.94 / +0.69 | 1.4–6.5 |
| 35%, full-body garments 50% | 0.297 | +2.4% / +1.8% | +7.8% / +7.2% | +0.89 / +0.68 | 1.4–6.2 |
| 50% returned | 0.266 | +1.4% / +1.1% | +6.7% / +6.4% | +0.46 / +0.35 | 0.9–5.3 |

- **Stock-outs** (`censor_build.py`, `censor_build.md`, `samples/censor_build_loose.md`), found on full H&M:
  - strict: 2.7% of launches and 3.1% of units, +1.7% demand;
  - loose: 10.4% of launches and 11.1% of units, +5.8% demand.
  - The gain rises a little. The full model goes from A +4.7% / +3.5% to +4.9% / +3.8% (strict) and +5.2% / +4.1%
    (loose).
- **Returns** (`econ_sim.py --returns`) lower the gain. Returned units resold in season fill part of the counting
  rule's stock-outs, and a cost consistent with 47.2% after returns is lower.
  - Full model at 35%: A +2.8% / +2.0%, B +8.6% / +7.9% (1.6–6.8 MNOK).
  - At an unchanged cost of 0.365, 35% gives 1.8–8.7 MNOK. That cost is not consistent with Villoid's realised margin.
- **Sources:** `samples/econ_unc*`, `econ_uncl*`, `econ_ret*`.

## 6. Early markdowns of predicted losers (E105), five samples

The day-2 bottom 30% of each department is cut by 25% from life week 3. Response from churn C80: e = −1.55, so
the cut lifts demand ×1.56. Model stock rule, flat valuation. Versus no early markdown:

| who is cut | even weeks | own weeks (E105b) | lookup, even | e = −1.06 |
|---|---|---|---|---|
| model bottom 30% | −2.19 (−2.23 to −2.15) | −2.14 (−2.20 to −2.06) | −1.88 | −2.50 |
| counting bottom 30% | −3.32 (−3.46 to −3.22) | −3.16 (−3.24 to −3.08) | −2.68 | −3.93 |
| model minus counting | +1.13 (+1.03 to +1.31), 35/35 | +1.02 (+0.94 to +1.17), 35/35 | +0.79 | +1.44 |
| true bottom 30% | +0.21 | +0.16 | +0.38 | −0.33 |
| cut exactly where it pays (bound) | +1.14 | +1.00 | +1.80 | 0.00 |
| day-14 sell-through rule | | −3.86 | | |

**No rank-based early cut beats "no early markdown" in any of 35 windows.** Sources: `markdown_sim.py`,
`markdown_sim.md`, `markdown_sim_weekly.md`.

## 7. The model against H&M's merchandisers (E96)

This is a ranking comparison, not a margin figure. It runs on full H&M as a single run, so there are no samples:
the replica has no store rollout to compare against. The model's day-2 call uses product and customer signals
only (the E90 model); H&M's call is its rollout to stores on days 7–20.

| | precision | recall | winners' units captured |
|---|---|---|---|
| H&M rollout, all launches | 0.165 | 0.276 | 0.355 |
| model, day 2, top 15% per department | 0.231 | 0.379 | 0.455 |
| like for like: online-only launches, online outcome (rollout / model) | 0.129 / 0.177 | 0.327 / 0.422 | 0.502 / 0.674 |

The two overlap on 22% of picks; their union catches 54% of winners. Source: `channel_eval.py`, `channel_eval.md`.
It has no margin translation yet. The nearest money proxy is the conservative stock gain in sections 1–2.

**Ranking edge on the replica, five samples (E97):** +10.3 points of winners' sales captured (8.8–11.2) for the
full model and +8.9 (7.7–10.0) for the conservative model, 7/7 windows in every sample. Source:
`villoid_samples_e47.md`, `villoid_samples_conservative.md`.

## 7b. Buyer plus model as a stock policy (E135, `policy_sim.py`, `policy_sim.md`)

**The buyer's call is a proxy.** It is H&M's rollout of an online launch to stores, made with up to 20 days of sales.
It is a distribution decision, not a buy. The sim hands it to the buyer already at the pre-buy and at the day-2
reorder, which flatters the buyer. On the replica each launch gets the call H&M made for the same article on its full
customer base, about 50 times Villoid's, which flatters it more.

Set-up:
- online-only launches, online units in weeks 2–8 (store sales made by the rollout itself do not count);
- each launch's own weekly sales, department totals right, cost 0.365, outlet 0.20;
- the buyer buys a flagged launch R times as deep (R = 2.3–2.6 on H&M, 1.4–1.7 on the replica, measured on the other
  windows).

Gain against the counting rule, conservative model, 2-week / 4-week suppliers:

| policy | full H&M (7 windows) | replica (5 samples × 7 windows) |
|---|---|---|
| (a) model alone | **+4.3 / +3.5** | +1.5 / +0.8 |
| (b) buyer alone (rollout proxy) | −0.7 / −0.0 | +0.3 / +0.4 |
| (c) second opinion: a flagged launch keeps at least the buyer's depth, the rest pay for it | +1.1 / +1.9 | +0.9 / +0.9 |
| (d) either: each launch gets the larger of the two quantities, scaled back to the budget | +2.9 / +3.2 | **+1.7 / +1.7** (ahead of (a) in 24 / 31 of 35) |

The full model gives the same pattern (+4.5 / +3.5 alone on H&M). On the replica, (d) is +0.3 / +0.8 points above the
model alone (+1.73 against +1.47, +1.67 against +0.84).

**Where each wins:**
- **The buyer's call helps on "buyer only" launches:** flagged, but not in the model's day-2 top 15%. They are 15–25%
  of launches and 25–30% of demand, and gain +1.2 to +2.4 points.
- **The cost lands on the rest:** the "neither" launches (+0.1 to −4.1, depending on the policy) and the model's own
  picks (−0.4 to −2.8).
- **Protecting the buyer's depth (c) loses to the model alone** in three of the four cases and ties in the fourth
  (replica, 4 weeks: +0.9 against +0.8). Taking the larger quantity and rescaling all launches (d) costs least.

## 7c. The model only where it pays (E136, `scope_sim.py`, `scope_sim.md`), five samples

The counting rule handles the segments E124 found gain about nothing: the top price fifth of each department, and
Underwear, Nightwear and Accessories. The model handles the rest. Conservative model, 7 windows, own weeks, plan
right, cost 0.365, outlet 0.20; 2-week / 4-week suppliers:

| policy | gain vs counting | model touches |
|---|---|---|
| model on every launch | **+2.38 (2.24–2.62) / +1.95 (1.84–2.18)** | 100% |
| counting rule on the E124 segments | +1.63 (1.54–1.82) / +1.33 (1.27–1.51) | 66% of launches, 74% of demand |
| counting on cells with gain ≤ 0 on the other windows (no in-sample choice) | +1.76 (1.46–2.31) / +1.43 (1.14–1.99) | 76%, 80% |
| model sets the E124 segments' budget, counting splits it inside | +2.18 (1.98–2.42) / +1.86 (1.72–2.13) | 66% (item choice) |

- **Scoping lowers the gain by a third.** The excluded launches' own gain under the model is slightly negative
  (−0.15 / −0.24), but the model's value there is the budget it moves out of them, mostly the slow premium lines.
- **The item choice inside those segments is worth only 0.1–0.2 points.** Buyers can pick items there, as long as
  the model sets the segment's total.

## 8. Views data (E78, E111; simulation)

Original sample only, flat valuation, each rule at its best pre-buy. Not run on the other four samples.

| day-1 views signal | none | r = 0.3 | r = 0.5 | r = 0.7 | source run |
|---|---|---|---|---|---|
| 2-week reorders, even weeks (E78) | +3.3 | +4.7 | +7.7 | +13.0 | `views_curve.py`, `views_curve.md` |
| 4-week reorders, even weeks (E78) | +3.0 | +4.0 | +6.0 | +9.4 | `views_curve.md` |
| **2-week reorders, own weeks (E111)** | **+2.9** | **+3.7** | **+5.3** | **+8.8** | `shape_sim.py`, `samples/shape_views0x.md` |
| **4-week reorders, own weeks (E111)** | **+2.2** | **+2.4** | **+3.1** | **+4.4** | `samples/shape_views0x.md` |
| 40% drop-ship, others 100% pre-buy, own weeks | +3.5 | +4.0 | +5.1 | +7.2 | `dropship_sim.py`, `samples/ds_views0x.md` |
| **all drop-ship (shape-free)** | **+5.5** | **+7.0** | **+9.8** | **+15.5** | `samples/ds_views0x.md` |

The views gain over "none" with a moderate signal is +2.4 at 2 weeks, +0.9 at 4 weeks and +4.3 with all brands on
drop-ship terms. Under even demand it was +4.4 and +3.0. Views pay through post-launch orders, so their value
depends on the supply terms. The views dumps are `plan_dump.py ... --views r` on the original replica (E78).

## 8b. What the photos are worth once pre-buy is the main decision (E114), five samples

The comparison uses the images loop's best model (a30e8be: ViT-L/14 photo ridge score, PCA 8 and a photo + text
MLP probe, in the pre-launch and day 1–3 models) and the same model with every image feature removed. Its
`photo_value.py` dumps for the five replica samples were run from a copy in this loop's scratchpad. Scope is
departments with 30+ launches per window, as in that loop. Own weeks, each rule at its best pre-buy (90% at 2 weeks,
100% at 4 weeks).

| model, gain over counting (points) | flat, 2 weeks | flat, 4 weeks | lookup, 2 weeks | lookup, 4 weeks |
|---|---|---|---|---|
| images loop, no photos | +2.25 (1.87–2.65) | +2.09 (1.76–2.41) | +2.18 | +2.03 |
| **images loop, with photos** | **+3.22 (2.84–3.58)** | **+3.20 (2.88–3.52)** | +2.97 | +2.93 |
| **photos are worth** | **+0.98 (0.77–1.14)** | **+1.11 (0.94–1.25)** | +0.80 (0.58–0.99) | +0.90 (0.71–1.13) |
| this loop's default model (ViT-B/32 ridge + PCA), same departments | +2.90 (2.66–3.15) | +2.30 (2.11–2.45) | +2.70 | +2.20 |

- **The photos' value does not shrink when pre-buy is the main decision.** It is +1.1 at 100% pre-buy, against
  +0.93–0.95 with even demand. At a 4-week lead the whole gain is pre-launch allocation, and photos carry about a
  third of it.
- **This loop's default pre-launch forecast is the weaker one.** At 100% pre-buy the images loop's model earns
  +3.20, against +2.30 for this loop's default. Porting its pre-launch recipe (`W0_RECIPE.md` on
  `claude/images-v3-f88f7c`) would be worth about +0.9 points with 4-week suppliers and +0.3 with 2-week ones, at
  this scope.

Sources: `photo_margin.py`, `photo_margin.md`; `samples/photo_levels_{full,noimg,own30}.csv`,
`samples/photo_shape_{full,noimg}.md`; `shape_sim.py --min-group=30` for this loop's model.

**With both levers (E116, `combo_sim.py`, windows 2–6, same 30+ departments).** Last year's department volumes come
from this loop's dumps of the same sample; they are data-only. Against counting with last year's shares:

| model | 2 weeks | 4 weeks |
|---|---|---|
| this loop's model | +4.35 (3.77–4.89) | +3.67 (3.19–4.11) |
| images study model, with photos | **+4.58 (4.20–5.22)** | **+4.53 (4.25–4.99)** |
| images study model, no photos | +3.92 (3.62–4.66) | +3.75 (3.42–4.41) |

All cells are ahead in 25/25 windows. Open-to-buy is smaller on this scope (+1.8 against +2.8 with all 15+
departments). The images model's photos are worth +0.66 / +0.78 in the combined set-up.
`samples/combo_img_{full,noimg}.md`, `samples/combo_own30.md`.

## 8c. The ported photo recipe (E117): merged, then switched off after the holdout (E126), five samples

E117 merged the images loop's ViT-L/14 ridge score, PCA dims and photo + text network into `early_train.py`. The
7-window score is 0.6302 vs 0.6194 over four seeds (E120), and W=0 is 0.559 vs 0.522 (seed 0).

**E126, the holdout over four seeds** (`holdout_compare.py`, `holdout_compare.md`):

| model | seeds 0 / 1 / 2 / 3 | mean |
|---|---|---|
| E117 | 0.604 / 0.630 / 0.613 / 0.637 | 0.621 |
| pre-E117 (default) | 0.649 / 0.666 / 0.659 / 0.658 | 0.658 |
| photos only (ViT-L/14, no network) | 0.671 / 0.664 / 0.674 / 0.660 | 0.667 |

- **E117 − pre-E117: −0.037** [−0.080, +0.012] over departments ([−0.074, +0.012] over articles), lower at all four
  seeds.
- **E117 − photos only: −0.046** [−0.087, −0.001].
- **Photos only − pre-E117: +0.009** [−0.019, +0.038].

What was checked:
- **Coverage is not the cause:** photo embeddings exist for 99.9% of the holdout launches, as in every window, and
  none are defaulted (`emb_coverage.md`).
- **No leakage:** every probe is fitted on training launches only.
- **Where the loss sits:** Ladieswear upper-body garments. Five departments (Basic 1, Suit jacket, Knitwear,
  Trouser, Jersey) sum to −0.050.

**Verdict:** the photo + text network does not generalise to the period after the windows; the better photo
embedding does. E117 is switched off and the money uses the default model (§1). The figures below are kept as the
record of E117. Margin on all 15+ launch departments, own weeks, best shares, flat:

| | 2 weeks | 4 weeks | ratio (A / B), 2 weeks | 4 weeks |
|---|---|---|---|---|
| within departments (A) | +2.96 (2.82–3.13), was +2.81 | +2.47 (2.36–2.60), was +2.24 | +6.2% | +5.2% |
| both levers vs counting + last year (B) | +5.16 (4.92–5.79), was +5.20 | +4.66 (4.39–5.16), was +4.60 | +12.2% | +11.0% |

The port lifts the within-department gain by +0.15 / +0.23 and leaves the combined gain unchanged.

**E121, the conservative model with E117** (plan dumps `--flags USE_HMDEC=0,USE_E7=0`, five samples):
- within departments: flat +2.82 (2.73–2.95) / +2.37 (2.28–2.47), was +2.54 / +2.09; lookup +2.5 / +2.1, was +2.3 / +1.9;
- both levers: flat +4.96 (4.70–5.68) / +4.52 (4.17–5.19), was +4.94 / +4.39;
- drop-ship (4-week, others 100%): +2.4 / +3.0 / +3.6 / +4.4 / +5.4 at 0 / 20 / 40 / 60 / 100%, was +2.1 … +4.9.

In ratio form (flat):
- plan right: +5.9% / +5.0%;
- with open-to-buy: +11.7% / +10.7%;
- 40% drop-ship +7.3%, all +10.3%;
- scope-adjusted (core): 4.7 / 4.0 MNOK, 9.3 / 8.5 MNOK, 5.8 MNOK and 8.1 MNOK.

At Villoid's calibrated cost the two models differ by less than 0.4 MNOK (`VILLOID_WORTH.md` §2f).

Sources: `samples/shape_l14*.md`, `samples/combo_l14*.md`, `samples/dropship_l14*.md`, `seed_compare_e117.md`,
`samples/worth_table.md` (E117) and `samples/worth_table_pre_e117.md` (default).

**E129, photos only on the 7 windows** (`seed_compare_e129.md`): 0.6184 against 0.6194 over four seeds, −0.0010
[−0.0124, +0.0104], ahead in 4 of 7 windows. Not used either. E117 against photos only is +0.0118 [+0.0048, +0.0187],
7 of 7 windows. So all of E117's window gain came from the network, the part that lost the holdout.

**E131, the keep rule** (`program.md`, `guard_check.md`):
- No rule on the 7-window scores catches the network: it is +0.0118, 7 of 7 up.
- Scoring the windows the holdout's way (weeks 2–5, departments with 10+ launches, 2 seeds) flags the E117 bundle:
  +0.0051, 4 of 7 windows down.
- Only a period no decision has used catches the network itself. That is part 6 of the rule, and shadow mode at
  Villoid (`SHADOW.md`).

## 9. H&M scale (full data, a single run, even weekly demand unless stated)

| figure | value | source |
|---|---|---|
| E47 best shares, E43 W=0, log-normal reorders | +3.7 (2w; rule of thumb 70%, model 50%) / +3.0 (4w; both 90%) | `plan_sim.md` (BRIEF's H&M table) |
| E53: E49 W=0 at 90% / 4 weeks | +4.1 | `plan_sim2.md` |
| E94: current W=0 (E49) + Poisson reorders, best shares | +5.0 (2w) / +4.3 (4w) | `views_curve.py` on `plan`, `hm_online_e47.md` |
| E94: same, store sales taken out of the outcome | +4.7 / +4.4 | `hm_online_e47.md` |
| E52 drop-ship 0/20/40/60/100% (4w, 90%) | +4.1 / +6.1 / +9.0 / +10.3 / +14.0 | `plan_sim2.md` |
| E50 open-to-buy by W=0 vs last year | +2.8 (5/5 windows) | `plan_sim.md` |
| E45 lead time at 70% pre-buy, L = 0/2/4/6 weeks | +3.7 / +3.2 / +2.2 / +0.8 | `ops_sens.md` |
| E39 ceiling: all stock placed after day 2, no lead time | +11.3 (7/7) | `ops_sim.md` |
| E109: current W=0 (v_both) + Poisson reorders, best shares (50–100% grid), even weeks | +5.2 (2w) / +4.8 (4w) | `shape_sim.py --arrow --w0=v_both`, `shape_sim_hm.md` |
| **E109: same, H&M's own weekly sales** (17% of weeks 2–8 units in week 2, 12% in week 8) | **+4.9 (2w; rule of thumb 80%, model 70%) / +4.4 (4w; both 90%)** | `shape_sim_hm.md` |
| E109: same, own weeks, lookup valuation | +4.6 / +4.1 | `shape_sim_hm.md` |
| E109: own weeks at the old 90% / 70% shares | +5.5 (2w) / +2.4 (4w) | `shape_sim_hm.md` |

At H&M scale real weekly sales cost about 0.4 points, against 0.6–0.8 on the replica. H&M's weekly pattern is
flatter and far less noisy. The 4-week trap (a 70% pre-buy) costs half the gain here, as on the replica.

## 10. Disagreements found, and what was done

**BRIEF.md (fixed in this commit, E106).** The Villoid headline used the original sample and even demand.

| where in BRIEF | said | reconciled figure (section) |
|---|---|---|
| headline table, ranking | 36% → 47%, +11 | 38% → 48%, +10 (9–11) (§7) |
| headline table, 2-week reorders | +3.3 (70/90% pre-buy) | +2.8 (2.7–3.0), both 90% (§2) |
| headline table, 4-week reorders | +3.0 (both 90%) | +2.2 (2.2–2.3), both 100% (§2) |
| headline table, 40% drop-ship | +4.0 | +3.5 (3.1–4.0) (§3) |
| headline table, all drop-ship | +5.5 | +5.3 (5.1–5.5) (§3) |
| headline table, department budget split | +3.2 | +2.9 (2.5–3.2) (§5) |
| "pre-buy 70–90%" | | 90% at 2 weeks, 100% at 4 weeks (§2) |
| "plan with about +3 points" | | +2 to +3 (§1) |
| rollout section: conservative vs full | +2.8 / +2.7 vs +3.3 / +3.0; +2.6 to +5.0 drop-ship | +2.5 / +2.1 vs +2.8 / +2.2; +2.1 to +4.9 (§2, §3) |
| stability section | +3.1 / +2.9; +3.5 in 30+ and +2.0 in small departments | +2.8 / +2.2; +2.9 (2.7–3.2) and +1.3 (0.4–1.8), own weeks (§2, §4) |
| lookup valuation | +2.8 / +2.4 instead of +3.3 / +2.8 | +2.6 / +2.1 instead of +2.8 / +2.2 (§2) |
| small-department pooling | "+2.0 → +2.5" | +0.4 (0.3–0.5) in small departments (§4) |
| conservative range | +2.6 to +3.3 | +1.9 to +2.8 (§1); +2.1 to +3.0 with E117 |
| headline table | a stray footnote line split the table | fixed |

- **Labelled, not changed:** the scale table and the views table now say "original sample, even demand".
- **H&M section:** the table (+3.7 / +3.0) is the E43 pre-launch model with log-normal reorders and even demand.
  BRIEF now adds the current figure on H&M's own weekly sales: +4.9 / +4.4 (§9, E109). The H&M drop-ship row
  (+4.1 to +14.0) is still even demand.

**REPORT.md (flagged, left as the per-experiment record).** These per-experiment figures are right for the run they
describe but are not the reconciled ones:
- **E69:** E47 +2.5 / +2.4 and E52 +2.3 … +5.3. Log-normal reorders, superseded by E77.
- **E77:** +3.3 / +3.0 and E52 +3.0 … +5.5. Original sample.
- **E92:** conservative +2.8 / +2.7. Original sample; superseded by E101 and §2.
- **E98:** +2.0 / +2.5 / +3.5, and **E102:** +0.49 / +0.41. Original sample (§4).
- **E100:** +2.8 / +2.4. Original sample; five samples give +2.9 / +2.5 (§2).
- **E69 open-to-buy:** +3.2. Original sample (§5).
- **E47–E104 in general:** every margin figure assumes even weekly demand. See the E108 section.

REPORT now points to this file at the top of its money sections.

## 11. Consistency pass (E125, revised after E126)

All five documents now quote the same three things:
- **Model:** the default, the one before E117. Its 7-window mean is 0.6194 over four seeds. E117 (0.6302) was
  switched off after E126.
- **Holdout:** the August 2020 holdout at **0.658** over four seeds (0.649 at seed 0). E117 scored 0.621 and the
  rule of thumb 0.527.
- **Money:** the default model's money in §1 / `VILLOID_WORTH.md`, with the conservative planning case:
  - +1.9 to +2.8 points within departments;
  - +4.4 to +5.2 with both levers;
  - ratio +4.4% to +11.7%, or 3.5–9.2 MNOK scope-adjusted at cost 0.40, and **2.6–8.1 MNOK at the calibrated cost
    of 0.365**.

The E125 pass below first moved everything to E117; E126 moved it back.

| document | changed in E125 |
|---|---|
| BRIEF.md | headline table to E117 (ranking +11 (10–13), 2w +3.0, 4w +2.5, drop-ship +3.8 / +5.6, open-to-buy +2.7, both levers +5.2 / +4.7); holdout bullet 65% → 60% with the drop stated; stability and conservative paragraphs and the range to E117 |
| MODEL_CARD.md | 7-window row to the four-seed 0.630; holdout row to 0.604 (was 0.649); replica row to five samples (0.491 vs 0.376); season P&L line to E117 |
| REPORT.md | "current model" box at the top of the headline section; E117 and the pre-E117 default added to the E27 holdout table |
| CASE_NUMBERS.md | §8c two-seed → four-seed; §5d E117 range added; §5e new |
| villoid_pipeline.md | money lines to E117 |
| VILLOID_WORTH.md | already on E117 (E121); §2d / §2e added (E123, E124) |

**Still differing, on purpose:**
- **Labelled pre-E117 figures.** CASE_NUMBERS §2–§5b, §3–§8 and BRIEF's scale, views and H&M-scale tables are
  per-experiment records on the model before E117 and say so. Re-running them on E117 would move them by about the
  E121 margin (+0.1 to +0.5 points).
- **Department size.** BRIEF's department-size line (E112) is pre-E117 and labelled. E124 supersedes it for
  rollout.
- **H&M scale.** BRIEF's H&M section (+3.7 / +3.0, +4.9 / +4.4 on own weeks) is pre-E117. E117 was not re-run on
  full-H&M plan dumps.
- **Window sets.** E123's A rows run on windows 2–6 (+5.2% / +4.2% at 0.40 / 0.20); §1 and `VILLOID_WORTH.md` §2
  use all 7 windows (+5.9% / +5.0%).
