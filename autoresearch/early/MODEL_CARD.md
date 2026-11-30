# Model card: early-winner forecaster (H&M backtest, Villoid target)

**What it does.** For each new product it predicts weeks 2–8 unit sales (days 7–55 after the first sale). Two
modes: before any sale (W=0, for planning) and after 1–3 days of sales (W=1–3, for reorders and attention). It
ranks products within their department; "winner" means the department's top 10% by weeks 2–8 units.
Code: `early_train.py` at the branch tip (lean model; switches documented in the file header block). Results and
commands: `REPORT.md`; business summary: `BRIEF.md`; reproducibility: REPORT "Reproducibility check (E83)".

## Inputs

- **Before launch:** product attributes (type, department, section, garment group, colour, pattern); launch month
  and weekday; launch price and price vs department. Product photo (CLIP ViT-B/32: an out-of-fold ridge score plus 8
  PCA dimensions). The images study's ViT-L/14 embedding and photo + text network can be switched on (`IMG_L14`,
  `IMG_MLP`; E117), but are off: they lost the untouched holdout (E126). Description (TF-IDF ridge score, W=0 only);
  earlier colours of the same style (first-28-day
  sales); the department × launch-month prior.
- **After 1–3 days, in addition:** units, buyers, revenue, online share, days with sales, launch-day and last-day
  units, buyers who came back on another day, buyers who took 2+, sales vs similar launches of the week; the style
  wave (other colours launched within 7 days: pooled style forecast and this colour's share); Stockholm weather
  over the early days (temperature, anomaly, rain, sun).
- **Not used, and why:** customer histories and value (noise at 1–3 buyers), co-purchases, competition and
  markdowns (tested, no gain); views, stock and returns (not in the data).

## Outputs

Point forecast (log units), calibrated P(winner) (isotonic on earlier periods), P10/P50/P90 (LightGBM quantiles,
calibrated to 80% coverage), and a target stock from a Poisson newsvendor at critical ratio 0.6 (`buyer_sheet.py`).

## Training

LightGBM Tweedie (power 1.3), bag of 3, on every launch whose 8-week outcome had finished before the forecast
date. The W=0 model weights Mar–Jun 2020 lockdown launches ×0.25 and same-calendar-month launches ×2. **Retrain
monthly:** a 2-month-old model loses nothing measurable, a 6-month-old one 0.013 on both full H&M and the replica
(E84).

## Performance (units captured, mean of day 1–3; 95% intervals by department bootstrap)

| Test | Model | Rule of thumb (sort by sales so far) |
|---|---|---|
| 7 rolling windows, Jun 2019 – Jul 2020 (4 seeds) | **0.619** (0.616–0.622; E117 0.630, not used) | 0.53 |
| Edge over naive, 7 windows (E18a bootstrap) | +0.086 [+0.061, +0.112] | |
| Untouched Aug 2020 holdout (4-week outcome; 4 seeds) | **0.658** (0.649–0.666; E117 0.621) | 0.527 (edge +0.122 [−0.004, +0.240] at seed 0) |
| Villoid-like replica (online, 2% of customers; five samples) | 0.479 (E117 0.491) | 0.376 (edge +0.103, 0.088–0.112) |
| Before launch (W=0), 7 windows | 0.522 (E117 0.559) | – (random 0.33) |

Day-1 winners caught: 0.26 vs 0.18. P(winner) is reliable up to about 0.3 (Brier score 6–8% better than a
constant). Calibrated P10–P90 ranges cover 80%. Season P&L at Villoid scale (five samples, real weekly sales,
simulation; `CASE_NUMBERS.md` §1):
- +1.9 to +2.8 points of gross margin within departments at 2–4-week lead times, conservative to full model;
- +4.4 to +5.2 with department budgets by the forecast as well;
- in accounts form, 2.6–8.1 MNOK a year at Villoid's calibrated cost (`VILLOID_WORTH.md`).

Pre-buy 90% with a 2-week supplier, 100% with a 4-week one.

**Version note (E117 → E126).** E117 raised the 7-window score by +0.011 over four seeds, but lost the untouched
holdout at every seed: 0.621 vs 0.658. The loss comes from the photo + text network. E117 is therefore switched
off. Photos-only (ViT-L/14 without the network) scored 0.667 on the holdout, but on the 7 windows it is 0.618
against 0.619 over four seeds (E129), so it is not used either.

## Where it fails (7 windows, `error_analysis.md`, `fail_slices.md`)

| Slice | Model | Naive | Note |
|---|---|---|---|
| **Most expensive fifth of a department** (day 3) | 0.134 | 0.289 | under-ranks premium winners; a units-weighted target favours cheap volume |
| Second most expensive fifth (day 3) | 0.289 | 0.320 | |
| Single-colour launches (day 3) | 0.311 | 0.324 | no style wave to pool; 72% of winners are new styles |
| Product type Dress (day 3) | 0.496 | 0.530 | 30% of all lost winner units |
| Departments Dresses / Ladies Sport Bras (day 3) | 0.512 / 0.641 | 0.577 / 0.683 | |
| Spring 2020 launches (lockdown, day 3) | 0.552 | 0.554 | no edge in a demand shock |
| A brand never sold before (Divided / Menswear) | 0.484 / 0.489 | 0.493 / 0.544 | needs ~12 weeks of the brand's own history |
| Cheapest fifth (day 3), styles with 4+ colours (day 3) | 0.473 / 0.500 | 0.272 / 0.346 | where it is strongest |

## Known biases and limits

- **Demand is censored by stock:** a product that sold out looks like a weak seller. This biases against true
  winners that were under-bought.
- **Premium products are under-ranked** (above): they win less often (5.7% vs 12.4%), sell less and sell more
  online, so the model learns to rank them low. Gating them to the naive rank helps the slice but costs overall
  accuracy (E93). For high-price lines, show both ranks.
- **Shocks:** lockdown-period launches mislead the pre-launch prior (hence ×0.25). Expect no edge in the first
  weeks of a demand shock.
- **New brands:** no transfer before the brand has its own sales history.
- **Photos required:** without them the edge drops by 1–2 points at small scale. Products without a photo get no
  image score.
- No sizes, returns, marketing or placement in the data.

## Monitoring in production

1. **Weekly backtest** of the launches whose 8-week outcome just finished: units captured and winners caught by
   department, model vs rule of thumb. Alert if the model trails for 4 weeks in a row, or overall by 2 points.
2. **Calibration:** P(winner) reliability by decile, and P10–P90 coverage (target 80% ± 5). Recalibrate if off.
3. **Input drift:** launches per week, online share, units per launch in days 1–3, share of products without a
   photo or with missing attributes, price distribution by department.
4. **Slices:** track the premium price band and new brands separately (the known weak spots).
5. **Staleness:** retrain monthly; alarm if the model is older than 2 months.
