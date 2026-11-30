# SHADOW.md: a month of shadow mode at Villoid before the model touches money

Part 6 of the keep rule (`program.md`): a kept change, or the model itself, is checked once on launches that no
decision has used before it drives buying. At Villoid that check is shadow mode. The model runs every day next to
the buyers. Its decisions are logged but never acted on. After the outcomes come in, its decisions are compared with
the buyers' and with the rule of thumb.

Numbers in this file come from the H&M backtest at Villoid size: the replica, 2% of H&M's customers, online only, five
independent samples (`CASE_NUMBERS.md`, `VILLOID_WORTH.md`). How noisy one month is, and so the thresholds below,
come from E134 (`shadow_sim.py`, `shadow_sim.md`).

## 1. What runs every day

One batch job each morning, after the previous day's orders are in. Nothing it produces reaches a purchase order,
a reorder or a price.

| step | for which launches | what is computed and stored |
|---|---|---|
| pre-launch score (W=0) | every product with a launch date in the next 8 weeks, from the day it gets a photo and attributes | forecast of weeks 2–8 units, P10/P50/P90, rank and P(winner) within the department |
| pre-buy the model would place | the same, once the buyer's order for it is due | the department's pre-buy volume split by the W=0 forecast: 90% of the season for 2-week suppliers, 100% for 4-week ones. The department budget is the buyer's own total (row A), and the forecast's share of it is logged as well (row B, open-to-buy) |
| day-1, day-2, day-3 scores | every product in its first 3 days of sales | forecast, P(winner), rank within the department; the rule of thumb's rank (units so far) next to it |
| reorder the model would place | every product at day 2, where the supplier allows a reorder | target stock from a Poisson newsvendor at critical ratio 0.6 around the day-2 forecast, minus stock on hand and on order |
| input checks | all of the above | photo present, attributes complete, days with sales, online share; model version and training cut-off |

The model is retrained monthly (`MODEL_CARD.md`). During the shadow month it is frozen: one version, logged with its
hash, so the readout tests a fixed model.

## 2. What is logged next to the buyer's decision

One append-only table, one row per product per decision point (pre-buy, day 1, day 2, day 3). It is written before
the outcome exists and never edited afterwards. Each row is timestamped and the file is hashed daily, so the readout
cannot be fitted after the fact.

| field | model side | buyer side |
|---|---|---|
| identity | product, style, colour, department, launch date, supplier lead time (2 or 4 weeks, or drop-ship) | – |
| pre-buy | quantity the model would buy, forecast and P10/P90 | quantity actually ordered, order date |
| day 1–3 | forecast, rank in department, P(winner), top-10% flag | – |
| reorder | quantity the model would reorder at day 2 | reorders actually placed (date, quantity) |
| stock and price | – | stock on hand and on order each day; markdowns (date, depth) |
| outcome (filled later) | – | units sold each week, weeks 1–8; units sent to outlet; returns |

The buyer's decisions become a third rule in the readout, next to the model and the rule of thumb. Logging stock and
markdowns matters: a product that sold out looks like a weak seller unless its stock-outs are known.

## 3. The readouts

Both readouts cover the launches of the shadow month, scored the same way as in the backtest.

**After 4 weeks** (weeks 2–5 of the month's launches are in, about 5 weeks after the month ends):
- **Ranking:** units captured within department, the share of the true top-10% sellers' weeks 2–5 units that a
  rule's top 10% picks (departments with 10+ launches in the month). Shown for the model at days 1–3, the rule of
  thumb and the buyer's own ranking (by reorder quantity).
- **Margin, replayed:** the season sim on each product's own weekly sales, weeks 2–5. The model rule against the
  counting rule and against the buyer's actual quantities, department totals as the buyer set them. Villoid's
  calibrated economics: unit cost 0.365, outlet 0.20.

**After 8 weeks** (weeks 2–8 are in): the same two readouts over weeks 2–8. This is the figure the business case
uses (`VILLOID_WORTH.md` §2f).

Each readout comes with a 90% interval by bootstrap over departments within the month.

## 4. What the backtest expects, and how noisy one month is (E134)

From the H&M replica: five samples × the calendar months of the 7 test windows, 70 sample-months of about 1,230
launches each. Default conservative model, plan right, cost 0.365, outlet 0.20 (`shadow_sim.md`):

| readout | backtest expectation per month: mean (sd across months) | standard error within one month | months with the 90% lower bound above zero |
|---|---|---|---|
| ranking edge, units captured, after 8 weeks | +0.091 (0.056) | 0.038 | – (94% above zero) |
| margin, 2-week suppliers, after 8 weeks | **+2.4 points (1.4)** | 0.95 | **79%** |
| margin, 4-week suppliers, after 8 weeks | +2.0 points (1.5) | 1.06 | 57% |
| margin, 2-week suppliers, after 4 weeks | +2.1 points (1.3) | 0.91 | 64% |

The five-sample range of the same gain over windows 2–6 is +2.0 to +2.4 points with 2-week suppliers and +1.5 to
+1.8 with 4-week suppliers (`samples/econ_pre_nohm.md`, row A at the calibrated cost).

**Is one month enough to tell +2.5 points from zero?**
- **Often, not always.** With 2-week suppliers and the 8-week readout, a single month clears zero at 90% confidence
  in about 4 of 5 months.
- **To be 90% sure** of reading a true +2.4 against zero takes about 3 months with 2-week suppliers and 5 with 4-week
  ones (one-sided 5% test, using the sd across months).
- **A short month is too noisy.** The August 2020 simulation (§6) has a standard error of 2.5 points.

## 5. Go-live thresholds

Read the 8-week replay for the 2-week-supplier part of the range. That is the readout with the best signal. The
4-week-supplier part has half the precision, so pool it with the rest of the range.

| after | go live | keep shadowing | stop |
|---|---|---|---|
| **month 1** (readout about 9 weeks after the month ends) | margin gain ≥ +1.0 point and its 90% lower bound > 0, ranking edge > 0, and the model not below the buyer's own decisions in the replay | anything else that is not a stop | margin gain < −1.0 point, or ranking edge < −0.04 (both beyond 2 standard errors below zero) |
| **month 3** (pooled, about 3,700 launches) | pooled margin gain ≥ +1.0 point with its 90% lower bound > 0 | – | anything else: the backtest's +2.0–2.4 is not showing |

- **Why +1.0 point.** It is half the low end of the five-sample range (+2.0). A gain that big after 8 weeks keeps
  the case positive at the calibrated cost: 2.6–8.1 MNOK a year on the full figure, about half of that at +1.0.
- **False alarms.** If the model were worth nothing, the month-1 rule would pass by chance about 1 time in 20, and
  the month-3 rule less often than that.
- **Misses.** If the backtest holds (+2.4), month 1 passes about 4 times in 5. Month 3 passes about 19 times in 20.
- **The buyer comparison is new.** The H&M data has no buyer decisions, so the backtest measures the model only
  against the rule of thumb. Against Villoid's buyers the gain may be smaller. The month-1 go-live therefore also
  requires the model to be no worse than the buyers' own quantities in the same replay.
- **Freeze the thresholds before the month starts.** Record them with the model version in the log.

## 6. A month of shadow mode on the replica's August 2020 launches (E134)

One replica sample, launches 1–18 August 2020: 885 launches in 149 departments, readout after 4 weeks (weeks 2–5, all
the data has). Default conservative model:

| readout | value | 90% interval |
|---|---|---|
| ranking edge, units captured | +0.032 | −0.094 to +0.179 |
| margin, 2-week suppliers | +1.2 points | −2.8 to +5.5 |
| margin, 4-week suppliers | +1.0 points | −3.2 to +5.3 |

This readout would have said "keep shadowing": positive, but nowhere near significant. It covers 18 days of
launches (885, against about 1,230 in a full month), selling 2.3 units each in weeks 2–5. A full month's launches
sell about 3.7 each in weeks 2–8. Plan the shadow period on full calendar months and read it at 8 weeks.
