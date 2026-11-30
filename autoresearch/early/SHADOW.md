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

## 4. Go-live thresholds

To be completed with E134 (the month-to-month noise of each readout).
