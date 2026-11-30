# Value-based bidding: what to send the ad platforms

*How the new-customer value work (C50/C54 `newcust.py`, C70 `payback.py`, C98 `bidding.py`) would feed paid
acquisition as conversion values. Ranking numbers from full H&M, money from the Villoid replica (€409 per data
unit). Numbers: `analysis_newcust*.md`, `analysis_payback*.md`, `analysis_bidding.md`, `case_data.json` (c98).*

## What to send

**A calibrated expected 6-month value, not the raw order value.** Map the first order's value to the average
6-month value of past new customers with a similar first order: a table of 20 order-value bands, refreshed monthly
from cohorts whose 6 months have ended. Send that table value (times gross margin, minus expected returns once
returns are in the data) as the conversion value.

- **Why calibrated:** proportional bids on raw first-order spend look better than they are (C50: 2.06×), only
  because raw spend is more spread out. The fair comparison is a calibrated E[value | order], which gives 1.44–1.50×
  the 6-month value per krone of flat bidding at H&M, and 1.58–1.60× on the replica.
- **The model or the order value?** At H&M scale the C50/C54 model adds a little (1.58× vs 1.50× per krone, 6
  months). At Villoid's scale it adds nothing (1.63× vs 1.60×) and is worse at ranking (Spearman 0.75 vs 0.77):
  about 450 new customers a month are too few to learn repeat behaviour. **Start with the calibrated order-value
  table, and add the model once there are tens of thousands of new customers a year.**
- **Bid modifiers worth applying** (C50 profile, repeat value against the average): 5+ items in the first order
  1.5×, top-quarter first-order spend 1.55×, age 25–39 1.19×, every item on markdown 0.80×, acquired on a peak sale
  day 0.79×. Lower bids for sale-day and clearance-led campaigns; raise them for full-price, multi-item first orders.

## When: day 0 or day 7

| conversion value (calibrated) | H&M: value per krone, constant CPA / diminishing returns | replica | rank correlation with 6-month value (H&M / replica) |
|---|---|---|---|
| day 0, the first order | 1.44× / 1.19× | 1.58× / 1.26× | 0.70 / 0.75 |
| day 7, the first week's spend | 1.51× / 1.22× | 1.68× / 1.29× | 0.73 / 0.78 |
| perfect foresight (ceiling) | 2.98× / 1.71× | 3.00× / 1.73× | 1 |

*New customers acquired Oct 2019 – Mar 2020, calibrated on Dec 2018 – Mar 2019 cohorts.*

- The first order is 53–56% of 6-month value and the first week 57–60%; 8.2% buy again within 7 days.
- **Send the day-0 value with the conversion, then restate it at day 7** if the platform accepts value adjustments.
  The week adds +0.07 to +0.10 per krone at constant cost, and +0.03 with diminishing returns. Do not hold back the
  conversion until day 7: platforms learn from conversions that arrive inside their attribution window, and a
  late signal weakens the learning more than the better value helps. Check each platform's adjustment window
  before relying on it.

## Capping noise

- **The calibration table is the cap.** Binning into 20 bands already holds the top value at the top band's
  average. A further cap at the 95th percentile costs value (H&M day 7: 1.51× → 1.37×) and is not needed; at the
  99th percentile it changes nothing.
- **Keep the table stable:** refresh it monthly from closed cohorts; require a minimum of a few hundred customers
  per band (at Villoid, about 450 new customers a month means 10 bands, not 20, and a 3-month pooling window); never
  send raw basket values above the top band.
- **Big single orders:** the 99th-percentile first order on the replica is €200 against a €42 mean. The table
  values it at the top band's average, so one large order does not swing the bidding.

## Payback (C70, the parent's C63)

| | CAC 100 / 200 NOK | CAC 400 NOK |
|---|---|---|
| H&M, online first orders | paid back by the first order | month 2 (Q1/Q2 cohorts) to 5–6 (Q3/Q4 cohorts) |
| H&M, in-store first orders | first order | month 5–8 |
| replica | first order | month 2 (Q1 cohort) to 5–6 (Q3/Q4) |
| **12-month cohorts, CAC 400 NOK:** flat bids | | month 4–6 (month-12 margin 606–657 NOK) |
| bids ∝ calibrated order value or predicted value, constant CAC | | month 1 (849–971 NOK) |
| same, with diminishing returns (CAC +4–5%) | | month 2–4 (713–787 NOK) |

Gross margin 50% of spend, before returns and shipping: with fashion return rates every payback month comes later.

## Auction dynamics: why the gain is smaller than it looks

Bidding to value raises bids exactly where competitors also bid high: the high-value audiences (full-price,
multi-item, 25–39). Cost per click and per acquisition there go up, and volume grows only slowly with spend.

- **With diminishing returns** (acquisitions of an audience grow with the square root of its spend), value-based
  bids buy 1.13–1.29× the 6-month value per krone of flat bids (H&M 1.13–1.22×, replica 1.20–1.29×), not
  1.4–1.7×; even perfect foresight gives only 1.5–1.7×. The average CAC rises 4–6% (payback table above).
- **Expect a result between the two bounds,** and measure it. Run a geo or campaign-split test (half the regions
  or campaign groups on value bids, half flat) for 6–8 weeks. Score it on 6-month value per krone of spend from
  the new customers' later purchases, not on first-order ROAS, which value bidding inflates by construction.

## What the study did not have

Actual CPC, CPA and conversion volume by channel and audience; the platforms' attribution and adjustment windows;
consent-limited tracking (cookie refusals hide conversions); returns and refunds; cross-device journeys. Each moves
the numbers above: returns lower every value, missing conversions bias the platform toward customers who accept
tracking, and real cost curves set where between 1.2× and 1.6× the gain lands.
