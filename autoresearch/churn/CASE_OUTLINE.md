# Case outline: keeping the customers worth keeping

*Section-by-section claims and the numbers behind them, for a case page written like a research paper. Every
descriptive number is full H&M (31.8M purchases, 1.4M customers, Sep 2018 – Sep 2020); every euro figure is the
Villoid replica (online only, 2% of customers, €409 per data price unit). Data: `case_data.json` (keys in
brackets), tables in `analysis_case_c92.md`, `_c93.md`, `_c94.md`; model numbers in `MODEL_CARD.md` and
`REPORT.md`; reproduce with `case_data.py c92|c93|c94` and the `BRIEF.md` commands.*

## 1. The question

**Claim:** Which customers will stop buying, which of them are worth keeping, and what does it pay to do about it,
at a retailer of Villoid's size?
- Churn = no purchase in the next 56 days, for every customer who bought in the last 180 days; scored on six
  dates (Oct 2019 – Jul 2020, four in COVID), each model seeing only the past.
- The answer is mostly not a better churn model. It is ranking by value, measuring with a holdout, and not paying
  vouchers to people who would buy anyway.

## 2. A few customers carry the business [c92.concentration, c92.purchase_days]

- **The top 10% of customers bring 46% of 12-month revenue; the top 1% 11%, top 20% 64%, top half 89%** (Gini
  0.61, 993k customers). The replica is the same shape: top 10% 47%, Gini 0.62. *Figure: Lorenz curve.*
- **A third buy once a year:** 34% of the year's customers have one purchase day and bring 8% of revenue; the 8%
  with 12+ purchase days bring 33%. Median 2 purchase days, mean 4.4. *Figure: bars, share of customers vs share
  of revenue by purchase days.*
- **In euros (replica):** mean €164 a year online, median €73; the top 10% average €778 [c92.money_replica].

## 3. How often people come back [c92.gaps, c92.return_curve, c92.churn]

- **The median gap between purchase days is 27 days** (10th–90th percentile 3–160); 54% of gaps are within a
  month, 8% longer than half a year. Gaps scale with frequency: median 91 days for 2–3 purchase days a year, 12
  for 12+.
- **The return curve after a purchase** (pre-COVID check window): within 56 days 36% of first-in-a-while buyers
  come back, 56% of occasional ones and 83% of regulars; within 182 days 56% / 81% / 97%. The main window (with
  the lockdown in its follow-up) is lower: 26% / 43% / 75% at 56 days. *Figure: three return curves.*
- **Churn falls steeply with frequency:** 86% for one purchase day in the year, 73% for 2–3, 43% for 6–11, 7% for
  24+. **And with tenure:** about 80% in the first six months after the first purchase, 62% at 6–12 months, 49%
  after a year. *Figure: churn by band, with the range over the six dates.*
- Reading: the base is mostly occasional buyers. "Churn" at 56 days is the normal state for half of them; what
  matters is who among the valuable stops.

## 4. A valuable customer against a lapsing one [c93.profiles]

Profiles at 2019-09-24 (pre-COVID, 182 days of follow-up):

| | top 10% by 12-month spend | middle (40–60th pct) | lapsed (no purchase in 182 days) |
|---|---|---|---|
| share of active / of revenue | 10% / 44% | 20% / 11% | 35% / 16% |
| purchase days a year (median) | 14 | 4 | 2 |
| items per purchase day | 6.1 | 3.7 | 3.7 |
| online share of items | 84% | 53% | 70% |
| departments bought (median) | 28 | 8 | 3 |
| discount share of items | 35% | 41% | 36% |
| first order: items / all on markdown | 10.9 / 17% | 5.0 / 25% | 3.9 / 30% |
| tenure (median days) | 352 | 288 | 157 |
| newsletter "regularly" | 44% | 40% | 31% |
| 12-month spend, replica | €1,075 | €111 | €112 |

- **Valuable customers buy often, broadly and online,** and started with big, full-price first orders (11 items,
  17% all-markdown, vs 4 items and 30% for lapsers). Age barely differs (median 31–33); department mix is the same
  (two thirds Ladieswear in every group).
- **Lapsers are mostly new:** 73% were acquired within the data, median tenure 157 days. The lapse problem is
  largely the second-purchase problem.
- **Established customers slow down before they lapse:** among customers already buying before Dec 2018, lapsers'
  last 90 days ran at 0.75× their earlier purchase rate (spend 0.70×), others at 0.92–0.94×.

## 5. Is there a warning slope? [c93.weekly_curves]

- Weekly spend over the 52 weeks before the date, lapsers against retained customers matched on 12-month spend
  decile × purchase-day band. **Yes, but late and shallow.** With the same 12-month spend, lapsers spent somewhat
  more than the retained until about 12 weeks before, then less: in the last 8 weeks they spend 0.59× their weeks
  26–9 level, matched retained customers 0.90×.
  For the top 20% by spend: 0.58× vs 0.75×. *Figure: two weekly curves (`spend_index_by_week`), the summer sale
  peak visible in both.*
- The overlap is large: 69% of lapsers made no purchase in the last 8 weeks, but so did 56% of matched retained
  customers (top 20%: 52% vs 38%). Silence is a weak alarm on its own, which is why ranking by expected lost value
  beats silence triggers (REPORT, "When to contact": €10.2k vs €5.5k of value reached per 1,000 active).
- Contrast with the early-winner case: there, the first days' sales shape a product's season clearly; here the
  shape before a lapse is a gentle fade that most stayers share.

## 6. The model, and what it is worth [MODEL_CARD.md, REPORT.md, BRIEF.md]

- PR-AUC 0.830 against 0.770 for an RFM regression, ahead on all six dates (intervals ±0.001); the levers were a
  2005 lifetime model as an input, postal-code neighbours, attributes, what people buy.
- **Rank by expected lost value:** a 5% list reaches 21% of the value at risk (P(churn) alone 3.5%, random 5%);
  replica 20.5% vs 2.6%. At Villoid's size BG/NBD × spend gives the same list.
- **Money (replica):** per 1,000 contacts a message earns +€3.7k at a 10% win-back; a €5 voucher breaks even at a
  6.0% win-back on the value list, never on a whole segment (break-even 23–41%). A wave is 544 contacts; 1,118 per
  arm detect a 10% win-back.
- Drift: a model left unrefitted for 40 weeks loses 0.002 PR-AUC; a lockdown costs 2–3× that.

## 7. Whose signal is it? [c94]

- **The club flag marks a large gap:** members return within 56 days 41% of the time, the 3.5% in PRE-CREATE
  11% (25% at the same purchase frequency). The gap does not grow toward the Sep-2020 snapshot of the flags
  (+30.5 points in Oct 2019, +28.1 in Jul 2020), so it is not just a record of later lapses. The 466 LEFT CLUB
  buyers are another matter: 75% last bought before March 2020 (ACTIVE 40%), their status probably follows their
  lapse.
- **Newsletter subscribers return more, partly because they buy more anyway:** 45.9% vs 36.3% raw, 42.1% vs
  38.5% at the same purchase frequency, +3 to +4 points within every band. Part is intent (they opted in), part
  is H&M's emails reaching them; nothing in the data separates the two.
- **Promotion weeks lift returns a little:** the weekly return rate is 1.10× higher in the most discounted
  quarter of weeks (correlation +0.35, pre-COVID); C71 found 1.15–1.19× on the value list. Sales coincide with
  season ends, so season and promotion cannot be told apart.
- **How much the model leans on H&M's own actions:** about 10% of its split gain is in features H&M at least
  partly shapes: club and newsletter flags 2.5%, assortment mix 2.6%, products' past buyers 2.1%, market state
  1.1%, discount share 0.9%, last year's season 0.9%. The flags were worth +0.0018 PR-AUC (C5). The rest (85%) is
  recency, frequency, spend and the lifetime model.
- **What this means:** where H&M already emails subscribers, the model learns that subscribers return. Some of
  that is the email, so a model-driven campaign partly re-targets an effect H&M already pays for. Only a
  randomised holdout on every wave, a log of who was mailed when, and point-in-time CRM flags can separate intent
  from treatment. Until then, read the flags' share as an upper bound on intent.

## 8. Limits

- Loyal customers who simply stop are nearly invisible (PR-AUC 0.24–0.35 within the segment).
- The churn level moves with the market (3.3 points off on average, 6.5 at the reopening); take it from the plan.
- Mostly-in-store customers hold 22% of the value at risk but get 4% of the value list.
- H&M is not Villoid; returns, margins and contact costs are not in the data; win-back rates are assumptions until
  the holdout measures them.

## 9. What to do

1. Weekly value-ranked waves with a randomised holdout; messages to the list, vouchers only to its top after the
   holdout shows they pay.
2. A second-purchase programme in weeks 2–6 for new customers (most lapsers are new).
3. Watch established customers whose last 90 days run below three quarters of their usual rate: the clearest
   warning slope in the data.
4. Log every contact (who, when, what) and keep CRM flags point-in-time, so the next model can tell intent from
   H&M's own marketing.
