# Churn, customer value and acquisition: what an overnight research loop found

*H&M public purchase log (31M purchases, 1.4M customers, Sep 2018 – Sep 2020) as a stand-in for a multi-brand
fashion retailer. Task: at a date T, for every customer who bought in the last 180 days, predict whether they buy
again in the next 56 days ("churn" if not) and how much they spend. Scored on six rolling dates from Oct 2019 to
Jul 2020, including the COVID lockdowns; every model only sees data from before its date.*

## Result

| | churn PR-AUC | ROC-AUC | churn rate in top 10% ÷ average | lost value reached by contacting 10% of the valuable segment |
|---|---|---|---|---|
| "hasn't bought for a while" (recency rule) | 0.725 | 0.656 | 1.32× | 16% |
| RFM logistic regression (standard practice) | 0.770 | 0.736 | 1.34× | 16% |
| gradient-boosted trees on basic RFM (start) | 0.810 | 0.755 | 1.51× | 17% |
| **final model + value-aware targeting** | **0.830** | **0.775** | **1.54×** | **25%** |

**Robustness.** Final model, two seeds: 0.82967, 0.82944. Each of the last four steps was confirmed on a second
seed; an earlier version scored 0.82663 / 0.82654 / 0.82671 on three (sd 0.00008). Bootstrap 95% intervals per
date are about ±0.0011. The model's lead over RFM is +0.049 to +0.092 per date, each with a paired interval of
about ±0.001. It holds up in COVID: pre-COVID (2 dates) 0.828 vs RFM 0.777; COVID (4 dates) 0.830 vs RFM 0.767. At
the June 2020 reopening RFM fell to 0.717 while the model stayed at 0.810.

## What moved the needle (in order of size)

1. **A classic customer-lifetime model as an input (+0.007).** BG/NBD, a 4-parameter "purchase rate + dropout"
   model from 2005, fitted in 2 s with no labels, beats RFM regression on its own (0.803).
2. **Neighbours (+0.003).** The historical churn rate of the customers at the same (very granular) postal code:
   households and buildings shop, and leave, together. Its second half came from computing the rate the way it
   is used, over everyone and only from outcomes known at the date, instead of on the training sample.
3. **Customer attributes (+0.003).** Age and newsletter/club flags. CRM and email engagement would be stronger.
4. **What people buy (+0.002).** Customers whose favourite department is fading from the assortment, and
   bargain hunters, churn more.
5. **Same season last year (+0.001).** Whether the customer bought in this window a year ago.
6. **Dropout boosting (+0.0009).** DART, a boosting variant that randomly drops trees while training, so later trees
   do not just patch earlier ones. The only model-side change that helped; bigger models and stacking did not.
7. **The market's state at the date (+0.0008).** The online share of recent sales and sales vs a year earlier, the
   same for every customer. The model can read customer signals differently in a lockdown; at the June 2020
   reopening it gained +0.003.
8. **What other buyers of the same products did (+0.0006).** For every product and article, how much more often
   than average its past buyers churned, using only outcomes known at the date. Up on all 6 dates and on a second
   seed. A product's buyers say more than its department does (department-level: no gain).

What did **not** help (each below the +0.0005 bar on the full data): image-based taste (CLIP embeddings of what
they bought, drift of recent taste, fit with new arrivals: +0.0002), purchase-sequence features (gap trends,
markdown-only last baskets: 0), stacking the trees with a survival model and BG/NBD (+0.0003), promotion-day
acquisition, weighting recent training dates more (−0.0015), survival modelling alone, separate models for new vs
loyal customers (−0.003), neighbourhood activity now, recency per channel, a neural network as a second model,
more data, older training dates, bigger models, tuning.
At about 0.83, purchase data alone runs out of signal; new signal must come from new data (returns, browsing,
email, service contacts).

## The biggest lever is not the model: it is whom you contact

- Contact the 10% **most likely to churn** and you reach mostly one-time, low-spend buyers: 92% of them do churn,
  but they hold only **7%** of the value at risk (random contact: 10%).
- Rank by **expected lost value = P(churn) × recent spend** instead and the same 10% holds **33%** (5×). It costs
  nothing: it re-ranks the same predictions. **`target_customers.py <date> <budget>`** writes that list with
  P(churn), predicted spend, expected lost value and three reasons per customer; a 5% list covers 21% of the
  spend at risk (random 5%, recency 3–4%, P(churn) alone 3%).
- **What a list is worth** (per 1,000 contacts, top-5% list, 56 days, 50% margin, basket assumed at €40; net
  contribution at win-back rates of 5% / 10% / 20% of the contacted would-be churners):

  | list | value at risk reached | message, no incentive | €5 voucher | break-even win-back with €5 voucher |
  |---|---|---|---|---|
  | expected lost value | €64k | +€1.6k / +€3.2k / +€6.4k | −€0.8k / +€0.7k / +€3.6k | 7.7% (6 months: 4.4%) |
  | P(churn) only | €11k | +€0.3k / +€0.5k / +€1.1k | −€0.2k / −€0.2k / −€0.1k | 37% |
  | random | €15k | +€0.4k / +€0.8k / +€1.5k | −€1.8k / −€1.5k / −€1.0k | 42% |

  The cost of an incentive is the 45% of the list who would have bought anyway and redeem it; a 10%-off voucher on
  these heavy spenders needs a 24% win-back to pay. So: send messages to the value-ranked list, and run a
  **randomised holdout** before spending on incentives, to measure the real win-back (uplift). About 5,200
  customers per arm detect a 5% win-back on the churn rate (1,300 for 10%; two-sided 5%, 80% power). Measuring it
  on spend needs 5× more, because spend is so spread out.

## Six months ahead (customer lifetime value)

- A second harness (`horizon6m.py`) predicts no purchase in 182 days and 6-month spend (4 dates, Oct 2019 – Mar
  2020). Churn PR-AUC: model 0.685, BG/NBD 0.634, RFM 0.566, recency 0.503. 6-month spend: rank correlation 0.60 vs
  0.54 for BG/NBD × Gamma-Gamma, but the share of actual spend in the predicted top 10% is almost the same (37.7% vs
  37.3%): for finding the top future spenders the 2005 model is nearly as good.
- A 5% list by expected lost value covers **23% of the 6-month value at risk** (random 5%, P(churn) only 7%).
- **The 56-day model ranks 6-month churn better** than a model trained on 6-month labels (0.696 vs 0.684):
  6-month labels force training on data at least 6 months old, and the neighbour and product statistics need
  outcomes that have ended. Use the 56-day model's ranking; keep the 6-month model for the money level.

## Value-based ad bidding: what is a new customer worth? (`newcust.py`)

At a new customer's first purchase, predict 6- and 12-month spend from the first basket, age, postal-code
neighbours and household, how earlier buyers of the same products came back, and the acquisition day; trained
only on earlier cohorts whose outcome had ended.

| | 6 months | 12 months |
|---|---|---|
| share of the value that is the first order | 53% | 37% |
| rank correlation with actual value: model / first-order spend | 0.71 / 0.69 | 0.57 / 0.55 |
| value bought per krone vs flat bidding, bids ∝ predicted value: model / first-order value / perfect foresight | 1.58× / 1.50× / 3.0× | 1.45× / 1.42× / 3.0× |
| value per acquisition when bidding only for the predicted top 20% | 2.1× | 1.9× |

- **For a retailer that spends heavily on performance marketing:** the big step is bidding on value at all. Report
  the order value as the conversion value (value-based / ROAS bidding) and every krone buys about 1.5× the 6-month
  value of flat cost-per-acquisition bidding. A predicted-lifetime-value model on top adds only 2–5% more,
  because at the first order purchase data predicts the *repeat* value poorly (rank correlation 0.24 vs 0.14 for
  the order value; its strongest signals are other active customers in the household and whether earlier buyers
  of the same products came back).
- What is known at the first order is better used as bid modifiers. Repeat value is 1.5× the average after a big
  first basket (5+ items or top-quarter spend), 1.2× at age 25–39, 0.8× when every item was on markdown, and 0.8× for
  customers acquired on peak sale days (5% of new customers). Lower bids on sale-day and clearance-led campaigns;
  raise them for full-price, multi-item first orders.
- These figures assume the same cost per acquisition in every audience. With diminishing returns (acquisitions
  of an audience grow with the square root of its spend) value-based bids buy 1.13–1.18× the value per krone of
  flat bids, and even perfect foresight only 1.5×. Expect a gain between those bounds, and validate it with a geo
  or holdout test before moving budget.

## Acquisition payback (`payback.py`)

Cumulative gross margin per new customer by month since the first order, and the month it covers the acquisition
cost (CAC). **Scale assumption:** H&M's prices are rescaled in the data; we take 1 data unit = 4,700 NOK, which
makes the mean basket ~460 NOK (= the €40 used in the retention tables) and the mean item ~130 NOK. Gross margin
50% of spend, before returns and shipping: with fashion e-commerce return rates the real margin is lower and every
payback month later.

| acquired, first order | margin month 1 | month 3 | month 6 | month 12 | payback at CAC 100 / 200 / 400 NOK |
|---|---|---|---|---|---|
| 2019 Q1, online | 346 | 467 | 652 | 940 | month 1 / 1 / 2 |
| 2019 Q1, in store | 215 | 306 | 446 | 661 | 1 / 1 / 5 |
| 2019 Q2, online | 370 | 457 | 568 | 776 | 1 / 1 / 2 |
| 2019 Q3, online | 304 | 369 | 453 | 646 | 1 / 1 / 5 |
| 2019 Q4, online | 283 | 338 | 426 | (8 months of data) | 1 / 1 / 6 |
| Villoid replica, 2019 Q1 / Q3 | 352 / 297 | 472 / 362 | 650 / 428 | 930 / 613 | 1 / 1 / 2 and 5 |

- The first order alone pays a 100–200 NOK acquisition cost. At 400 NOK, payback takes 2–6 months for online
  customers and 5–8 for store customers; customers acquired in the second half of the year (autumn, Christmas)
  are worth less and pay back later.
- Value-based bids shorten payback (12-month cohorts, CAC 400): flat bids pay back in month 4–6; bids in proportion
  to the order value (ROAS) or to the predicted value in month 1 at constant cost per acquisition (month-12 margin
  849 / 856 vs 606 NOK); month 2–4 with diminishing returns, where the average cost per acquisition rises ~5%.

## Promotion-responsive customers and vouchers (`promo.py`)

Discount = price below 95% of the article's median price in the 8 weeks before. On the value-ranked list, by tercile
of the share of items a customer bought at a discount in the past year (2% / 17% / 50%):

- Win-back within 56 days: 36% / 52% / 49%. **The churn model already predicts this** (37% / 52% / 49%):
  responsiveness adds no information about who returns.
- Sale weeks lift everyone's return about equally: the weekly return rate is 1.15× / 1.15× / 1.19× higher in
  discount-heavy weeks for the three terciles. Responsive customers do not return *because* of sales much more than
  others.
- When they return, responsive customers buy on discount anyway (43% of the first basket vs 21% for full-price
  buyers), so a voucher sent to them mostly subsidises what they would buy. Time win-back messages to sales (helps
  everyone, costs nothing), and test vouchers by tercile in the holdout before targeting them. The replica shows the
  same (win-back 34% / 47% / 43%, predicted 32% / 45% / 43%).

## Budgets: getting the churn level right (`level.py`)

- The model's window-level churn rate misses by 3.3 points on average (up to 6.5 at the June 2020 reopening). With
  the right level, the error in the expected lost value (the retention budget) drops from 7.6% to 1.7% (ECE 0.033 →
  0.010): within a window the probabilities are already well calibrated.
- Purchase history cannot forecast the level: persistence misses by 3.1 points and a ridge forecast on recent
  weekly activity by 3.8; it fails at the COVID onset (−8 points), which no history shows. Take the level from the
  commercial plan or trading forecast and shift the probabilities to it (one logit shift; the ranking is
  unchanged). Each point of level error costs about 2.3% of the budget estimate.
- For money, use the **Tweedie** value model (total within −19% to +22% per window; its top 10% holds 36–41% of
  actual spend) and the L2 model on log spend for ranking (Spearman 0.48).

## When to contact (`timing.py`)

Same number of contacts per 56 days (a third of the active base), value at risk reached per 1,000 active
customers (no purchase in the 56 days after the contact; €40 basket):

| policy | at risk | value at risk reached |
|---|---|---|
| calendar wave, ranked by expected lost value (churn model) | 54% | €10.2k |
| calendar wave, ranked by a simple hazard model | 53% | €10.0k |
| personal trigger: when P(lapse) × spend first passes a threshold | 40% | €9.0k |
| fixed trigger: 56 days of silence | 62% | €5.5k |
| personal trigger: when P(lapse) first passes a threshold | 67% | €4.6k |

- A fixed silence day is precise but reaches half the value. Value per contact peaks when contacting at 21–42
  days of silence (€17) and falls to €11 at 168 days: big spenders do not stay silent that long.
- Timing each customer individually does not beat a value-ranked wave; the ranking by value does the work. Run
  regular waves (e.g. weekly) to the top customers by expected lost value, with a contact cap. Use silence
  triggers for lifecycle messages. Whether an earlier contact *wins back* more is an uplift question: test contact
  days in the holdout.

## What to put in the win-back message (`winback.py`)

72,000 customers on the value-ranked 5% list who did come back within 56 days (six dates). What their first return
basket held, and how well 12 articles chosen on the day of the list would have matched it:

- They mostly buy *new things in their usual area*: 65% of the items are in their main index group (ladies, men,
  kids…), but only 13% in their top-2 departments and 24% in their top-2 product types. 35% are new arrivals, and
  half of those launched after the list was drawn, so no email could have shown them. Only 5% repeat an article
  they bought before, and 5% are the same product in another colour.
- Best of the simple rankers (MAP@12, first return basket): **their own past articles 0.0095** (a hit in 7.7% of
  baskets), mixes of own articles and own-department best sellers 0.0087–0.0089, own-department best sellers 0.0048,
  global best sellers 0.0037, new arrivals in their departments and colours 0.0030, new arrivals by image
  similarity 0.0018.
- So: lead with a few of their own favourites, add a "new in" block for their main index group, and treat the email
  as a reminder, not a prediction (even the best list hits the basket only 1 time in 13).

## Launch audiences: who buys a new product in its first two weeks? (`launch.py`)

For 1,200 launches (an article's first sale day; 200 per 28-day window, six windows), the customers active before
the window were ranked by how likely they were to buy it in its first 14 days, from data before the window only.

| ranker | H&M: share of the launch's buyers in the top 1,000 / 5,000 | Villoid replica: in the top 100 / 500 |
|---|---|---|
| the department's most frequent buyers | 4.7% / 12.0% | **13.9% / 30.2%** |
| learned re-ranker (department, product type, colour, price band, image taste, recency, value) | **4.8% / 13.6%** | 7.1% / 25.0% |
| product-type buyers | 3.2% / 9.0% | 9.8% / 25.1% |
| image taste (CLIP similarity) | 1.0% / 3.7% | 4.3% / 14.9% |
| random | 0.14% / 0.7% | 0.9% / 4.6% |

- Launches are bought by few people early (30 of 717k active customers at H&M, 1.7 of 11k on the replica), so
  even a list 34× better than random reaches only 1–2 buyers per 1,000 emails. The department's frequent buyers
  are the audience; a learned model adds a little at H&M scale (+1.6 points in the top 5,000) and loses on the
  replica, where 200 launches give it too few buyers to learn from. Image taste alone is weak.
- **A launch email does not pay on its own.** If it lifted the audience's purchase probability by 20%, an email to
  the top 5,000 would add 0.8 early buyers per launch at H&M (2.7% of its buyers) and 0.08 on the replica (top
  500). It adds 0.2 / 0.05 units in the first three days, against a median of 3 / 1, which leaves the noise of
  the early-winner signal unchanged (1/√n: 0.58 → 0.58 and 1.00 → 1.00). Send "new in your department" digests
  that bundle many launches, not one email per launch, and do not count on them to sharpen the early reading.

## Who Villoid's customers are likely to be (`segments.py`, replica: online only, 2% of customers)

Six rule-based segments of the active base (means over six dates; money at the fixed scale of the payback
section):

| segment | customers | revenue (180 days) | value at risk | churn in 56 days | spend per customer, 180 days | bought on discount |
|---|---|---|---|---|---|---|
| new: first purchase in the last 90 days | 17% | 7% | 12% | 84% | €54 | 23% |
| one-off: one purchase day in the year | 17% | 6% | 12% | 88% | €45 | 22% |
| loyal, full price: 6+ purchase days a year | 15% | 38% | 22% | 37% | €305 | 14% |
| loyal, deal-seeking: 6+ days, 30%+ on discount | 8% | 15% | 8% | 35% | €227 | 44% |
| occasional, lapsing: 2–5 days, none in 60 days | 24% | 16% | 23% | 73% | €81 | 22% |
| occasional, active: 2–5 days, one in 60 days | 19% | 17% | 23% | 66% | €109 | 22% |

- **A quarter of the customers carry half the business:** the two loyal segments (23%) bring 53% of revenue and
  churn only 35–37% per 56 days. Keep them with service and newness, not vouchers. The full-price loyalists hold
  more value at risk (22%) than any single other segment.
- **The occasional middle is where retention money goes:** 43% of customers and 46% of the value at risk, with
  churn of 66–73%. This is the value-ranked list's main hunting ground.
- **New and one-off customers** are a third of the base but 13% of revenue. Their 84–88% churn is the
  second-purchase problem (nudge in weeks 2–6). The churn model's average for each segment matches the actual rate
  within 2 points, so the segments can be read off the model's scores.
- Children's wear is 1–3% of items in every segment: the online sample holds no "family" segment.

### Segment playbook (`playbook.py`, replica; per 1,000 customers of the segment, all contacted)

Assumed win-back: 5% / 10% for a message, 10% / 20% for a €5 voucher (twice a message's), which everyone who buys
redeems. Holdout = customers per arm to detect a 10% win-back on the churn rate; waves at the segment's size.

| segment | action | message, 5% / 10% | €5 voucher, 10% / 20% (break-even) | how to test |
|---|---|---|---|---|
| new | second-purchase nudge in weeks 2–6; no voucher | +€331 / +€663 | −€543 / −€302 (33%) | 350 per arm: under 1 wave |
| one-off | reactivation: new arrivals in their index group | +€301 / +€602 | −€454 / −€291 (38%) | 280 per arm: under 1 wave |
| loyal, full price | newness digest, early access; never a voucher | +€669 / +€1,338 | −€2,004 / −€850 (27%) | 2,600 per arm: 3 waves |
| loyal, deal-seeking | messages timed to sales; no voucher (44% bought on discount already) | +€483 / +€965 | −€2,462 / −€1,672 (41%) | 2,850 per arm: 6–7 waves |
| occasional, lapsing | first in line for win-back messages; vouchers only for its value-ranked top | +€445 / +€891 | −€806 / −€283 (25%) | 610 per arm: under 1 wave |
| occasional, active | regular newness messages | +€536 / +€1,071 | −€960 / −€219 (23%) | 840 per arm: under 1 wave |

- A message pays in every segment; a voucher sent to a whole segment never does, because the customers who would
  buy anyway redeem it. Vouchers pay only on the value-ranked list (break-even 6% at Villoid scale), so give them
  to the top of the list, not to a segment. The loyal full-price segment is worth the most per message (€73 of
  value at risk per churner) but needs three waves to test.

## Department demand forecast for open-to-buy (`deptfc.py`)

Weekly units per department, forecast 1–12 weeks ahead from nine rolling origins (Nov 2019 – Jun 2020), each using
only the weeks before it. WAPE (sum of absolute errors ÷ actual units):

| method | H&M: 1–4 weeks / 5–12 weeks ahead | Villoid replica: 1–4 / 5–12 weeks |
|---|---|---|
| seasonal naive (same weeks last year × recent trend) | 44% / 58% | 53% / 59% |
| exponential smoothing | 31% / 43% | 43% / 54% |
| mean of the last 4 weeks | 31% / 42% | 44% / 55% |
| **global LightGBM across departments** (lags, last year, season, active customers, recent launches) | **31% / 34%** | **41% / 46%** |

- One model across all departments matches smoothing for the next month and is clearly better beyond it (−9 / −8
  points at 5–12 weeks), which is the horizon open-to-buy is set on. Seasonal naive is worst: one prior year, a
  COVID year at that, and department trends are noisy.
- For the budget split the error that matters is the departments' *shares* of the next 12 weeks. The model puts
  10.1% of the budget in the wrong department at H&M (last year's shares 11.3%, seasonal naive 19.8%) and 12.8% on
  the replica (last year's shares 14.2%). That feeds the early-winner loop's department split (+3.2 points of
  gross margin at Villoid size).
- At Villoid's 14 units per department and week, counting noise alone sets a floor of about 21% WAPE; the
  replica's 41% for the next month is about twice that floor.

## Prices and markdowns (`elasticity.py`, `markdown_sim.py`, `pricetest.py`)

**How much does a markdown move demand?** H&M online sales: 22,448 articles' first price cut of 10% or more
(median 22%), units in the two weeks before against the two weeks after, relative to uncut articles of the same
department. The week of the cut is left out: a cut can only be seen in a week with a sale, so counting that week
puts at least one unit in every "after" and inflated a first estimate to −1.9.

- **Pooled elasticity −1.36** (90% interval −1.39 to −1.32): a 30% cut sells about 60% more units. The plausible
  range is −0.9 to −1.4: −1.27 with heavier smoothing, −0.86 on articles with 5+ units before the cut, −1.19 with
  the notebook's log(1 + units), whose −1.06 sits in the range. At one or two units a week log(1 + units) shrinks
  proportional changes (1 → 2 units counts as +0.41 instead of +0.69), which pulls estimates toward zero.
- **Depth matters more than department.** Cuts of 10–20% show no lift at all (+0.10, interval −0.10 to +0.29);
  20–35% −0.72; 35–50% −2.06; over 50% −1.29 (clearance of articles already past their peak). A shallow cut only
  discounts units that would have sold anyway.
- **Departments** (258 with 5+ events, shrunk toward the pooled value; spread between departments 0.65): 89 elastic
  (beyond −1.5; 23 with the whole 90% interval there) and 76 inelastic (above −1; 16 sure). Elastic: knitwear for
  men, women and children (−2.3 to −3.5), men's denim trousers −2.5, blouses −2.3, children's woven and jersey
  −2.3. Inelastic, where a cut lowers revenue: swimwear −0.35 (711 events, the tightest estimate), lingerie and
  underwear (−0.3 to +0.4), bags and hair accessories (about −0.3).
- **Price:** dearer articles respond more, from −1.21 in the cheapest quarter to −1.50 in the dearest.
- **The replica is too thin to estimate any of this.** It has 8,195 cuts, but the median article sold no units
  online in the two weeks before its cut. The pooled value moves from −1.55 to −1.32 with the smoothing and to
  +1.99 on the few articles with 5+ units, and the department values are mostly the prior. Villoid should borrow
  these H&M values (about −1.4 pooled, the depth pattern, the department ranking) until it has test data.

**Does a targeted markdown pay where a blanket one doesn't?** Season P&L for 18,857 H&M launches (Jan–Jul 2020)
under the early-winner loop's assumptions: price 1, cost 0.40, leftovers to the outlet at 0.20 after week 8, equal
stock per article within a department. Losers are the bottom 20% of their department, flagged from the first two
days of sales (precision 0.33; naive first-two-days ranking 0.29). Without markdowns the season makes 54.4% of
the best possible gross margin. Change in points, each department's own elasticity, the lift lasting while the
cut does:

| markdown the flagged losers | 20% off | 30% off | 40% off |
|---|---|---|---|
| in every department, from day 7 | −1.6 | −2.6 | −3.8 |
| in every department, from day 28 | −0.6 | −1.0 | −1.5 |
| elastic departments only (beyond −1.5), from day 7 | −0.1 | −0.2 | −0.5 |
| elastic departments only, from day 28 | 0.0 | 0.0 | −0.1 |
| elastic only, day 28, with the depth pattern | −0.3 | −0.2 | **+0.3** |
| *perfect loser flags*, elastic only, day 7, with the depth pattern | −0.2 | −0.1 | +0.9 |

- A blanket markdown loses 0.6–4 points. Two thirds of the flagged losers are not true bottom-20% articles, and
  outside the elastic departments a cut mostly discounts units that would have sold at full price.
- Restricting cuts to the elastic departments (36% of launches) removes the loss but gains nothing: break-even
  with realistic flags.
- The one gain is a deep (40%) cut from week 4 in elastic departments: +0.3 points once shallow cuts are allowed to
  do nothing and deep ones more. Even perfect flags give at most +1.0. Early cuts lose more if the lift fades
  after four weeks (−0.3 / −0.5 / −0.8 from day 7).
- Markdowns are a small lever next to buying: the early-winner loop's reorder from the early signal was worth +3.0
  to +3.7 points in a realistic season. **Policy:** no blanket markdowns and no 10–20% cuts; in elastic departments
  one 40% cut on flagged losers from week 4; inelastic departments (swimwear, lingerie, accessories) go straight to
  the outlet.

**How big must a price test be at Villoid's size?** Randomise half of a department's live articles to a markdown
and keep half at full price, then compare both arms with their own weeks before the test (difference in
differences). Comparing the arms alone never works: articles differ too much (spread about 1× the mean). Goal:
the department's elasticity within ±0.3 (90%), assuming −1.4.

| department, by weekly units (online) | live articles a week | units per article and week | weeks at 30% off | weeks at 40% off |
|---|---|---|---|---|
| Villoid replica, median | 25 | 0.28 | over 2 years | over 2 years |
| Villoid replica, 75th percentile | 59 | 0.42 | 71 | 34 |
| Villoid replica, largest | 479 | 0.78 | 9 | 4 |
| H&M online, median | 188 | 0.70 | 25 | 12 |
| H&M online, largest | 934 | 19.2 | 3 | 2 |

- Only Villoid's largest department can be tested on its own within a season; 5% of its departments get there
  within 26 weeks, none within 8. A simulation at the H&M median department gives ±0.32 after 25 weeks, so add
  about 15% to these figures.
- Rule of thumb: weeks ≈ 800 × φ ÷ the group's weekly units at 40% off (1,700 × φ at 30% off), with φ, the
  week-to-week overdispersion, 1.0–1.8 on the replica. A group selling about 150 units a week online, roughly ten
  average Villoid departments, gets there in 8 weeks at 40% off. So test pooled groups (knitwear, denim, lingerie
  and basics) at 40% rather than single departments at 30%, and start from the H&M values above.
- ±0.3 is about what the decision needs, so a looser goal saves little. Telling a −1.4 department from an
  inelastic one (−1) with 80% power at a one-sided 10% level needs a standard error of 0.19; ±0.3 at 90% is 0.18.

## Baskets and cross-sell (`basket.py`, `crosssell.py`, `newin.py`)

A basket is one customer's purchases on one day.

**What a basket looks like.**

| | H&M, all channels | Villoid replica (online) |
|---|---|---|
| baskets | 9.08M (60% online) | 111k |
| lines / distinct articles per basket, mean | 3.50 / 3.15 | 4.01 / 3.51 |
| basket value, mean / median | €39.8 / €24.9 (online €50.1, store €24.4) | €49.0 / €31.2 |
| baskets with 2+ distinct articles, and their share of value | 67%, 87% of value | 70%, 89% of value |
| single-line baskets, and their share of value | 30%, 10% | 25%, 8% |
| baskets of 6+ lines, and their share of value | 17%, 45% | 22%, 51% |

- 85% of multi-article baskets span two or more departments. The strongest affinities are outfits and sets: men's
  blazer + trousers (lift 250–460), men's sport bottoms + sport woven (285), baby knitwear or jersey + woven
  (190–250).
  The most common pairs are women's basics (Divided basics + jersey basics, 1.6% of all baskets, lift 2.1), sports
  bras + sport bottoms (lift 11) and casual + expressive lingerie (lift 4.9).
- Product groups carry no affinity: upper- and lower-body garments share 23% of baskets at lift 1.0. Tops and
  bottoms meet because baskets are big; the pull is between specific departments.
- **The first item:** cheap first items open bigger baskets (cheapest quarter 75% multi-article, 3.45 articles;
  dearest quarter 59%, 2.82), as do swimwear, underwear and children's jersey basics (74–86%). Outerwear and
  jackets come alone (38% multi-article, 2.0 articles, though €57 a basket). Predicting a multi-article basket in
  2020 from the first item gives ROC-AUC 0.68 (replica 0.65), from the customer's past baskets 0.65 (0.67), from
  both 0.73 (0.73).

**Complete the look.** Given the first item of an online basket, rank add-on candidates. Signals: co-purchase counts
over the year before, CLIP image similarity among other product types, popularity, and a LightGBM ranker that
blends them. Four 14-day test windows (Dec 2019 – Aug 2020), every signal frozen at the window's start, the ranker
trained on earlier windows. Hit = the true second item in the top 5 (top 10); complete-the-look = only items of
another product type than the first, any of them counts.

| method | H&M online: second item, top 5 / 10 | H&M: complete-the-look, top 5 | replica: second item, top 5 / 10 | replica: complete-the-look, top 5 |
|---|---|---|---|---|
| department best sellers (baseline) | 3.9% / 6.1% | 4.7% | 2.7% / 4.6% | 3.5% |
| co-purchase count | 11.5% / 14.2% | 13.1% | 7.3% / 9.0% | 9.8% |
| CLIP: other type, similar look | 0.8% / 1.2% | 2.3% | 1.2% / 1.8% | 3.3% |
| **blend (LightGBM ranker)** | **13.0% / 16.0%** | **14.4%** | **9.6% / 11.3%** | **11.8%** |

(40,000 H&M and 5,524 replica test baskets; standard error of a 10% rate ±0.15 and ±0.4 points.)

- Co-purchase does almost all the work: three times department best sellers on H&M, 2.7 times on the replica.
- CLIP's "similar look, other type" is weak alone: people do not buy look-alikes of another type together. Inside
  the blend it adds a small but real +0.26 points on H&M (95% interval +0.14 to +0.38) and +0.5 to +0.7 points
  on the replica, where 62% of first items have fewer than 10 baskets of history (H&M 11%). For those cold items
  the blend still finds the second item 7.4% of the time (best sellers 2.3%).
- **Upside.** Assume the slot (five items of another type, about €11 each) is seen once per online order, and
  count every conversion as extra (an upper bound). At 2% conversion it adds €0.22 per order (0.5% of the €47
  order). That is €12k of revenue and €6k of gross margin a year at Villoid's 56k online orders; at 5%, €30k and
  €15k. If conversion follows how often the slot holds something the customer buys, a best-seller slot converts
  at 0.3× the blend's rate, so most of the upside comes from the ranking.
- **Measuring it.** +0.5% of order value cannot be measured at Villoid: an A/B test on order value needs 0.9M
  orders per arm, 32 years. Measure the slot's add-to-cart rate instead: blend against best sellers needs about
  1,000 slot views per arm.

**New arrivals in baskets** (launch = first 4 weeks on sale; established best seller = 8+ weeks on sale and top 5%
by units over the 4 weeks before):

- Launches are 19% of the articles bought at H&M (36% on the replica, whose online customers lean to new-in).
  Baskets with a launch are bigger: 83% multi-article vs 60% (€62 vs €28; replica 83% vs 55%).
- Launches are bought with launches. At the same basket size, 20–24% of the other articles are launches too (base
  19%). In baskets of up to 10 articles, the non-launch articles next to a launch are slightly less often best
  sellers: 32–33% against 35–37% in baskets without a launch (replica 12–15% vs 16–17%).
- In its first week, 44% of a launch's baskets also hold an established best seller (replica 27%). At the same
  first-week units, launches in the top third by that share sell 4% more in weeks 2–8 than the bottom third
  (replica 8%). A regression holding volume, multi-article share, basket size and online share agrees (+0.19 log
  units per unit of share, s.e. 0.02). This is a correlation: it does not show that placing a launch beside a best
  seller lifts it.
- Basket context of the first two days adds nothing to the early-winner model: Spearman 0.3238 → 0.3239,
  department top 10% caught 0.239 → 0.239 (replica 0.174 → 0.176 and 0.160 → 0.160). What baskets say about a
  launch is already in its sales and attributes.

## At Villoid's scale (online only, 2% of the customers: `replica.py`, `analysis_villoid.md`)

- 10–12k customers in the base per date. The model still beats RFM on every date: PR-AUC 0.852 vs 0.814, +0.037
  (H&M scale +0.060), each date's interval above 0. BG/NBD alone gets 0.837: at small scale the classic model
  carries most of the gain, and the neighbour and co-buyer statistics add nothing (−0.0002 without them).
- Whom to contact transfers fully, and here the model barely matters: a 5% list by expected lost value reaches
  20.5% of the value at risk with the model, 20.5% with BG/NBD and 19.9% with an RFM regression (random 4.7%,
  P(churn) alone 2.6%).
- New customers (~450 per month): the order value predicts 6-month value better than a learned model (Spearman
  0.77 vs 0.75; there are too few customers to learn the repeat part). Value-based bidding still pays: 1.6× the
  value per krone of flat bidding at constant cost, 1.2× with diminishing returns, all of it from reporting the
  order value.
- **What a list is worth at this size** (top 5% = 544 contacts per wave; prices at the fixed scale of the payback
  section, mean basket €49; per 1,000 contacts, 56 days, 50% margin):

  | list | value at risk reached | message, no incentive | €5 voucher | break-even win-back with €5 voucher |
  |---|---|---|---|---|
  | expected lost value | €75k | +€1.9k / +€3.7k / +€7.5k | −€0.3k / +€1.4k / +€4.8k | 6.0% |
  | P(churn) only | €9k | +€0.2k / +€0.5k / +€0.9k | −€0.4k / −€0.3k / −€0.3k | never |
  | random | €19k | +€0.5k / +€0.9k / +€1.9k | −€1.3k / −€1.0k / −€0.4k | 27% |

  A wave is worth about €2k of contribution at a 10% win-back (544 × €3.7k / 1,000). The real limit is
  measurement: detecting a 5% win-back needs ~4,450 customers per arm, about 16 waves; within a wave or two only a
  15–20% win-back is measurable (280 per arm at 20%).
- Win-back content (1,344 returners): the customer's own past articles are again the best 12 to show (MAP@12
  0.0086, a hit in 9% of first return baskets), ahead of department best sellers (0.0049) and new arrivals.
- Prices: too few units per article to estimate markdown response from Villoid's own history (median 0 units in
  the two weeks before a cut). Borrow the H&M values and test pooled groups of about ten departments at 40% off.
- Cross-sell: co-purchase counts from Villoid's own baskets already put the true second item in the top 5 for 9.6%
  of orders, against 2.7% for department best sellers. CLIP helps a little more here because most items are
  cold. A complete-the-look slot is worth €6–15k of gross margin a year; test it on its add-to-cart rate.
- For a retailer of this size: BG/NBD or RFM × trailing spend for the retention list, the order value for
  bidding, own favourites in the win-back email, and the gradient-boosted model only where its better calibration
  and ranking matter (budgets).

## Drift and retraining (`drift.py`, `analysis_drift.md`)

Each date's model was scored at every later date without refitting (15 pairs, 8 to 40 weeks old), with features
recomputed at the scoring date. Not refitting costs about 0.002 PR-AUC (−0.0015 to −0.0022 at every age) and 0.1
point of the 5% list's reach, and the cost does not grow over 40 weeks. The drifting parts (BG/NBD fits,
neighbours' and products' churn rates, the market state) are refreshed in the features at every scoring. The
exception is a shock: every model fitted before the April 2020 lockdown lost 0.0035–0.0057 there, while at the
June reopening the February and April models matched the refit. Refitting does not fix the churn level (3.1–4.8
points off either way). Cadence: score weekly with fresh features, refit monthly (4–6 minutes) and at once after a
shock, set the level from the plan. Model card: `MODEL_CARD.md`; management summary: `BRIEF.md`; reproduction log:
`REPRO.md`.

## Where the model is blind

- **Loyal customers who simply stop** (12+ purchase days a year, top-20% spend: 8–9% of the base, churn 12–21%):
  the model's AP within the segment is only 0.24–0.35. Shrinking baskets, lower prices, channel switches,
  lengthening gaps and narrowing departments add nothing on top of it (≤ 0). Their last months look like stayers'.
- Single-purchase newcomers are 23% of the base and churn 86%; the model can barely tell them apart (ROC 0.65). A
  second-purchase programme is a product question, not a modelling one. Its timing: 21% of new customers buy again
  within 4 weeks and 49% within 6 months (median 38 days). One still waiting at day 14 has a 22% chance of buying in
  the next 56 days, at day 56 16%, at day 112 12%: no cliff, so nudge in weeks 2–6.

## Caveats

- Customer attributes are a snapshot from the end of the data, not point-in-time.
- **The placeholder postal code is not a leak.** One code holds 120k customers (3–7% of each date's base, churn
  81–93%). If addresses were wiped when accounts lapsed, placeholder customers would never buy again (6% bought in
  the last 28 days of the data), the oldest cohort would hold most of them (2018 cohort 4.4% vs autumn 2019 31%),
  and their share would grow with distance from the snapshot (flat at 3–7%). It looks like a registration route
  that captures no address. All quoted scores hide it; using it is admissible and was worth +0.0009 (0.8275 vs
  0.8266 on an earlier version).
- "New customer" = first purchase in the data after a 3-month burn-in (from 2018-12-20); some are returning
  customers from before the data starts. The 12-month new-customer test trains on 6-month labels: two years of
  data hold no 12-month outcome that ends before a cohort whose own 12 months are also in the data.
- Offline metrics only. No returns, margins, ad costs or contact costs are in the data; the € figures rest on the
  stated assumptions (`economics.py` takes margin, voucher and basket value as flags).

*Details per experiment: `agenda.md`; analysis tables: `analysis_best_full.md`, `analysis_6m.md`,
`analysis_economics.md`, `analysis_newcust.md`, `analysis_level.md`, `analysis_timing.md`, `analysis_winback.md`,
`analysis_villoid.md`, `analysis_newcust_villoid.md`, `analysis_payback.md`, `analysis_payback_villoid.md`,
`analysis_promo.md`, `analysis_promo_villoid.md`, `analysis_economics_villoid.md`, `analysis_launch.md`,
`analysis_launch_villoid.md`, `analysis_segments_villoid.md`, `analysis_playbook.md`, `analysis_deptfc.md`,
`analysis_deptfc_villoid.md`, `analysis_elasticity.md`, `analysis_elasticity_villoid.md`, `analysis_markdown.md`,
`analysis_pricetest.md`, `analysis_basket.md`, `analysis_basket_villoid.md`, `analysis_crosssell.md`,
`analysis_crosssell_villoid.md`, `analysis_newin.md`, `analysis_newin_villoid.md`, `analysis_villoid_lists.md`,
`analysis_modelcard.md`, `analysis_drift.md`, `analysis_c17_stack.md`; all
runs: `results.tsv`, `results_6m.tsv`, `results_villoid.tsv`.*
