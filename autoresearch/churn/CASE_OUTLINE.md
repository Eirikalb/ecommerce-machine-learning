# Case outline: keeping the customers worth keeping

*Section-by-section claims and the numbers behind them, for a case page written like a research paper. Every
descriptive number is full H&M (31.8M purchases, 1.4M customers, Sep 2018 – Sep 2020); every euro figure is the
Villoid replica (online only, 2% of customers, €409 per data price unit). Data: `case_data.json` (keys in
brackets), tables in `analysis_case_c92.md`, `_c93.md`, `_c94.md`; model numbers in `MODEL_CARD.md` and
`REPORT.md`; the operating view in `RETENTION_PIPELINE.md`, `BIDDING_SPEC.md` and `MEASUREMENT_PLAN.md`
(`analysis_bidding.md`, `analysis_measure.md`); reproduce with `case_data.py c92|c93|c94`, `bidding.py`,
`measure.py`, `retention_pipeline.py` and the `BRIEF.md` commands.*

*How much each euro figure depends on the sample: the replica is one 2% customer sample. The headline replica
figures were recomputed on five disjoint 2% samples (`make_replicas.py`, `replica_sweep.py`,
`analysis_replica_sweep.md`, [c105]); the range across them follows each figure as "five samples: …", and figures
not re-run say "one sample". Most money figures move 3–8% from the lowest sample to the highest; payback moves by
up to a month, the simulated engagement gain by 28%.*

## 1. The question

**Claim:** Which customers will stop buying, which of them are worth keeping, and what does it pay to do about it,
at a retailer of Villoid's size?
- Churn = no purchase in the next 56 days, for every customer who bought in the last 180 days; scored on six
  dates (Oct 2019 – Jul 2020, four in COVID), each model seeing only the past.
- The answer is mostly not a better churn model. It is ranking by value, measuring with a holdout, and not paying
  vouchers to people who would buy anyway.

## 2. A few customers carry the business [c92.concentration, c92.purchase_days]

- **The top 10% of customers bring 46% of 12-month revenue; the top 1% 11%, top 20% 64%, top half 89%** (Gini
  0.61, 993k customers). The replica is the same shape: top 10% 47% (five samples: 46.8–48.5%), Gini 0.62.
  *Figure: Lorenz curve.*
- **A third buy once a year:** 34% of the year's customers have one purchase day and bring 8% of revenue; the 8%
  with 12+ purchase days bring 33%. Median 2 purchase days, mean 4.4. *Figure: bars, share of customers vs share
  of revenue by purchase days.*
- **In euros (replica):** mean €164 a year online, median €73; the top 10% average €778 [c92.money_replica].
  Five samples: mean €161–166, median €72–74, top 10% €755–802.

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
| five samples | €1,059–1,120 | €111–117 | €107–112 |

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
  beats silence triggers (REPORT, "When to contact": €10.2k vs €5.5k of value reached per 1,000 active; full
  H&M at a €40 basket, not a replica figure).
- Contrast with the early-winner case: there, the first days' sales shape a product's season clearly; here the
  shape before a lapse is a gentle fade that most stayers share.

## 6. The model, and what it is worth [MODEL_CARD.md, REPORT.md, BRIEF.md]

- PR-AUC 0.830 against 0.770 for an RFM regression, ahead on all six dates (intervals ±0.001); the levers were a
  2005 lifetime model as an input, postal-code neighbours, attributes, what people buy.
- **Rank by expected lost value:** a 5% list reaches 21% of the value at risk (P(churn) alone 3.5%, random 5%);
  replica 20.5% vs 2.6% (five samples: 20.3–20.6%; the model's PR-AUC 0.849–0.852, its lead over RFM +0.036 to
  +0.042). At Villoid's size BG/NBD × spend gives the same list.
- **Money (replica):** per 1,000 contacts a message earns +€3.7k at a 10% win-back (five samples: +€3.68k to
  +€3.80k); a €5 voucher breaks even at a 6.0% win-back on the value list (five samples: 5.9–6.2%), never on a
  whole segment (break-even 23–41%; five samples: 23–41%, each segment within ±3 points). A wave is 544 contacts;
  1,118 per arm detect a 10% win-back.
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

## 10. What operating it needs

The study had two years of purchases, a customer snapshot and article attributes. A retailer deciding with this
needs much more. For each area: what the study had, what is needed, and why it matters.

| area | the study had | needed | why it matters |
|---|---|---|---|
| **Email and app engagement** | a newsletter flag and a club status, both a Sep-2020 snapshot | opens, clicks, app sessions, unsubscribes and bounces per customer and send, point in time | engagement is the earliest warning before purchases stop (the purchase-only model tops out at PR-AUC 0.83; the loyal customers who stop are nearly invisible, 0.24–0.35); an unsubscribe ends the channel whatever the score says |
| **Consent and contact caps** | nothing; the pipeline assumes everyone reachable (37% hold the newsletter flag) | consent per channel and purpose, its date, global suppressions, a frequency cap across all campaigns, not just retention | without consent the list is not contactable. A cap shared with other campaigns changes who is left: in the demo a 28-day cap alone cut the list's share of the value at risk from 21% to 10% in three weeks |
| **Campaign and incentive cost** | assumed: messages free, a €5 voucher redeemed by everyone who buys | cost per send by channel (email, SMS, app push, paid social retargeting), voucher face value, redemption and stacking rules | break-even win-back rates hinge on these: 6.0% for a €5 voucher on the value list at Villoid size (five samples: 5.9–6.2%), 23–41% on whole segments (five samples: 23–41%). The cost per contact sets how deep the list should go: a contact pays only while expected lost value × win-back × margin exceeds it (the demo's list ran from €74 to €36 of expected lost value per customer across three waves; one sample only) |
| **Uplift (treatment and control history)** | none: no one in the data was knowingly contacted or held out | every past send with its arm (treated or holdout), offer and channel; then uplift models (who responds *because* of the contact) | the model ranks who will lapse, not who can be won back. Without holdout history every euro figure rests on an assumed 5–10% win-back; the newsletter gap (+3.6 points at equal frequency) cannot be split into intent and H&M's own emails |
| **ROAS and acquisition cost by channel** | none; acquisition cost assumed at 100 / 200 / 400 NOK | CPC, CPA, conversions and spend by channel, campaign and audience; attribution windows | sets where between 1.2× and 1.6× value-based bidding lands (auction dynamics, `BIDDING_SPEC.md`; five samples: 1.26–1.29× with diminishing returns, 1.51–1.63× at constant cost) and the payback month |
| **Returns and refunds** | none; value = gross spend | returns per order line, refunds, exchange behaviour | fashion e-commerce return rates are high: a customer's net value and the conversion value to bid on can be much lower than gross spend, and serial returners would rank as valuable |
| **Service contacts** | none | complaints, delivery failures, contact reasons, satisfaction scores | a bad delivery or an unresolved complaint is a likely direct cause of lapse that no purchase pattern shows, and a reason to call, not email |
| **CRM integration and feedback loop** | CSV lists from a script (`retention_pipeline.py`) | the scores and lists pushed to the CRM or the email tool, the contact log written back, readouts 56 days later joined automatically | without the loop the holdout can't be read, the model trains on outcomes its own campaigns changed, and nobody notices when the list drifts |

## 11. From research to operations

**A weekly pipeline (C96, `retention_pipeline.py`, `RETENTION_PIPELINE.md`).** One run fits on data before the
wave date (about 23 seconds at Villoid size). It scores the 11.8k active customers and drops anyone listed in the
last 28 days, in either arm. It ranks by expected lost value, takes 5% (592), and holds out 10% by a stable hash
of the customer id. It writes the contact and holdout lists and logs aggregates: score distribution, suppression
counts, list make-up, arm balance, readout date.
- *Lesson 1:* the cap must cover both arms. Capping only the treated let last week's holdout back onto the list:
  21% of it, 0.68 standard deviations richer in expected lost value.
- *Lesson 2:* a weekly 5% list with a 28-day cap runs down the ranking (21% → 13% → 10% of the value at risk in
  three weeks). Size the list to the cap.
- *Lesson 3:* the A/A backtest gave holdout-minus-treated differences of +2 to +6 points from ~65 holdout
  customers a wave (standard error ~6 points). One wave measures nothing.

**The gap table (C97, section 10).** Engagement, consent, costs, uplift history, acquisition costs, returns,
service contacts and the CRM loop. The research has none of them; operating needs all of them.

**Value-based bidding (C98, `BIDDING_SPEC.md`).** Send a calibrated expected 6-month value per first-order band
(20 bands at H&M, about 10 at Villoid, refreshed monthly), times margin and minus expected returns. Send it at
day 0 and restate it at day 7 if the platform allows: the first week adds +0.07 to +0.10 per krone at constant
cost (H&M 1.44× → 1.51×, replica 1.58× → 1.68×; five samples: 1.51–1.63× → 1.59–1.71×), +0.03 with
diminishing returns (five samples: 1.26–1.29× at day 7). The calibration table caps noise by itself; a further
95th-percentile cap costs value. At Villoid's size the order-value table is as good as the lifetime model (1.60×
vs 1.63×; one sample). Payback at a 400 NOK CAC: month 4–6 with flat bids, month 1 with value bids at constant
cost, month 2–4 once value bidding raises CPCs (CAC +4–6%). Five samples move the flat-bid payback by up to a
month: the 2019 Q1 cohort pays back in month 2–3 (12-month margin 867–930 NOK), Q3 in month 4–6 (593–668 NOK);
the value-bid months were not re-run. Diminishing returns hold the real gain to 1.13–1.29×; test it with a geo
split scored on 6-month value per krone, not on first-order ROAS.

**Measurement (C99, `MEASUREMENT_PLAN.md`).** A 2-point lift per segment takes 17–82 weeks with a 50/50 split
and one to four years with a 10% holdout; on the weekly value list, 32 weeks (50/50) or 88 weeks (10% holdout).
A 5-point lift takes 3–13 weeks per segment with 50/50 and 5 weeks on the list. So: time-limited 50/50 tests for
big, decisive differences (voucher vs message vs nothing); a persistent 10% holdout pooled over a year for the
programme's total effect; measure the return rate, not spend; a monthly report of volume, ranking quality,
level, pooled lift with intervals, money with its interval, running experiments and arm balance.

**Bottom line.** The research gives the ranking (value-ranked lists reach 21% of the value at risk with 5% of the
customers, 20.3–20.6% across five samples) and the arithmetic of when contacting pays. Operating it needs consent, costs, a contact log and,
above all, holdout history. At Villoid's size that history accumulates slowly, so the first year's job is to
collect it, with big 50/50 tests, a standing holdout and every contact logged.

## 12. What better data and methods would add (two simulations)

*Both are simulations on the replica. They price data and methods Villoid does not have yet; they are not
results about real engagement data or real campaign responses. They parallel the early-winner case's simulated
views signal (E78).*

**Engagement data (C101, `engagement.py`, `analysis_engagement.md`, [c101]).** A synthetic email and app
engagement score per customer, known at the date and correlated r with whether the customer buys in the next 56
days, added to the churn model, which is then refitted on all six dates.

| engagement signal | PR-AUC | 5% / 10% list reaches | message, per 1,000 contacts at 5 / 10 / 20% win-back | €5 voucher break-even |
|---|---|---|---|---|
| none (today) | 0.852 | 20.5% / 33.0% | +€1.9k / +€3.7k / +€7.5k | 6.0% |
| weak (r = 0.2) | 0.866 | 21.6% / 34.0% | +€2.0k / +€3.9k / +€7.9k | 5.2% |
| moderate (r = 0.4) | 0.904 | 23.3% / 36.0% | +€2.1k / +€4.3k / +€8.5k | 3.9% |
| strong (r = 0.6) | 0.949 | 26.6% / 40.4% | +€2.4k / +€4.9k / +€9.7k | 2.2% |

Five samples: today's row 0.849–0.852, 20.3–20.6% / 32.4–33.0%, +€3.68k to +€3.80k at 10%, 5.9–6.2%. The
moderate signal adds +0.049 to +0.053 PR-AUC and +€411 to +€552 per 1,000 at 10%, with break-even at 3.8–4.2%.
The weak and strong rows are one sample.

- **Engagement sharpens who will lapse far more than whose lapse costs money.** PR-AUC rises by up to 0.10, but
  the value list's reach only from 20.5% to 26.6%: the value ranking is dominated by spend, which engagement does
  not change.
- **The bigger effect is on incentives.** With engagement, the list holds fewer people who would buy anyway, so a
  €5 voucher breaks even at a 3.9% win-back (moderate signal) or 2.2% (strong) instead of 6.0%. Engagement data is
  what would make vouchers worth testing.
- In money, for the value list over a year (C112: about 6,300 treated contacts a year on a capped 4-weekly 5%
  list, each 1,000 worth 0.82 of an isolated wave): a moderate signal adds about €2.6k of margin a year in
  messages at a 10% win-back (five samples: €2.1k–2.9k), a strong one about €5.6k (one sample). Small, but
  collecting the data costs little: email platforms usually log opens and clicks already. *Reconciled in
  `CASE_NUMBERS.md` §6; the earlier €3.5k / €8k multiplied an isolated wave by ~7,000 contacts.*

**Uplift targeting (C102, `uplift.py`, `analysis_uplift.md`, [c102]).** Simulated message effects averaging +3
points of 56-day return probability, in three plausible shapes. *Mid-risk*: the undecided move most, sure
churners and sure stayers not at all. *Risk*: the more at risk, the more it helps. *Sleeping dogs*: mid-risk, and
the most loyal are put off. Responsiveness that nothing observed explains is added on top. Expected extra margin
per 1,000 contacts of a 10% list:

| list ranked by | mid-risk | risk | sleeping dogs |
|---|---|---|---|
| P(churn) alone | €67 (2% of the oracle) | €226 (14%) | €73 (3%) |
| random | €586 | €401 | €497 |
| **expected lost value (today's list)** | **€2,095 (77%)** | **€1,363 (87%)** | **€1,968 (81%)** |
| the best any model on risk and value could do | €2,421 (89%) | €1,363 (87%) | €2,173 (89%) |
| true uplift (oracle) | €2,717 | €1,572 | €2,441 |

Five samples: today's list €2,095–2,180 (mid-risk) and €1,929–2,025 (sleeping dogs); the best model on risk and
value beats it by €304–339 and €194–221. The risk shape and the other rows are one sample.

- **Ranking by P(churn) alone is the costly mistake.** It is worse than random under every shape: the surest
  churners are cheap and rarely respond. Ranking by expected lost value already reaches 77–87% of the oracle.
- **Risk-and-value targeting leaves €0–326 per 1,000 contacts** against the best an uplift model could learn from
  risk and value (€0 when effects grow with risk). On a capped 10% list every 4 weeks (C112: about 12,600 treated
  contacts a year, each 1,000 worth 0.79 of an isolated wave) that is up to €3.2k of margin a year (five samples:
  €3.0k–3.4k; `CASE_NUMBERS.md` §6). The rest of the oracle gap (€209–296 per 1,000) is
  responsiveness no purchase data explains.
- **Learning it takes randomised history.** With the whole base randomised 50/50 every 4 weeks, an uplift model
  that assumes the right shape (quadratic in risk) beats today's list after one wave in the mid-risk case and
  closes half the gap after four waves (16 weeks) in the sleeping-dogs case. A flexible model (30 cells) needs
  about 8 waves (32 weeks) to match today's list in the mid-risk case and never does within 64 waves for sleeping
  dogs. With only the operating 10% holdout on a 10% list, control data accrues about 50× slower and only inside
  the list: years, not weeks. These are lower bounds, since the simulation treats the same customers' repeated
  outcomes as independent.

**Reading the two together.** For Villoid, engagement data is the cheaper and surer gain. It is usually
logged by the email platform already, sharpens risk at once, and is what makes incentives pay. Uplift modelling is worth less
at this size (up to €3.2k a year, €3.0k–3.4k across five samples) and needs a randomised design far larger than the standing holdout. Build it
later, from the 50/50 experiments the measurement plan already calls for.

## 13. Customer value per product: the bridge to the early-winner case [c108_c110]

*This section feeds the early-winner case's "value per unit" model through `PRODUCT_CUSTOMER_LINK.md` and
`product_value_per_unit.csv`. It closes the gap its operating plan lists as "customer value per product: not
linked". Code: `prodcust.py`; tables: `analysis_product_customer.md` (full H&M) and
`analysis_product_customer_villoid.md` (replica money).*

- **Launches recruit few new customers.** New customers are 8.4% of a launch's weeks 0–8 buyers (median launch
  7.7%), across 37.8k launches from Jun 2019 to Jul 2020. They are worth 0.12 units in the 6 months after their
  first order (~€50 at the replica scale), and all early buyers 0.65. *Figure: new-customer share and value index
  by product group.*
- **The category tells you more than the launch.**
  - A single launch's new-customer value is noise: split-half reliability 0.23.
  - The model's predicted value of those customers is reliable (0.67) and ranks the realised value: quintiles
    1.03 → 1.85 realise 1.04 → 1.61.
  - Full-body garments, shoes and dearer items bring the better new customers; socks, accessories and hoodies
    bring the weaker.
- **Weighting units by their buyers' value changes a fifth of the winners, toward existing loyal buyers**
  (ranking (ii): 78% overlap with units; +2.4% buyer value reached for −2.3% units).
  - Adding margin and new-customer value (iii) changes a third (68% overlap). The change is mostly price: (iii)
    overlaps margin alone by 91%, and new customers are 12% of it.
- **The money (replica, reorders picked at day 28).** Ranking reorders by buyers' value loses 42k NOK a year of
  incremental value (five samples: 35k–47k). Margin plus new-customer value adds 19k (five samples: 14k–30k).
  Margin alone adds 25k (five samples: 15k–33k), against about 429k NOK a year carried by the reorders. Full H&M
  shows the same signs: −2.3%, +6.1% and +6.9%.
- **What the early-winner case should use:** unit margin × (1 + the category's new-customer share of margin,
  10–26%), per product group and price band. Not buyers' total value, which is reached rather than created.

## 14. Stress tests: a premium base, a year of waves, the second purchase

**If Villoid's customers are premium-shaped (C113, `premium.py`, `analysis_premium.md`).** Two replicas drawn from
H&M's online customers with larger baskets and longer gaps between purchases (basket €68 / €84 against €49; median
repeat gap 104 / 194 days against 56), the share of one-day customers held at 37.6%.
- **The ranking does not move:** the 5% value list reaches 20.9% / 21.5% of the value at risk (replica 20.5%), and
  BG/NBD × spend still matches the model.
- **The money per contact rises with the basket:** value at risk per 1,000 contacts €100.5k / €120.7k (replica
  €74.8k), a message at 10% €5.0k / €6.0k.
- **Vouchers get closer to paying:** a voucher of 10% of the mean basket breaks even at a 4.7% / 3.4% win-back
  (replica 5.9%); whole segments still need 12–41%. One-off customers grow from 17% to 34% of the base.
- **The 56-day window gets too short:** churn rises to 74% / 82%, because most of it is the normal gap. On a 6-month
  horizon churn is 45% / 53% (replica 42%), the 5% list reaches 21.7% / 23.0% (20.0%), and BG/NBD × spend matches
  or beats the model (22.7% / 23.7%). A premium base should be scored on 6 months, and the simple model is enough.

**A year of waves without double counting (C112, `annual.py`, `analysis_annual.md`, five samples).** The model
was refitted every week for a year (Aug 2019 – Jul 2020) and three cadences replayed with the pipeline's rules.
Each customer-day of lost spend counts once.
- **A 5% list every 4 weeks with the 28-day cap:**
  - 6,281 contacts a year to 2,614 distinct customers;
  - no overlap: the cap keeps a customer out until the previous window has ended;
  - €62k of value at risk per 1,000 contacts, against €76k for an isolated wave;
  - €19.5k a year at a 10% win-back: 0.37% / 0.74% / 1.48% of online revenue at 5 / 10 / 20% (five samples:
    €19.1k–20.1k at 10%).
- **"7,000 contacts × €3.7k" (€26k) overstates the year by a third.** It counts the holdout as contacts, and the
  cap pushes alternate waves down the ranking.
- **The cap is worth keeping:** without it, 25% of the naive sum is the same customer-days counted twice, and the
  year reaches less.
- **The other cadences:** a weekly 1.25% list reaches as much as the 4-weekly 5% list (€19.2k; 16% overlap). A
  5% list every 8 weeks reaches €12.0k with half the contacts.

**The programme for a year, in one table (C115, `CASE_NUMBERS.md`).** Every euro figure of the case is reconciled
there with its five-sample range and source run. The 4-weekly 5% value list plus a day-14 second-purchase nudge
(about 5,800 nudge contacts a year; the 184 also on the list are counted once) brings €33.9k a year at a 10%
win-back (five samples: €33.0k–34.5k), or 0.64% / 1.29% / 2.57% of online revenue at 5 / 10 / 20%. Valuing a
won-back new customer over 6 months instead of 56 days gives €47.1k (1.79%).

**When to nudge a new customer (C114, `nudge.py`, `analysis_nudge.md`, five samples).** Of the new customers still
waiting for a second purchase, 18.8% buy within 56 days at day 14 and 15.2% at day 56. The value a nudge could win
back per contact is a plateau: €97–100 from day 14 to day 70 (€92 at day 7, when one in five would buy anyway).
Day 14 reaches the most value in total: in the C112 year, about 5,800 contacts after a 10% holdout, and a message
at a 10% win-back brings €27.6k a year (€14.3k if a won-back customer is valued over 56 days, like the list;
`CASE_NUMBERS.md` §4). A
€5 voucher breaks even at a 1.6–2.1% win-back, against 6.0% on the churn list, if won-back new customers are worth
as much as those who return unprompted. Whether early or late nudges work better needs a test: day 14 against
day 42.

**What the nudge should show (C116, `secondbasket.py`, five samples).** For new customers who buy again in days
15–70, the best 12 articles on day 14 are 4 of their first-order articles, 4 other colours of those styles and 4
department best sellers. That gives MAP@12 0.034 and at least one hit for 11% of them, against 0.004 / 3% for the
global best sellers. Bought-together partners (0.003) and CLIP-similar items (0.003) do no better than the global
best sellers at Villoid's size. 36% of second-basket items were not on sale in the 91 days before the email.

**How long a nudge test takes (C117, `analysis_nudge_power.md`).** About 120 new customers a week are still waiting
at day 14; 17.6% buy within 56 days anyway. At 50/50 a 5-point lift needs 17 weeks of enrolment (readout after
25), a 10-point lift 4 weeks and a 3-point lift 45 weeks. A 10% holdout takes 2.8 times longer. A premium base
judged on 6 months needs 24 weeks of enrolment for 5 points and reads out after about a year. On the premium bases
the same email content wins (C120: MAP@12 0.028 / 0.025, hit rate about 11%).

**What contacting costs (C118, `analysis_channels.md`; assumed costs, everyone reachable, the same win-back at any
depth).**
- **Email and push cost next to nothing**, so the list should take everyone the cap allows (54% of the active base
  every 4 weeks): €63.6k a year at a 10% win-back (2.41% of revenue). That is a ceiling: far down the list the
  win-back is surely lower, and consent, fatigue and unsubscribes limit these channels, not cost.
- **SMS at €0.10** still covers 53% (€57.6k).
- **Paid social at €1 per reached customer** pays only for the top 6 / 17 / 33% of the active base at 5 / 10 / 20%
  win-back (€5.1k / €27.7k / €85.4k a year); at €2 and 5% it is not worth running.
- **The nudge** is worth €1.26–5.02 per contact and pays on every channel but the dearest paid social at 5%.

**Net of returns (C119, `analysis_returns.md`; assumed rates, none in the data).**
- **A flat rate cuts every euro in proportion** (35%: the programme brings €22.0k a year at 10% instead of €33.9k;
  the same 1.29% of net revenue) and raises the €5 voucher's break-even from 6.1% to 8.4 / 9.9 / 13.4% at
  25 / 35 / 50%.
- **Rates that rise with basket size hurt more at the same 35% average:** the 5% list reaches 16.0% of the net
  value at risk instead of 20.3%, the voucher needs 13.3%, and the programme brings 1.17% of net revenue.
- **Until returns are logged,** quote money net of an assumed 35%.

**Consent and unsubscribes (C121–C122, `analysis_consent.md`; the newsletter flag as a consent proxy).**
- **Most of the money is with customers email cannot reach.** 38% of the active base carries the newsletter flag,
  and the rest hold 64% of the value at risk.
- **Email to the flagged only,** net of 35% returns, brings €7.4k / €14.8k / €29.6k a year at 5 / 10 / 20% (0.86%
  of net revenue at 10%). Paid social at €1 for the rest lifts that to €8.0k / €22.5k / €59.7k, so it pays only from
  a 10% win-back.
- **Assumed unsubscribes of 0.1–0.5% per email barely bind within a year:** the best plan stays weekly with the
  28-day cap, as deep as allowed (€18.5k at 10%, €18.2k at 0.5%), against €14.7k for the 4-weekly list. Response
  that falls with frequency is what would limit depth, and a test measures it.

**The decision memo (C123, `RETENTION_MEMO.md`).** One page for Villoid, every figure cited from `CASE_NUMBERS.md`:
two emails (the 4-weekly value list to consented customers, and the day-14 second-purchase email), a 10% holdout
from day one, 50/50 tests in the first 90 days, and no vouchers or paid social until a win-back is measured. Worth
about €15–23k a year at a 10% win-back, 0.9–1.3% of net revenue.

**Beyond the active base: the dormant customers (C124, `analysis_dormant.md`).**
- **Size:** customers who last bought 6–12 months ago are about 40% as many as the active base. They brought 11%
  of last year's revenue, and 12% of them come back within 56 days unprompted (28% within 6 months).
- **Ranking:** nothing ranks them well. Purchase frequency and a refitted model reach an average precision of
  0.15 against a 0.10 base rate, and BG/NBD falls below random.
- **Money:** a quarterly win-back email to their top 10% is worth about €6.0k a year at 10%, net of returns, if
  they respond like active customers. It is a later test, not a first-90-days priority.

**A premium-shaped range (C125, `analysis_programme6.md`).** Scored on 6 months, net of 35% returns, the programme
(list + nudge) brings 0.71% / 1.43% / 2.86% of net revenue at 5 / 10 / 20% on the standard replica. On the
premium-shaped bases it brings 0.91–1.25% / 1.82–2.50% / 3.63–5.00%. The page's figures and their sources are in
`PAGE_FIGURES.md` (C126).

**The simple model, the calendar, the second purchase (C127–C129).**
- **BG/NBD × recent spend, refitted monthly, brings the same year as the full model** (1.29% of net revenue at
  10%, within ±1% on every sample). It needs a fraction of a second per refit and only the order table, against
  44 s and 74 features: Villoid should start with it (`analysis_bgonly.md`).
- **The calendar hardly matters.** A December wave is worth €56k per 1,000 and a May wave €43k, but 13 even waves
  are within about 1% of the best calendar picked with hindsight. Bunching waves into rich weeks loses about 4.5%
  to the cap (`analysis_timing_year.md`; season and sale cannot be separated).
- **Early second buyers are better customers, by association.** New customers who come back in days 15–70 spend
  €159 the next year against €68 for matched ones who do not, and half as many stop buying. That gap is a ceiling
  on what a nudged second purchase might be worth beyond 56 days, not an effect (`analysis_early_second.md`).

