# Churn agenda: notes per bet

Score = mean churn AP over the 6 test windows (`churn_prepare.py full`). Merge bar: +0.0005 over the best full score
and no loss in more than 2 of 6 windows (full-run seed sd 0.00019).

| | full AP | ROC-AUC | lift | value ρ | worth_saving |
|---|---|---|---|---|---|
| recency rule | 0.7251 | 0.656 | 1.316 | 0.273 | 0.159 |
| RFM logistic | 0.7701 | 0.736 | 1.343 | 0.421 | 0.164 |
| starting GBDT, basic RFM (61e1364) | 0.8103 | 0.755 | 1.505 | 0.451 | 0.174 |

## C1. Probabilistic baselines (branch bet/C1): merged, full 0.817710 (+0.0072, 6/6 windows)

- BG/NBD (4 parameters, maximum likelihood with scipy on 150k customers seen before T, weeks, a transaction = a
  purchase day) gives P(churn) in closed form: 1 − P(alive) + P(alive) × P(no purchase in 8 weeks | alive).
  **Alone, unsupervised: AP 0.8034**, better than RFM logistic (0.7701) by 0.033 and recency by 0.078, and its ROC-AUC
  (0.760) and worth_saving (0.178) beat the starting GBDT's (0.755, 0.174). It needs no labels and takes 1–2 s.
- P(alive) alone is weak (screen AP 0.65 vs 0.79 for P(churn)): what matters is the purchase rate, not only whether
  the customer is still "alive".
- Fitting on the whole customer base (incl. long-dormant customers) matters: fitted only on customers seen in the
  last 365 days, screen AP fell 0.7915 → 0.7797. The model assumes the cohort includes the dead.
- Calibration: mean P(churn) 0.54 vs actual 0.60 at 2019-12-17 (it under-predicts the post-Christmas lull), 0.560
  vs 0.557 at 2020-06-02. The model has no seasonality; the GBDT on top learns it from the training cutoffs.
- **As GBDT features** (bg_p_churn, bg_p_alive, bg_e_purch, Gamma-Gamma mean spend, bg_value): full AP 0.8177
  (+0.0072 over the starting GBDT), ROC-AUC 0.767, value Spearman 0.451 → 0.472, worth_saving 0.174 → 0.182. Every
  window improved, the most at 2020-06-02 (+0.011) and 2020-07-28 (+0.009).
- Lesson: a 4-parameter model of "rate + dropout" summarises the history better than the 10 raw RFM features do;
  the tree model gains from a well-shaped prior on the individual purchase rate (shrinkage for customers with few
  purchases), which raw counts cannot express.

## C2. GBDT on rich RFM (branch bet/C2): merged, full 0.818252 (+0.00054 over C1, 5/6 windows)

- Added on top of C1: purchase days and spend over 1/2/4/8/26 weeks, exponentially decayed counts and spend
  (half-lives 7/28/90 days), inter-purchase-gap mean / sd / CV / last gap over 365 days, purchase rate, items and
  spend per visit, and the overdue ratios (days since last purchase ÷ mean gap, ÷ last gap, × rate, z-score).
- The gain is small and just over the bar: +0.0005, the most at 2020-06-02 (+0.0013) and 2020-07-28 (+0.0010),
  slightly negative at 2019-10-22 (−0.0006). Screen: +0.0001 (noise).
- Why so little: BG/NBD already encodes rate and dropout, and "overdue" is close to what BG/NBD's P(alive) computes
  (time since last purchase relative to the individual rate). Without C1, these features would likely carry most of
  C1's gain; on top of it they are largely redundant.
- More training data (300k customers per cutoff and all training cutoffs instead of 4 × 150k): 0.818561, +0.0003 more,
  below the bar, and 622 s instead of 411 s. Not kept. The model is not data-starved at 600k rows.

## C3. Trajectory (branch bet/C3): not merged, full 0.818247 (−0.000005)

- Least-squares slopes over six 28-day bins of purchase days, spend and items (absolute and relative to the mean),
  last 3 months vs the 3 before, basket-size slope and latest basket vs mean, active months: no change in any
  window (all within ±0.0004). Screen −0.0001.
- Lesson: the C2 window counts (1/2/4/8/26 weeks) and decayed counts already let the trees form any trend they need.
  Explicit slopes are a reparametrisation, not new information.

## C4. Mix and behaviour (branch bet/C4): merged, full 0.820136 (+0.0019 over C2, 6/6 windows)

- Discount share and mean price ÷ the article's max price in the year before T (the "full price"), online share
  over 90 days and its shift vs the 90 days before, number of departments / product groups / index groups bought in
  the year, and the favourite department's trend in the whole assortment (items in the last 28 days ÷ the 84 days
  before), the favourite's share of the customer's items, and the item-weighted trend of their department mix.
- Every window gained: +0.0012 to +0.0027 (largest in 2019-10-22 and 2019-12-17). Screen +0.0027 agreed.
- Gain importance on one screen window: the three department-trend features about 1.2% each, discount and price
  features about 0.8–0.9%, online share 0.9%. BG/NBD P(churn) alone is 35% of the gain; n_days_365 14%; 90-day
  decayed purchase days 12%; overdue 5%.
- Lesson: this is the first bet that adds information the purchase timeline does not hold: *what* a customer buys
  and whether the assortment still serves it. Fading-department exposure and bargain hunting both raise churn.
- The block now aggregates only the requested customers' rows (identical features, 2.5–6× faster): the first C4
  full run took 897 s.

## C5. Customer attributes (branch bet/C5): merged, full 0.823533 (+0.0034 over C4, 6/6 windows)

- Age, FN, Active, club_member_status, fashion_news_frequency: +0.0034, every window +0.0014 to +0.0054.
- Ablation, age only: 0.821739 (+0.0016). So age carries half of the gain; the newsletter / club / Active flags the
  other half (+0.0018).
- **Caveat: customers.parquet is a snapshot from the end of the data (Sep 2020).** The flags may postdate T. The
  gain does not grow toward the snapshot date (2019-10-22 +0.0043, 2020-07-28 +0.0032), and LEFT CLUB has only 467
  customers, so a large leak is unlikely, but the flags' gain is an upper bound. A retailer's CRM would have them
  point-in-time.
- Lesson: on top of behaviour, attributes add about a fifth as much as the behavioural features did over recency
  RFM (0.0034 vs the GBDT's 0.04 over RFM). Engagement flags (newsletter) are the closest proxy here to the email
  engagement a retailer would have.
