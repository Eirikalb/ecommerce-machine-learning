# C60: churn and targeting at Villoid's scale (online-only purchases, 2% of the customers)

Replica `~/.cache/hm_villoid` (`make_villoid_replica.py`, branch claude/early-v3-ca58e3): H&M purchases with
`sales_channel_id == 2` for a 2% hash sample of the customers. The harness is unchanged (`replica.py`); churn =
no online purchase in the next 56 days. 10–12k customers in the base per date, churn 0.65–0.71 (H&M: 0.70M, 0.56–0.63).

## Churn PR-AUC

| date | final model | BG/NBD alone | RFM logistic | recency | model − RFM (95% interval) |
|---|---|---|---|---|---|
| 2019-10-22 | 0.8529 | 0.8447 | 0.8174 | 0.7835 | +0.036 [+0.028, +0.042] |
| 2019-12-17 | 0.8673 | 0.8579 | 0.8368 | 0.8022 | +0.031 [+0.024, +0.038] |
| 2020-02-11 | 0.8536 | 0.8324 | 0.8065 | 0.7652 | +0.047 [+0.040, +0.055] |
| 2020-04-07 | 0.8213 | 0.8035 | 0.7843 | 0.7409 | +0.037 [+0.030, +0.047] |
| 2020-06-02 | 0.8395 | 0.8175 | 0.7947 | 0.7456 | +0.045 [+0.037, +0.052] |
| 2020-07-28 | 0.8764 | 0.8670 | 0.8464 | 0.8045 | +0.030 [+0.022, +0.038] |
| **mean** | **0.8518** | 0.8371 | 0.8144 | 0.7736 | **+0.037** (H&M scale: +0.060) |

- ROC-AUC 0.759 (RFM 0.727, recency 0.644). Seed 1: 0.8511. worth_saving 0.237 (RFM 0.136).
- The lead over RFM holds in every window (each interval excludes 0) but is about 60% of the H&M-scale lead. BG/NBD
  alone gets 0.837: at this scale the classic model carries most of the gain (BG/NBD − RFM +0.023, model − BG/NBD
  +0.015; at H&M scale +0.033 and +0.027).
- Without the postal-code and product statistics: 0.8516 (−0.0002). With 2% of the customers, neighbours and
  co-buyers are too thin to measure; those two gains are scale effects.

## Value at risk reached by a 5% / 10% list (mean over the six dates)

| list | 5% | 10% |
|---|---|---|
| expected lost value, final model | 20.5% | 33.0% |
| expected lost value, BG/NBD | 20.5% | 33.1% |
| expected lost value, RFM logistic | 19.9% | 32.6% |
| top trailing spend | 14.9% | 27.2% |
| random | 4.7% | 9.9% |
| recency | 3.6% | 7.7% |
| P(churn), final model | 2.6% | 5.4% |

- At this scale the value ranking does almost all the work: an RFM logistic regression ranked by expected lost value
  reaches 97% of what the final model reaches (19.9% vs 20.5% of the value at risk with a 5% list), and BG/NBD the
  same as the model. Ranking by P(churn) alone is worse than random.
- Practical reading for a retailer of this size: BG/NBD (or RFM) × trailing spend, refitted weekly, gets the
  targeting value; the gradient-boosted model adds +0.015–0.037 PR-AUC, which matters for budgets and calibration
  more than for whom to contact.
- Postal-code size and household features use only the replica's own customers in `newcust.py`; the churn harness
  takes postal size from the whole customer table, but the ablation shows the postal features carry ~0 here.

# C62 on the replica: win-back content (`winback.py --data villoid`, `analysis_winback_villoid.md`)

- 1,344 returners from the value-ranked 5% lists over six dates. MAP@12 on the first return basket: own past
  articles 0.0086 (hit 9.0%), mix 2 0.0072, mix 0.0071, own departments 0.0049, global best sellers 0.0045, new
  arrivals 0.0012–0.0037. Same ranking as at H&M scale.
- "Launched after T" is 34% here (H&M 17%) and best sellers 3.4% (11.3%): launch dates and best-seller ranks
  measured on 2% of the online sales are noisy. A retailer would use its own catalogue's launch dates.

# C61: new-customer value on the replica (`newcust.py --data villoid --extra`, `analysis_newcust_villoid.md`)

- 14,965 new online customers since 2018-12-20; a 28-day test cohort holds ~450, the training cohorts 2.4–7.2k
  (H&M scale: ~25k and 160–420k).
- 6 months, pooled over 4 cohorts (1,765 new customers): Spearman model 0.751 vs first-order spend 0.774; repeat
  value 0.187 vs 0.259. The model is *worse* than the order value at this scale: too few customers to learn from.
- Value per krone vs flat bidding, bids ∝ E[value]: model 1.63×, first-order value model 1.60×, perfect foresight
  2.98×; with diminishing returns (acquisitions ∝ spend^0.5) 1.20× / 1.20× / 1.51×; bidding only for the top 20%
  2.22× / 2.29×. The first order is 56% of 6-month value (H&M 53%).
- 12 months: the 2019-07-02 cohort trains on 363 customers and the model degenerates (constant predictions), so
  only 2019-08-27 is usable: Spearman 0.647 vs 0.680, per krone 1.46× vs 1.49×.
- Reading: at Villoid's scale value-based bidding still pays (about 1.6× per krone at constant cost, 1.2× with
  diminishing returns), and all of it comes from reporting the order value. A predicted-lifetime-value model needs
  more new customers than this to beat the order value.
