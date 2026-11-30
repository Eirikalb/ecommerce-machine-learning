# C108-C109: customer value per product (full H&M)

37,796 launches with first sale 2019-06-01 .. 2020-07-28 (the early-winner eligibility); 4,795,727 launch-buyer pairs in weeks 0-8. A new customer makes their first purchase in the data (from 2018-09-20) on that day. Forward value F = spend after the purchase day: 6 months (182 days) or 12 months (365). Euros at EUR 409 per data price unit (the replica scale), for orientation only.

## The value model (time-respecting)

C50's new-customer value model extended to every buyer: the day's basket (items, spend, prices, online, new-arrival and index-group shares), the customer's history before that day (new or not, tenure, recency, purchase days and spend over 30-365 days) and age. Each 28-day block of purchases from 2019-06-01 is scored by a Tweedie LightGBM trained on purchases whose 6-month outcome ended before the block starts (from 2018-11-01, so the first blocks learn from 6-10 weeks of history).

**One aggregate look-ahead.** The data starts in Sep 2018, so early "new" customers are impure: many are returning customers seen for the first time. Their realised 6-month value falls from 0.21 units (Nov 2018) to a stable 0.08-0.09 from Jun 2019, and the raw model over-predicts 1.2-2.3x where it learnt from those months. A retailer with full history would know the true levels, so within each block the predictions are rescaled to the realised mean of their class over the analysis period: new 0.0868, returning 0.5166 units. Rankings inside a class are the time-respecting model's. 12-month value = 6-month value x 1.89 (new) or x 1.84 (returning), the realised ratios on Jun - Sep 2019 purchases.

| block | training purchases | scored | Spearman with realised F182 | predicted / realised, new | returning | raw model, new | returning |
|---|---|---|---|---|---|---|---|
| 2019-06-01 | 403,199 (2018-11-01 .. 2018-11-30) | 439,950 | 0.640 | 0.87 | 0.90 | 2.25 | 1.36 |
| 2019-06-29 | 749,171 (2018-11-01 .. 2018-12-28) | 423,966 | 0.658 | 1.03 | 1.00 | 2.24 | 1.65 |
| 2019-07-27 | 800,000 (2018-11-01 .. 2019-01-25) | 335,799 | 0.684 | 0.99 | 0.96 | 2.02 | 1.61 |
| 2019-08-24 | 800,000 (2018-11-01 .. 2019-02-22) | 296,517 | 0.682 | 0.97 | 0.94 | 2.01 | 1.57 |
| 2019-09-21 | 800,000 (2018-11-01 .. 2019-03-22) | 355,223 | 0.671 | 1.02 | 1.03 | 2.02 | 1.61 |
| 2019-10-19 | 800,000 (2018-11-01 .. 2019-04-19) | 311,668 | 0.683 | 1.08 | 1.04 | 2.02 | 1.60 |
| 2019-11-16 | 800,000 (2018-11-16 .. 2019-05-17) | 371,837 | 0.674 | 1.19 | 1.10 | 1.94 | 1.60 |
| 2019-12-14 | 800,000 (2018-12-14 .. 2019-06-14) | 339,074 | 0.660 | 1.04 | 1.12 | 1.49 | 1.38 |
| 2020-01-11 | 800,000 (2019-01-11 .. 2019-07-12) | 299,140 | 0.672 | 0.95 | 1.01 | 1.28 | 1.12 |
| 2020-02-08 | 800,000 (2019-02-08 .. 2019-08-09) | 308,152 | 0.673 | 0.98 | 1.00 | 1.20 | 1.05 |
| 2020-03-07 | 800,000 (2019-03-08 .. 2019-09-06) | 251,040 | not yet observed | | | | |
| 2020-04-04 | 800,000 (2019-04-05 .. 2019-10-04) | 283,138 | not yet observed | | | | |
| 2020-05-02 | 800,000 (2019-05-03 .. 2019-11-01) | 330,067 | not yet observed | | | | |
| 2020-05-30 | 800,000 (2019-05-31 .. 2019-11-29) | 434,658 | not yet observed | | | | |
| 2020-06-27 | 800,000 (2019-06-28 .. 2019-12-27) | 383,099 | not yet observed | | | | |
| 2020-07-25 | 800,000 (2019-07-26 .. 2020-01-24) | 346,282 | not yet observed | | | | |
| 2020-08-22 | 800,000 (2019-08-23 .. 2020-02-21) | 337,301 | not yet observed | | | | |
| 2020-09-19 | 800,000 (2019-09-20 .. 2020-03-20) | 42,264 | not yet observed | | | | |

## C108: acquisition value per launch

- **(a) New-customer share.** 8.4% of weeks 0-8 buyers of a launch are new customers (401,608 of 4,795,727). Across launches with 50+ buyers (16,506): median 7.7%, 10th-90th percentile 3.9% - 13.2%. A new customer's first basket holds 3.0 launches' worth of credit on average (the launch's share of the first basket's spend).
- **(b) Realised value of the new customers after their first order** (complete for launches up to 2020-01-29 at 6 months and 2019-07-30 at 12): 6 months 0.1230 units (EUR 50), 12 months 0.2341 (EUR 96; Jun-Jul 2019 launches only). All buyers of the same launches: 6 months 0.6542 (EUR 268).
- **(c) Predicted value of the early buyers** (all launches, time-respecting): 6-month forward value 0.6457 for all buyers (EUR 264), 0.1213 for the new ones (EUR 50); 12 months x 1.84 / x 1.89.

### Which launches bring in high-value new customers?

Value index = the launch's new customers' realised 6-month forward value / that of all new customers acquired in the same weeks (1.00 = average; removes the season). Launches up to 2020-01-29 with 20+ new customers whose 6 months are observed.

- 3,375 launches. Value index median 1.28, 10th-90th percentile 0.73 - 2.14.
- **Is it a property of the launch?** Splitting each launch's new customers in two random halves, the two halves' value indices correlate at Spearman 0.13 (2,909 launches with 10+ per half); the Spearman-Brown reliability of the full index is 0.23.
- **Can it be known at week 8?** The predicted index (the model's value of the new buyers at their first order / the same weeks' mean) correlates with the realised index at Spearman 0.41.
  The predicted index is reliable across halves at Spearman 0.67 (5,207 launches, all periods).

| launches by predicted index at week 8 | predicted index | realised index of their new customers | new customers |
|---|---|---|---|
| lowest fifth | 1.03 | 1.04 | 27,828 |
| second fifth | 1.21 | 1.22 | 33,030 |
| middle fifth | 1.35 | 1.42 | 34,799 |
| fourth fifth | 1.51 | 1.44 | 34,048 |
| highest fifth | 1.85 | 1.61 | 28,073 |

New customers who buy a launch are worth more than the average new customer of the same weeks (median index 1.28) because big first baskets touch several launches and are worth more (C50). Credit-weighted (each new customer split across the launches in the first basket by spend) the index is 1.04.

| index group | launches | new-customer share of buyers | value index (realised, 6 m) | predicted index |
|---|---|---|---|---|
| Baby/Children | 12,977 | 7.6% | 1.18 | 1.19 |
| Divided | 5,209 | 8.8% | 1.29 | 1.32 |
| Ladieswear | 14,121 | 8.3% | 1.38 | 1.45 |
| Menswear | 4,249 | 7.2% | 1.21 | 1.16 |
| Sport | 1,240 | 8.3% | 1.20 | 1.29 |

| product group | launches | new-customer share of buyers | value index (realised, 6 m) | predicted index |
|---|---|---|---|---|
| Accessories | 4,111 | 7.2% | 1.14 | 1.22 |
| Garment Full body | 5,410 | 8.0% | 1.57 | 1.52 |
| Garment Lower body | 7,028 | 8.5% | 1.42 | 1.45 |
| Garment Upper body | 14,530 | 8.1% | 1.34 | 1.38 |
| Nightwear | 791 | 9.0% | 1.13 | 1.28 |
| Shoes | 1,846 | 7.5% | 1.50 | 1.54 |
| Socks & Tights | 929 | 7.4% | 0.93 | 1.09 |
| Swimwear | 1,160 | 10.6% | 1.27 | 1.36 |
| Underwear | 1,852 | 8.9% | 1.22 | 1.27 |

| price band within department | launches | new-customer share of buyers | value index (realised, 6 m) | predicted index |
|---|---|---|---|---|
| lowest fifth | 7,398 | 8.3% | 1.29 | 1.30 |
| second | 7,563 | 8.2% | 1.32 | 1.35 |
| middle | 7,545 | 8.4% | 1.42 | 1.40 |
| fourth | 7,583 | 8.4% | 1.38 | 1.44 |
| highest fifth | 7,707 | 8.6% | 1.36 | 1.54 |

Product types with 150+ launches, by the predicted value index of the new customers they bring:

| product type | launches | new-customer share | predicted index |
|---|---|---|---|
| Swimsuit | 258 | 9.6% | 1.64 |
| Boots | 337 | 7.6% | 1.58 |
| Skirt | 1,105 | 8.1% | 1.54 |
| Sandals | 262 | 6.8% | 1.54 |
| Bodysuit | 364 | 7.8% | 1.54 |
| Coat | 157 | 9.4% | 1.53 |
| Dress | 4,164 | 7.9% | 1.53 |
| Sneakers | 579 | 8.3% | 1.52 |
| ... | | | |
| Garment Set | 596 | 6.3% | 1.19 |
| Scarf | 364 | 6.6% | 1.18 |
| Necklace | 214 | 8.4% | 1.13 |
| Cap/peaked | 215 | 6.7% | 1.12 |
| Hoodie | 770 | 9.8% | 1.11 |
| Socks | 765 | 7.2% | 1.07 |

## C109: does customer value change which products are winners?

Winner groups: department x 13-week launch period (from 2019-06-01), 473 groups with 30+ launches, 28,557 launches. Top 10% per group, as the early-winner case. All three rankings on weeks 2-8 (age 7-55):

- (i) units, the early-winner target;
- (ii) units x the mean predicted 12-month value of the customers who bought them (the sum over units of the buyer's value);
- (iii) gross margin on the units (50% of revenue) plus 50% of the predicted 12-month forward value of the new customers the launch acquired, credited by the launch's share of their first basket.

| | top-10% sets overlap with (i) | Spearman with (i), within group | weeks 2-8 units in the top set, % of (i)'s | gross margin, % of (i)'s | buyers' 12-month value, % of (i)'s | new-customer value acquired, % of (i)'s |
|---|---|---|---|---|---|---|
| (i) units | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% |
| (ii) units x buyer value | 78.1% | 0.945 | 97.7% | 100.3% | 102.4% | 95.1% |
| (iii) margin + new-customer value | 67.9% | 0.921 | 92.8% | 108.1% | 95.0% | 106.9% |
| for reference: margin alone | 67.7% | 0.925 | 92.5% | 108.2% | 95.2% | 104.5% |

(ii) and (iii) share 63.8% of their top sets; (iii) and margin alone 91.4%. New-customer value is 11.7% of (iii) summed over launches: most of (iii)'s move away from units is price (margin), the rest the new customers.
Check with realised value (launches up to 2020-01-29, 16,766 launches): ranking (ii) on realised 6-month forward value overlaps (i) by 72.0% and the predicted (ii) by 84.1%.

### What moves up when customer value counts

Share of each top-10% set, and the mean change in within-group percentile rank from (i) to (ii):

| price band within department | launches | share of (i) top | (ii) top | (iii) top | rank change (i) to (ii) | (i) to (iii) |
|---|---|---|---|---|---|---|
| lowest fifth | 5,583 | 27.1% | 24.3% | 9.7% | -1.8 | -12.1 |
| second | 5,718 | 23.2% | 22.3% | 14.8% | -0.9 | -4.8 |
| middle | 5,691 | 20.2% | 21.4% | 19.6% | +0.2 | +0.2 |
| fourth | 5,749 | 18.1% | 19.0% | 26.2% | +1.0 | +4.6 |
| highest fifth | 5,816 | 11.3% | 13.1% | 29.6% | +1.4 | +11.6 |

| product group | launches | share of (i) top | (ii) top | (iii) top | rank change (i) to (ii) | (i) to (iii) |
|---|---|---|---|---|---|---|
| Accessories | 2,802 | 9.4% | 9.5% | 9.0% | -0.1 | -1.0 |
| Garment Full body | 4,902 | 17.8% | 18.7% | 22.6% | +0.6 | +3.2 |
| Garment Lower body | 4,935 | 16.8% | 17.6% | 16.5% | +0.4 | +0.3 |
| Garment Upper body | 11,381 | 40.3% | 38.5% | 35.9% | -0.4 | -1.3 |
| Nightwear | 601 | 2.4% | 2.5% | 2.3% | +0.3 | +0.7 |
| Shoes | 1,243 | 4.3% | 4.3% | 4.3% | +0.1 | +0.2 |
| Socks & Tights | 383 | 1.2% | 1.2% | 1.1% | -0.3 | -1.3 |
| Swimwear | 910 | 3.3% | 3.2% | 3.3% | +0.1 | +0.3 |
| Underwear | 1,338 | 4.3% | 4.4% | 4.7% | -0.1 | -0.1 |

### Value per unit, for the early-winner case's "value per unit" model

Per unit sold in weeks 2-8: the gross margin (50% of the price) and the credited 12-month margin of the new customers acquired, as a share of that unit margin; and the buyers' 12-month value per unit (reached, not created) against the department average.

| product group | units | margin per unit, EUR | new-customer margin per unit, % of unit margin | buyers' 12-month value per unit vs department |
|---|---|---|---|---|
| Accessories | 139,667 | 3.50 | 17.6% | 1.00 |
| Garment Full body | 694,402 | 8.29 | 12.5% | 1.02 |
| Garment Lower body | 686,679 | 7.57 | 12.6% | 1.01 |
| Garment Upper body | 1,660,372 | 6.34 | 13.0% | 0.99 |
| Nightwear | 63,141 | 5.77 | 18.5% | 1.01 |
| Shoes | 74,509 | 9.69 | 11.3% | 1.00 |
| Socks & Tights | 17,063 | 1.88 | 23.1% | 0.94 |
| Swimwear | 376,732 | 4.95 | 15.2% | 1.00 |
| Underwear | 329,123 | 4.67 | 15.6% | 1.00 |

| price band within department | units | margin per unit, EUR | new-customer margin per unit, % of unit margin | buyers' 12-month value per unit vs department |
|---|---|---|---|---|
| lowest fifth | 955,257 | 4.27 | 15.1% | 0.92 |
| second | 920,006 | 5.39 | 13.6% | 0.97 |
| middle | 852,924 | 6.70 | 13.2% | 1.01 |
| fourth | 745,571 | 7.90 | 12.5% | 1.05 |
| highest fifth | 579,785 | 10.22 | 12.3% | 1.11 |

Product types (150+ launches in scored groups), mean within-group percentile change from (i) to (ii):

| product type | launches | rank change to (ii) | to (iii) | in (i) top | (ii) top | (iii) top |
|---|---|---|---|---|---|---|
| Other accessories | 188 | +1.9 | +2.6 | 13 | 13 | 17 |
| Swimsuit | 190 | +1.1 | +9.0 | 9 | 10 | 21 |
| Leggings/Tights | 661 | +0.9 | +0.6 | 65 | 73 | 60 |
| Skirt | 809 | +0.8 | +0.1 | 66 | 69 | 64 |
| Dress | 3,792 | +0.7 | +2.6 | 365 | 390 | 435 |
| Jumpsuit/Playsuit | 428 | +0.6 | +4.6 | 39 | 36 | 53 |
| Cardigan | 402 | +0.6 | +2.0 | 27 | 25 | 33 |
| ... | | | | | | |
| Bikini top | 259 | -0.8 | +0.5 | 29 | 27 | 35 |
| Socks | 283 | -0.9 | -3.2 | 25 | 22 | 22 |
| T-shirt | 2,418 | -1.0 | -6.0 | 202 | 190 | 101 |
| Hoodie | 615 | -1.9 | +8.6 | 66 | 53 | 117 |
| Necklace | 206 | -2.5 | -0.7 | 17 | 15 | 15 |

