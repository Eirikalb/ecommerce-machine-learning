# C92: what the data says about customers (H&M, all channels)

## Value concentration, 12-month spend (2019-09-24 .. 2020-09-22, 993,492 customers)

| top customers | share of revenue |
|---|---|
| 1% | 11.3% |
| 5% | 31.2% |
| 10% | 45.8% |
| 20% | 64.0% |
| 50% | 89.3% |

Gini 0.61.

## Purchase days per customer in the year

| purchase days | share of customers | share of revenue |
|---|---|---|
| 1 | 34.4% | 7.8% |
| 2 | 16.3% | 7.5% |
| 3 | 10.7% | 7.4% |
| 4–5 | 13.8% | 13.9% |
| 6–11 | 17.0% | 30.3% |
| 12–23 | 6.5% | 23.0% |
| 24+ | 1.3% | 10.0% |

Mean 4.4, median 2, 90th percentile 10.

## Days between purchase days (4,012,755 gaps ending in the year)

Median 27 days (10th–90th percentile 3–160); <= 7 days 24%, <= 14 days 36%, <= 30 days 54%, <= 60 days 71%, <= 90 days 80%, <= 180 days 92%.

| purchase days in the year | 25th / median / 75th percentile gap |
|---|---|
| 2–3 | 30 / 91 / 186 days |
| 4–5 | 19 / 53 / 111 days |
| 6–11 | 11 / 30 / 63 days |
| 12+ | 4 / 12 / 26 days |

## 56-day churn by tenure (days since the first purchase in the data) (six dates pooled)

| band | share of the base | churn | range over the dates |
|---|---|---|---|
| < 30 days | 4.1% | 78.7% | 75%–81% |
| 30–90 | 8.4% | 81.9% | 80%–84% |
| 90–180 | 14.1% | 82.2% | 80%–84% |
| 180–365 | 19.2% | 61.8% | 55%–68% |
| 365+ (incl. before the data) | 54.2% | 49.3% | 40%–54% |

## 56-day churn by purchase days in the 365 days before (six dates pooled)

| band | share of the base | churn | range over the dates |
|---|---|---|---|
| 1 | 22.7% | 86.3% | 84%–88% |
| 2–3 | 25.3% | 72.6% | 67%–76% |
| 4–5 | 16.4% | 59.4% | 52%–64% |
| 6–11 | 23.7% | 43.4% | 36%–50% |
| 12–23 | 10.0% | 22.0% | 16%–28% |
| 24+ | 2.0% | 7.2% | 4%–10% |

## Return curve, main: P(next purchase within X days) after a purchase day in 2019-09-20 .. 2020-03-24

| segment | events | 7 d | 14 d | 28 d | 56 d | 91 d | 182 d | median days (returners) |
|---|---|---|---|---|---|---|---|---|
| one-time (first in a year) | 203,312 | 9% | 13% | 18% | 26% | 32% | 43% | 40 |
| occasional (2–5 a year) | 556,066 | 12% | 19% | 29% | 43% | 55% | 72% | 42 |
| loyal (6+ a year) | 1,396,456 | 25% | 39% | 57% | 75% | 85% | 95% | 20 |

## Return curve, pre-covid check: P(next purchase within X days) after a purchase day in 2019-03-19 .. 2019-06-24

| segment | events | 7 d | 14 d | 28 d | 56 d | 91 d | 182 d | median days (returners) |
|---|---|---|---|---|---|---|---|---|
| first in 180 days | 192,060 | 12% | 18% | 26% | 36% | 45% | 56% | 34 |
| 2–3 in 180 days | 324,720 | 16% | 25% | 38% | 56% | 68% | 81% | 32 |
| 4+ in 180 days | 794,306 | 30% | 46% | 65% | 83% | 91% | 97% | 16 |

Main window: the follow-up of purchases from Jan 2020 runs into the spring 2020 lockdown; the check uses a pre-COVID window with a 180-day look-back.

## Money (Villoid replica, EUR 409 per price unit)

16,178 customers bought online in the last 12 months: mean €164, median €73; the top 10% average €778. Top 10% share of revenue 47% (H&M all channels 46%), Gini 0.62.

