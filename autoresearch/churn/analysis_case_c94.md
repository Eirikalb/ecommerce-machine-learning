# C94: whose signal is it? H&M's own actions in the retention data

56-day return rate (bought again within 56 days) of the active base, six dates pooled. Standardised = the rate if the group had the base's mix of purchase-day bands (1 / 2–3 / 4–5 / 6–11 / 12+ in the year), i.e. net of how often its members buy anyway.

## club status

| status | share of the base | return rate | standardised | range over the dates | return rate by band 1 / 2–3 / 4–5 / 6–11 / 12+ |
|---|---|---|---|---|---|
| ACTIVE | 96.2% | 40.8% | 40.2% | 38%–45% | 14% / 28% / 41% / 57% / 80% |
| PRE-CREATE | 3.5% | 11.4% | 24.9% | 9%–14% | 6% / 13% / 23% / 36% / 65% |
| missing | 0.2% | 23.6% | 33.2% | 17%–34% | 8% / 19% / 32% / 52% / 76% |
| LEFT CLUB | 0.0% | 17.3% | 20.0% | 14%–22% | 6% / 13% / 18% / 30% / 43% |

## fashion news

| status | share of the base | return rate | standardised | range over the dates | return rate by band 1 / 2–3 / 4–5 / 6–11 / 12+ |
|---|---|---|---|---|---|
| NONE | 60.2% | 36.3% | 38.5% | 34%–40% | 13% / 26% / 40% / 55% / 79% |
| Regularly | 38.6% | 45.9% | 42.1% | 40%–52% | 17% / 30% / 43% / 58% / 82% |
| missing | 1.2% | 12.5% | 25.2% | 8%–32% | 5% / 14% / 25% / 39% / 62% |
| Monthly | 0.0% | 25.5% | 27.0% | 17%–42% | 8% / 21% / 28% / 39% / 50% |

## FN (newsletter flag)

| status | share of the base | return rate | standardised | range over the dates | return rate by band 1 / 2–3 / 4–5 / 6–11 / 12+ |
|---|---|---|---|---|---|
| missing | 61.5% | 35.9% | 38.3% | 33%–39% | 12% / 26% / 39% / 55% / 79% |
| 1 | 38.5% | 45.9% | 42.1% | 40%–52% | 17% / 30% / 42% / 58% / 82% |

## Active flag

| status | share of the base | return rate | standardised | range over the dates | return rate by band 1 / 2–3 / 4–5 / 6–11 / 12+ |
|---|---|---|---|---|---|
| missing | 62.2% | 35.9% | 38.3% | 33%–40% | 12% / 26% / 39% / 55% / 79% |
| 1 | 37.8% | 46.0% | 42.1% | 40%–52% | 17% / 30% / 43% / 58% / 82% |

## Does the gap grow toward the snapshot date (customers.parquet is from Sep 2020)?

| date | club ACTIVE minus the rest (return rate) | fashion news Regularly minus NONE |
|---|---|---|
| 2019-10-22 | +30.5 points | +9.7 points |
| 2019-12-17 | +31.6 points | +10.7 points |
| 2020-02-11 | +26.4 points | +4.8 points |
| 2020-04-07 | +22.2 points | +8.6 points |
| 2020-06-02 | +31.0 points | +12.9 points |
| 2020-07-28 | +28.1 points | +10.9 points |

LEFT CLUB customers who bought in the data: 466; their median last purchase is 344 days before the end of the data (ACTIVE 134); 75% bought last before March 2020 (ACTIVE 40%).

## Promotion weeks (pre-COVID weeks, Jan 2019 – Feb 2020)

Weekly return rate = share of the customers active in the 180 days before who buy that week. Correlation with the week's share of items sold below 90% of their highest price: +0.35. Weeks in the top quarter by discount share: 9.60% of the base buys, bottom quarter 8.71% (1.10×). Discount weeks are also the season-end sales (January, June–July), so season and promotion cannot be told apart here. C71: on the value-ranked list the weekly return rate is 1.15–1.19× higher in discount-heavy weeks for every tercile of promotion responsiveness.

## What the churn model leans on (share of split gain, mean of 6 fitted models)

| feature group | share of gain | shaped by H&M's own actions? |
|---|---|---|
| recency, frequency, spend | 56.4% | mostly the customer |
| lifetime model (BG/NBD) | 28.7% | mostly the customer |
| assortment mix (incl. favourite department fading) | 2.6% | partly: H&M decides what stays in the range |
| H&M's club and newsletter flags | 2.5% | yes: who was enrolled and mailed |
| products' past buyers | 2.1% | partly: product quality and range |
| postal code | 2.0% | mostly the customer |
| channel | 1.8% | mostly the customer |
| market state | 1.1% | partly: campaigns, sales and store closures |
| age | 1.0% | mostly the customer |
| discount share and price level | 0.9% | partly: H&M sets the prices and the sales calendar |
| same season last year | 0.9% | partly: last year's campaigns |
