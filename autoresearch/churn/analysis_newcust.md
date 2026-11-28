# C50: the value of a new customer from the first order (value-based ad bidding)

New customers: first purchase on or after 2018-12-20. Value = spend in the H days from the first purchase, first basket included; repeat value = the part after the first order. Models train on earlier cohorts' 6-month value, using only outcomes that ended before the test cohort (28 days of acquisitions) was acquired. Features: the first basket, age, postal-code neighbours, first-basket products (their buyers' total and repeat value), article age at purchase, active customers at the same postal code, acquisition day; the Sep-2020 snapshot flags (club, newsletter, FN, Active) are left out (see the sensitivity line, run without the C54 features).

Value per krone of ad spend, relative to flat bidding (= 1.00): bids ∝ E[value] gives sum(E V) / (sum(E) mean(V)); 'top 20% / top half' = bid only for the customers predicted in the top 20% / half. The first-order model is E[value | first-basket spend] (what standard ROAS bidding on the order value knows).

## 6-month value

| cohort | new customers (trained on) | repeat buyers | first order's share of value | Spearman: model / first-order spend | top-10% capture: model / first order / oracle | per krone, bids ∝ E[V]: model / first-order model / oracle | top 20%: model / first order | top half: model / first order |
|---|---|---|---|---|---|---|---|---|
| 2019-08-27 | 24084 (159038) | 45.5% | 54% | 0.693 / 0.692 | 27.6% / 27.5% / 38.2% | 1.59× / 1.54× / 3.06× | 2.15× / 2.13× | 1.45× / 1.44× |
| 2019-10-22 | 26221 (251974) | 42.3% | 56% | 0.719 / 0.710 | 27.2% / 27.0% / 38.5% | 1.57× / 1.48× / 2.80× | 2.13× / 2.09× | 1.45× / 1.43× |
| 2019-12-17 | 24357 (339525) | 42.6% | 50% | 0.696 / 0.681 | 27.4% / 26.9% / 41.1% | 1.57× / 1.47× / 3.04× | 2.13× / 2.09× | 1.46× / 1.43× |
| 2020-02-11 | 25192 (421794) | 41.4% | 52% | 0.711 / 0.692 | 28.1% / 27.6% / 40.9% | 1.59× / 1.52× / 3.16× | 2.17× / 2.15× | 1.46× / 1.44× |
| mean | | 42.9% | 53% | 0.705 / 0.694 | 27.6% / 27.2% / 39.7% | 1.58× / 1.50× / 3.01× | 2.14× / 2.12× | 1.45× / 1.44× |

Repeat value (after the first order), 6 months: Spearman model 0.239 vs first-order spend 0.140; top-10% capture 19.4% vs 19.6% (oracle 62.2%); predicted top half holds 1.39× vs 1.26× the average repeat value. Neighbours' value alone: Spearman 0.022.

Pooled over the 4 cohorts (99,854 new customers): Spearman model 0.704 / first-order spend 0.694; per krone, bids ∝ E[V] 1.59× / 1.51× (oracle 3.02×), with diminishing returns 1.18× / 1.16×; top 20% 2.14× / 2.12×; repeat Spearman 0.238 / 0.141; first order 53% of value.

With diminishing returns (acquisitions of a customer type grow with spend^0.5), bids ∝ E[V] buy 1.18× (model) / 1.16× (first-order model) / 1.49× (perfect foresight) the value per krone of flat bids.

Money level (Tweedie, 6 months): sum predicted / actual 2019-08-27 1.26, 2019-10-22 1.15, 2019-12-17 1.09, 2020-02-11 1.04.

Without the C54 features (repeat-value encodings, article age, household activity): Spearman 0.699, repeat Spearman 0.206, per krone bids ∝ E[V] 1.55× (same cohorts).

Sensitivity, with the snapshot flags: Spearman 0.703, repeat Spearman 0.235, per krone bids ∝ E[V] 1.57× (same cohorts).

## 12-month value

| cohort | new customers (trained on) | repeat buyers | first order's share of value | Spearman: model / first-order spend | top-10% capture: model / first order / oracle | per krone, bids ∝ E[V]: model / first-order model / oracle | top 20%: model / first order | top half: model / first order |
|---|---|---|---|---|---|---|---|---|
| 2019-07-02 | 39116 (31325) | 58.6% | 37% | 0.560 / 0.550 | 24.6% / 24.4% / 40.5% | 1.41× / 1.40× / 2.79× | 1.93× / 1.95× | 1.37× / 1.37× |
| 2019-08-27 | 24084 (159038) | 57.2% | 38% | 0.584 / 0.559 | 24.3% / 24.1% / 40.8% | 1.48× / 1.43× / 3.20× | 1.96× / 1.91× | 1.38× / 1.36× |
| mean | | 57.9% | 37% | 0.572 / 0.554 | 24.5% / 24.3% / 40.6% | 1.45× / 1.42× / 3.00× | 1.94× / 1.93× | 1.38× / 1.36× |

Repeat value (after the first order), 12 months: Spearman model 0.209 vs first-order spend 0.134; top-10% capture 16.9% vs 17.8% (oracle 53.8%); predicted top half holds 1.26× vs 1.22× the average repeat value. Neighbours' value alone: Spearman 0.016.

Pooled over the 2 cohorts (63,200 new customers): Spearman model 0.569 / first-order spend 0.554; per krone, bids ∝ E[V] 1.44× / 1.42× (oracle 2.97×), with diminishing returns 1.13× / 1.12×; top 20% 1.94× / 1.94×; repeat Spearman 0.198 / 0.135; first order 37% of value.

With diminishing returns (acquisitions of a customer type grow with spend^0.5), bids ∝ E[V] buy 1.13× (model) / 1.13× (first-order model) / 1.51× (perfect foresight) the value per krone of flat bids.

Without the C54 features (repeat-value encodings, article age, household activity): Spearman 0.564, repeat Spearman 0.191, per krone bids ∝ E[V] 1.46× (same cohorts).

Sensitivity, with the snapshot flags: Spearman 0.580, repeat Spearman 0.250, per krone bids ∝ E[V] 1.48× (same cohorts).

## Who becomes a valuable customer (descriptive, cohorts Jan 2019 – Mar 2020, 6 months)

| first order | share of new customers | buys again in 6 months | 6-month value (index) | repeat value (index) |
|---|---|---|---|---|
| all new customers | 100.0% | 49.3% | 1.00 | 1.00 |
| first order online | 68.1% | 47.4% | 1.08 | 1.04 |
| first order in store | 31.9% | 53.2% | 0.84 | 0.92 |
| all items on markdown | 31.5% | 45.8% | 0.72 | 0.80 |
| no item on markdown | 46.0% | 49.9% | 1.00 | 1.01 |
| kids' items in the first order | 5.3% | 42.5% | 1.03 | 0.95 |
| first order: 1 item | 27.1% | 45.6% | 0.55 | 0.72 |
| first order: 5+ items | 24.8% | 52.8% | 1.81 | 1.48 |
| first-order spend: bottom quarter | 25.3% | 47.6% | 0.49 | 0.71 |
| first-order spend: top quarter | 25.0% | 52.9% | 1.93 | 1.55 |
| age < 25 | 27.6% | 51.7% | 0.85 | 0.89 |
| age 25-39 | 33.1% | 50.7% | 1.18 | 1.19 |
| age 40+ | 38.1% | 46.9% | 0.96 | 0.94 |
| acquired on a peak day (2x the median day) | 5.1% | 44.3% | 0.85 | 0.79 |
| no other active customer at the postal code | 16.5% | 52.0% | 1.03 | 1.05 |
| 1-2 other active customers at the postal code | 35.5% | 53.0% | 1.06 | 1.10 |
| 3+ other active customers at the postal code | 34.9% | 54.0% | 1.09 | 1.15 |

## C55. When do new customers buy a second time? (cohorts Jan 2019 – Mar 2020)

| first order | 2nd purchase by day 7 | 2nd purchase by day 14 | 2nd purchase by day 28 | 2nd purchase by day 56 | 2nd purchase by day 91 | 2nd purchase by day 182 | median days to the 2nd purchase (among those within 182) |
|---|---|---|---|---|---|---|---|
| all new customers | 10.7% | 15.1% | 21.3% | 30.0% | 37.8% | 49.4% | 38 |
| first order online | 11.3% | 15.5% | 21.0% | 28.9% | 36.1% | 47.5% | 37 |
| first order in store | 9.3% | 14.3% | 21.9% | 32.4% | 41.3% | 53.3% | 40 |
| all items on markdown | 9.7% | 13.8% | 19.8% | 27.9% | 35.1% | 45.9% | 38 |
| first order 5+ items | 13.2% | 18.1% | 24.2% | 33.1% | 41.0% | 52.9% | 34 |
| first order 1 item | 8.8% | 12.8% | 18.8% | 27.2% | 34.5% | 45.7% | 41 |

Chance of a second purchase in the next 56 days for a new customer who has not bought again by day d:

| day d | all new customers | first order online | first order in store | all items on markdown | first order 5+ items | first order 1 item |
|---|---|---|---|---|---|---|
| 14 | 21.6% | 19.7% | 25.8% | 20.1% | 22.6% | 20.2% |
| 28 | 19.3% | 17.6% | 22.9% | 17.6% | 20.4% | 17.8% |
| 42 | 17.5% | 16.0% | 20.7% | 15.7% | 18.6% | 16.0% |
| 56 | 16.0% | 14.8% | 18.8% | 14.3% | 17.2% | 14.6% |
| 84 | 13.5% | 12.7% | 15.3% | 12.1% | 14.7% | 12.3% |
| 112 | 11.6% | 11.1% | 12.7% | 10.4% | 12.5% | 10.6% |

\* the window is cut at day 182 (fewer than 56 days left).

## What drives a new customer's value (gain importance, last cohort)

Total value: spend, items, household_active, max_price, online, prod_repeat_te, mean_price, age, art_age_mean, mkt_online_28, pc_size, prod_value_te.

Repeat value: household_active, prod_repeat_te, spend, online, age, art_age_mean, n_depts, mkt_online_28, pc_size, markdown_share, prod_value_te, day_vol_ratio.
