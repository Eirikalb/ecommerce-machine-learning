# C50: the value of a new customer from the first order (value-based ad bidding)

New customers: first purchase on or after 2018-12-20. Value = spend in the H days from the first purchase, first basket included; repeat value = the part after the first order. Models train on earlier cohorts' 6-month value, using only outcomes that ended before the test cohort (28 days of acquisitions) was acquired. Features: the first basket, age, postal-code neighbours, first-basket products, acquisition day; the Sep-2020 snapshot flags (club, newsletter, FN, Active) are left out (see the sensitivity line).

Value per krone of ad spend, relative to flat bidding (= 1.00): bids ∝ E[value] gives sum(E V) / (sum(E) mean(V)); 'top 20% / top half' = bid only for the customers predicted in the top 20% / half. The first-order model is E[value | first-basket spend] (what standard ROAS bidding on the order value knows).

## 6-month value

| cohort | new customers (trained on) | repeat buyers | first order's share of value | Spearman: model / first-order spend | top-10% capture: model / first order / oracle | per krone, bids ∝ E[V]: model / first-order model / oracle | top 20%: model / first order | top half: model / first order |
|---|---|---|---|---|---|---|---|---|
| 2019-08-27 | 24084 (159038) | 45.5% | 54% | 0.691 / 0.692 | 27.4% / 27.5% / 38.2% | 1.59× / 1.54× / 3.06× | 2.14× / 2.13× | 1.44× / 1.44× |
| 2019-10-22 | 26221 (251974) | 42.3% | 56% | 0.713 / 0.710 | 27.1% / 27.0% / 38.5% | 1.52× / 1.48× / 2.80× | 2.11× / 2.09× | 1.44× / 1.43× |
| 2019-12-17 | 24357 (339525) | 42.6% | 50% | 0.684 / 0.681 | 27.1% / 26.9% / 41.1% | 1.51× / 1.47× / 3.04× | 2.12× / 2.09× | 1.44× / 1.43× |
| 2020-02-11 | 25192 (421794) | 41.4% | 52% | 0.706 / 0.692 | 27.9% / 27.6% / 40.9% | 1.57× / 1.52× / 3.16× | 2.17× / 2.15× | 1.46× / 1.44× |
| mean | | 42.9% | 53% | 0.698 / 0.694 | 27.4% / 27.2% / 39.7% | 1.55× / 1.50× / 3.01× | 2.13× / 2.12× | 1.45× / 1.44× |

Repeat value (after the first order), 6 months: Spearman model 0.205 vs first-order spend 0.140; top-10% capture 19.1% vs 19.6% (oracle 62.2%); predicted top half holds 1.34× vs 1.26× the average repeat value. Neighbours' value alone: Spearman 0.022.

With diminishing returns (acquisitions of a customer type grow with spend^0.5), bids ∝ E[V] buy 1.17× (model) / 1.16× (first-order model) / 1.49× (perfect foresight) the value per krone of flat bids.

Money level (Tweedie, 6 months): sum predicted / actual 2019-08-27 1.25, 2019-10-22 1.24, 2019-12-17 1.24, 2020-02-11 1.08.

Sensitivity, with the snapshot flags: Spearman 0.704, repeat Spearman 0.235, per krone bids ∝ E[V] 1.57× (same cohorts).

## 12-month value

| cohort | new customers (trained on) | repeat buyers | first order's share of value | Spearman: model / first-order spend | top-10% capture: model / first order / oracle | per krone, bids ∝ E[V]: model / first-order model / oracle | top 20%: model / first order | top half: model / first order |
|---|---|---|---|---|---|---|---|---|
| 2019-07-02 | 39116 (31325) | 58.6% | 37% | 0.552 / 0.550 | 24.5% / 24.4% / 40.5% | 1.43× / 1.40× / 2.79× | 1.92× / 1.95× | 1.36× / 1.37× |
| 2019-08-27 | 24084 (159038) | 57.2% | 38% | 0.576 / 0.559 | 24.1% / 24.1% / 40.8% | 1.47× / 1.43× / 3.20× | 1.94× / 1.91× | 1.38× / 1.36× |
| mean | | 57.9% | 37% | 0.564 / 0.554 | 24.3% / 24.3% / 40.6% | 1.45× / 1.42× / 3.00× | 1.93× / 1.93× | 1.37× / 1.36× |

Repeat value (after the first order), 12 months: Spearman model 0.191 vs first-order spend 0.134; top-10% capture 16.6% vs 17.8% (oracle 53.8%); predicted top half holds 1.25× vs 1.22× the average repeat value. Neighbours' value alone: Spearman 0.016.

With diminishing returns (acquisitions of a customer type grow with spend^0.5), bids ∝ E[V] buy 1.13× (model) / 1.13× (first-order model) / 1.51× (perfect foresight) the value per krone of flat bids.

Sensitivity, with the snapshot flags: Spearman 0.581, repeat Spearman 0.249, per krone bids ∝ E[V] 1.48× (same cohorts).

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

## What drives a new customer's value (gain importance, last cohort)

Total value: spend, items, max_price, pc_size, mkt_online_28, online, mean_price, age, pc_value_te, day_vol_ratio, prod_value_te, markdown_share.

Repeat value: pc_size, spend, mkt_online_28, online, age, markdown_share, pc_value_te, day_vol_ratio, prod_value_te, rel_price, share_baby_children, n_depts.
