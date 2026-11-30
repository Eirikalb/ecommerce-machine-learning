# C50: the value of a new customer from the first order (value-based ad bidding)

New customers: first purchase on or after 2018-12-20. Value = spend in the H days from the first purchase, first basket included; repeat value = the part after the first order. Models train on earlier cohorts' 6-month value, using only outcomes that ended before the test cohort (28 days of acquisitions) was acquired. Features: the first basket, age, postal-code neighbours, first-basket products (their buyers' total and repeat value), article age at purchase, active customers at the same postal code, acquisition day; the Sep-2020 snapshot flags (club, newsletter, FN, Active) are left out (see the sensitivity line, run without the C54 features).

Value per krone of ad spend, relative to flat bidding (= 1.00): bids ∝ E[value] gives sum(E V) / (sum(E) mean(V)); 'top 20% / top half' = bid only for the customers predicted in the top 20% / half. The first-order model is E[value | first-basket spend] (what standard ROAS bidding on the order value knows).

## 6-month value

| cohort | new customers (trained on) | repeat buyers | first order's share of value | Spearman: model / first-order spend | top-10% capture: model / first order / oracle | per krone, bids ∝ E[V]: model / first-order model / oracle | top 20%: model / first order | top half: model / first order |
|---|---|---|---|---|---|---|---|---|
| 2019-08-27 | 449 (2392) | 40.3% | 58% | 0.748 / 0.795 | 29.4% / 30.1% / 41.3% | 1.59× / 1.63× / 2.98× | 2.21× / 2.30× | 1.47× / 1.57× |
| 2019-10-22 | 436 (4041) | 39.9% | 56% | 0.768 / 0.766 | 27.3% / 27.2% / 40.6% | 1.58× / 1.53× / 3.69× | 2.16× / 2.41× | 1.55× / 1.53× |
| 2019-12-17 | 456 (5654) | 38.8% | 54% | 0.731 / 0.757 | 30.4% / 28.9% / 42.2% | 1.71× / 1.65× / 2.70× | 2.34× / 2.34× | 1.52× / 1.53× |
| 2020-02-11 | 424 (7249) | 41.7% | 55% | 0.755 / 0.775 | 31.1% / 31.2% / 42.2% | 1.64× / 1.60× / 2.64× | 2.28× / 2.27× | 1.50× / 1.54× |
| mean | | 40.2% | 56% | 0.750 / 0.773 | 29.6% / 29.3% / 41.6% | 1.63× / 1.60× / 3.00× | 2.25× / 2.33× | 1.51× / 1.54× |

Repeat value (after the first order), 6 months: Spearman model 0.186 vs first-order spend 0.259; top-10% capture 20.3% vs 23.0% (oracle 65.2%); predicted top half holds 1.40× vs 1.50× the average repeat value. Neighbours' value alone: Spearman 0.026.

Pooled over the 4 cohorts (1,765 new customers): Spearman model 0.751 / first-order spend 0.774; per krone, bids ∝ E[V] 1.63× / 1.60× (oracle 2.98×), with diminishing returns 1.20× / 1.20×; top 20% 2.22× / 2.29×; repeat Spearman 0.187 / 0.259; first order 56% of value.

With diminishing returns (acquisitions of a customer type grow with spend^0.5), bids ∝ E[V] buy 1.20× (model) / 1.20× (first-order model) / 1.51× (perfect foresight) the value per krone of flat bids.

Money level (Tweedie, 6 months): sum predicted / actual 2019-08-27 1.32, 2019-10-22 1.29, 2019-12-17 1.10, 2020-02-11 1.04.

## 12-month value

| cohort | new customers (trained on) | repeat buyers | first order's share of value | Spearman: model / first-order spend | top-10% capture: model / first order / oracle | per krone, bids ∝ E[V]: model / first-order model / oracle | top 20%: model / first order | top half: model / first order |
|---|---|---|---|---|---|---|---|---|
| 2019-07-02 | 760 (363) | 55.7% | 40% | nan / 0.643 | 8.0% / 28.2% / 41.1% | 1.00× / 1.00× / 2.66× | 0.87× / 0.87× | 0.97× / 0.97× |
| 2019-08-27 | 449 (2392) | 55.5% | 42% | 0.647 / 0.680 | 24.2% / 24.5% / 42.0% | 1.46× / 1.49× / 2.86× | 2.00× / 2.11× | 1.39× / 1.50× |
| mean | | 55.6% | 41% | nan / 0.661 | 16.1% / 26.3% / 41.6% | 1.23× / 1.25× / 2.76× | 1.44× / 1.49× | 1.18× / 1.24× |

Repeat value (after the first order), 12 months: Spearman model nan vs first-order spend 0.242; top-10% capture 10.8% vs 20.1% (oracle 56.4%); predicted top half holds 1.07× vs 1.37× the average repeat value. Neighbours' value alone: Spearman 0.054.

Pooled over the 2 cohorts (1,209 new customers): Spearman model 0.346 / first-order spend 0.656; per krone, bids ∝ E[V] 1.18× / 1.19× (oracle 2.75×), with diminishing returns 1.05× / 1.06×; top 20% 1.37× / 1.45×; repeat Spearman 0.086 / 0.239; first order 40% of value.

With diminishing returns (acquisitions of a customer type grow with spend^0.5), bids ∝ E[V] buy 1.07× (model) / 1.08× (first-order model) / 1.50× (perfect foresight) the value per krone of flat bids.

## What drives a new customer's value (gain importance, last cohort)

Total value: spend, items, max_price, mean_price, prod_value_te, day_vol_ratio, art_age_mean, prod_repeat_te, age, rel_price, share_ladieswear, new_arrival_share.

Repeat value: spend, prod_value_te, day_vol_ratio, prod_repeat_te, art_age_mean, age, mean_price, max_price, rel_price, share_ladieswear, n_depts, new_arrival_share.
