# C85: complete-the-look, Villoid replica

Ranker trained on windows 2019-04-09, 2019-04-23, 2019-05-07, 2019-05-21, 2019-06-04, 2019-06-18, 2019-07-02, 2019-07-16, 2019-07-30, 2019-08-13, 2019-08-27, 2019-09-10, 2019-09-24, 2019-10-08, 2019-10-22, 2019-11-05, 2019-11-19 (9,018 baskets with a bought candidate); tested on the 14-day windows starting 2019-12-03, 2020-02-25, 2020-05-19, 2020-08-11. Statistics frozen at each window's start.

5,524 test baskets (4,457 with an item of another product type than the first).

| method | second item in top 5 / top 10 | any other basket item in top 5 / 10 | complete-the-look: second item of another type, top 5 / 10 | complete-the-look: any, top 5 / 10 |
|---|---|---|---|---|
| department best sellers | 2.7% / 4.6% | 6.1% / 10.1% | 1.4% / 2.8% | 3.5% / 6.0% |
| best sellers overall | 0.6% / 1.1% | 1.5% / 3.0% | 0.7% / 1.3% | 1.6% / 3.0% |
| co-purchase count | 7.3% / 9.0% | 14.2% / 17.2% | 5.7% / 6.8% | 9.8% / 11.4% |
| co-purchase normalised | 5.5% / 7.4% | 10.6% / 14.1% | 5.4% / 6.2% | 8.9% / 10.3% |
| CLIP: other type, similar look | 1.2% / 1.8% | 2.6% / 3.9% | 1.8% / 2.7% | 3.3% / 4.8% |
| blend without CLIP | 9.1% / 10.7% | 16.7% / 20.2% | 6.6% / 7.7% | 11.0% / 13.3% |
| blend (LightGBM ranker) | 9.6% / 11.3% | 17.9% / 21.1% | 6.9% / 8.0% | 11.8% / 14.1% |

Standard error of a 10% hit rate at this sample: ±0.40%.

- CLIP's contribution to the blend (second item, top 5): +0.51% (95% interval +0.16% to +0.85%, paired over the same baskets)
- CLIP's contribution to the blend (complete-the-look any, top 5): +0.72% (95% interval +0.25% to +1.19%, paired over the same baskets)

Cold anchors (first item in fewer than 10 baskets in the year before): 62% of test baskets. Second item in the top 5:

| method | cold anchors | other anchors |
|---|---|---|
| department best sellers | 2.3% | 3.3% |
| best sellers overall | 0.4% | 0.9% |
| co-purchase count | 4.7% | 11.5% |
| co-purchase normalised | 4.2% | 7.6% |
| CLIP: other type, similar look | 1.2% | 1.3% |
| blend without CLIP | 6.8% | 12.8% |
| blend (LightGBM ranker) | 7.4% | 13.2% |

Blend's most useful signals (share of split gain): same_dept 17%, cond 15%, same_pcode 14%, co 10%, cos 8%, co_norm 5%, pop28 4%, dept_rank 4%.

## Order-value upside of a complete-the-look slot

Assumptions: the slot (the blend's top 5 of another product type) is seen once per online order; a conversion adds one of its items at their mean price (€10.8); every conversion is extra (an upper bound: some would have been bought anyway); gross margin 50%. Online orders in the last year of data: 55,913, mean €47.5.

| slot conversion (of views) | added per order | of the mean order | per year: revenue / gross margin |
|---|---|---|---|
| 2% | €0.22 | 0.5% | €12,034 / €6,017 |
| 5% | €0.54 | 1.1% | €30,084 / €15,042 |

If conversion follows how often the slot holds something the customer buys (complete-the-look, any item, top 5: blend 11.8%, department best sellers 3.5%), a best-seller slot converts at 0.29× the blend's rate (2% → 0.59%), so the ranking is worth 71% of the upside.

Measuring it: at 2% the slot adds 0.45% to the mean order. Order values vary 1.1× their mean, so an A/B test on order value needs about 885,666 orders per arm (5% two-sided, 80% power), 31.7 years of these orders. A test on the slot's own add-to-cart rate is cheap: blend at 2% against best sellers at 0.59% needs 1,003 slot views per arm.

