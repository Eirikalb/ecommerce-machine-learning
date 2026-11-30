# C85: complete-the-look, H&M online

Ranker trained on windows 2019-10-22, 2019-11-05, 2019-11-19 (13,076 baskets with a bought candidate); tested on the 14-day windows starting 2019-12-03, 2020-02-25, 2020-05-19, 2020-08-11. Statistics frozen at each window's start.

40,000 test baskets (32,249 with an item of another product type than the first).

| method | second item in top 5 / top 10 | any other basket item in top 5 / 10 | complete-the-look: second item of another type, top 5 / 10 | complete-the-look: any, top 5 / 10 |
|---|---|---|---|---|
| department best sellers | 3.9% / 6.1% | 8.2% / 12.8% | 2.4% / 3.8% | 4.7% / 7.7% |
| best sellers overall | 0.6% / 1.4% | 1.8% / 3.6% | 0.7% / 1.4% | 1.9% / 3.6% |
| co-purchase count | 11.5% / 14.2% | 21.6% / 26.5% | 7.5% / 8.9% | 13.1% / 15.6% |
| co-purchase normalised | 11.3% / 13.8% | 21.0% / 25.5% | 7.2% / 8.5% | 12.3% / 14.7% |
| CLIP: other type, similar look | 0.8% / 1.2% | 1.8% / 2.8% | 1.2% / 1.8% | 2.3% / 3.5% |
| blend without CLIP | 12.8% / 15.8% | 24.0% / 29.2% | 8.0% / 9.8% | 14.1% / 17.3% |
| blend (LightGBM ranker) | 13.0% / 16.0% | 24.5% / 29.6% | 8.2% / 9.9% | 14.4% / 17.6% |

Standard error of a 10% hit rate at this sample: ±0.15%.

- CLIP's contribution to the blend (second item, top 5): +0.26% (95% interval +0.14% to +0.38%, paired over the same baskets)
- CLIP's contribution to the blend (complete-the-look any, top 5): +0.26% (95% interval +0.10% to +0.42%, paired over the same baskets)

Cold anchors (first item in fewer than 10 baskets in the year before): 11% of test baskets. Second item in the top 5:

| method | cold anchors | other anchors |
|---|---|---|
| department best sellers | 2.4% | 4.0% |
| best sellers overall | 0.3% | 0.7% |
| co-purchase count | 2.8% | 12.6% |
| co-purchase normalised | 2.5% | 12.4% |
| CLIP: other type, similar look | 0.8% | 0.8% |
| blend without CLIP | 3.6% | 13.9% |
| blend (LightGBM ranker) | 4.2% | 14.1% |

Blend's most useful signals (share of split gain): co_norm 36%, cond 15%, pop7 8%, same_ptype 5%, cos 5%, dept_rank 4%, pop28 4%, age_b 3%.

## Order-value upside of a complete-the-look slot

Assumptions: the slot (the blend's top 5 of another product type) is seen once per online order; a conversion adds one of its items at their mean price (€11.5); every conversion is extra (an upper bound: some would have been bought anyway); gross margin 50%. Online orders in the last year of data: 2,724,820, mean €48.4.

| slot conversion (of views) | added per order | of the mean order | per year: revenue / gross margin |
|---|---|---|---|
| 2% | €0.23 | 0.5% | €627,714 / €313,857 |
| 5% | €0.58 | 1.2% | €1,569,284 / €784,642 |

If conversion follows how often the slot holds something the customer buys (complete-the-look, any item, top 5: blend 14.4%, department best sellers 4.7%), a best-seller slot converts at 0.33× the blend's rate (2% → 0.66%), so the ranking is worth 67% of the upside.

Measuring it: at 2% the slot adds 0.48% to the mean order. Order values vary 1.1× their mean, so an A/B test on order value needs about 799,589 orders per arm (5% two-sided, 80% power), 0.6 years of these orders. A test on the slot's own add-to-cart rate is cheap: blend at 2% against best sellers at 0.66% needs 1,145 slot views per arm.

