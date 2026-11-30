# C86: new arrivals in baskets, H&M (all channels)

## Where new launches sit

Lines from 2019 on (one per basket and article): 24,584,843. New launches (first 4 weeks on sale) are 18.1% of the articles in single-article baskets and 18.7% in multi-article baskets; established best sellers 28.0% and 28.1%.

Baskets with a new launch hold 2+ articles in 83% of cases, baskets without one in 60% (they are bigger: 4.46 vs 2.50 articles, €61.8 vs €28.1).

What a launch is bought with, by basket size. In baskets with a launch: the share of the other articles that are launches too, and the share of the non-launch articles that are established best sellers; in baskets without a launch, the share of articles that are best sellers:

| distinct articles | baskets with a launch | other articles: launches | non-launch articles: best sellers | baskets without a launch | articles: best sellers |
|---|---|---|---|---|---|
| 2 | 530,635 | 24.1% | 31.7% | 1,310,959 | 36.9% |
| 3 | 427,960 | 20.9% | 32.8% | 707,645 | 36.4% |
| 4–5 | 567,647 | 20.4% | 33.4% | 621,600 | 36.1% |
| 6–10 | 528,042 | 20.1% | 33.4% | 320,979 | 34.8% |
| 11+ | 185,328 | 19.9% | 32.4% | 57,182 | 31.6% |

Launches are 18.7% of all articles bought (one per basket) and established best sellers 28.1%.


## Launches paired with a best seller in their first week

28,268 launches first sold 2019-01-01 .. 2020-07-27 with 5+ baskets in their first week. In a launch's first-week baskets, 44% on average also hold an established best seller (median 44%); 91% hold 2+ articles. Outcome: weeks 2–8 units relative to launches of the same department and month.

Within deciles of first-week units, launches in the top third by best-seller pairing sell +4% weeks 2–8 units against the bottom third (decile range +0% to +8%).

| regression of weeks 2–8 units (relative, log) | coefficient | robust s.e. |
|---|---|---|
| first-week units (relative, log) | +0.514 | 0.006 |
| share with a best seller | +0.191 | 0.024 |
| share multi-article | +0.241 | 0.046 |
| online share | -0.407 | 0.012 |
| mean basket size (relative, log) | -0.243 | 0.022 |

A launch whose first-week baskets all hold a best seller vs none: +21% weeks 2–8 units at the same first-week units.

## Basket context as an early-winner signal (first two days)

Train 37,875 launches (first sold 2018-11-15 .. 2019-10-31), test 18,857 (2020-01-01 .. 2020-07-27), both with a sale in the first two days. Outcome log weeks 2–8 units; scored relative to the department and month.

| features | Spearman, 3 seeds | department top 10% caught, 3 seeds |
|---|---|---|
| two-day sales + attributes (as the early loop) | 0.3238 (±0.0012) | 0.239 (±0.004) |
| + basket context | 0.3239 (±0.0005) | 0.239 (±0.006) |

