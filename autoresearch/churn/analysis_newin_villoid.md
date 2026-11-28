# C86: new arrivals in baskets, Villoid replica (online only)

## Where new launches sit

Lines from 2019 on (one per basket and article): 338,963. New launches (first 4 weeks on sale) are 36.4% of the articles in single-article baskets and 36.2% in multi-article baskets; established best sellers 8.6% and 9.3%.

Baskets with a new launch hold 2+ articles in 83% of cases, baskets without one in 55% (they are bigger: 4.45 vs 2.22 articles, €63.3 vs €28.3).

What a launch is bought with, by basket size. In baskets with a launch: the share of the other articles that are launches too, and the share of the non-launch articles that are established best sellers; in baskets without a launch, the share of articles that are best sellers:

| distinct articles | baskets with a launch | other articles: launches | non-launch articles: best sellers | baskets without a launch | articles: best sellers |
|---|---|---|---|---|---|
| 2 | 11,447 | 36.4% | 12.0% | 10,205 | 17.0% |
| 3 | 8,922 | 34.0% | 13.2% | 4,993 | 16.3% |
| 4–5 | 11,660 | 33.1% | 14.1% | 3,899 | 16.7% |
| 6–10 | 10,946 | 33.1% | 14.5% | 1,739 | 15.5% |
| 11+ | 4,088 | 33.3% | 13.1% | 240 | 14.9% |

Launches are 36.2% of all articles bought (one per basket) and established best sellers 9.3%.


## Launches paired with a best seller in their first week

5,315 launches first sold 2019-01-01 .. 2020-07-27 with 3+ baskets in their first week. In a launch's first-week baskets, 27% on average also hold an established best seller (median 25%); 93% hold 2+ articles. Outcome: weeks 2–8 units relative to launches of the same department and month.

Within deciles of first-week units, launches in the top third by best-seller pairing sell +8% weeks 2–8 units against the bottom third (decile range -0% to +18%).

| regression of weeks 2–8 units (relative, log) | coefficient | robust s.e. |
|---|---|---|
| first-week units (relative, log) | +0.405 | 0.033 |
| share with a best seller | +0.104 | 0.042 |
| share multi-article | +0.149 | 0.069 |
| mean basket size (relative, log) | -0.014 | 0.034 |

A launch whose first-week baskets all hold a best seller vs none: +11% weeks 2–8 units at the same first-week units.

## Basket context as an early-winner signal (first two days)

Train 26,556 launches (first sold 2018-11-15 .. 2019-10-31), test 11,646 (2020-01-01 .. 2020-07-27), both with a sale in the first two days. Outcome log weeks 2–8 units; scored relative to the department and month.

| features | Spearman, 3 seeds | department top 10% caught, 3 seeds |
|---|---|---|
| two-day sales + attributes (as the early loop) | 0.1737 (±0.0015) | 0.160 (±0.004) |
| + basket context | 0.1756 (±0.0017) | 0.160 (±0.007) |

