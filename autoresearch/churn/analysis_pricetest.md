# C82: sizing a randomized markdown test

Goal: one department's elasticity within ±0.3 (90% interval), true value -1.4 (pooled). Half the department's live articles are marked down, half stay at full price. Volumes over the last year of data (online).

## Villoid replica

| department | live articles per week | units per article and week | overdispersion φ | spread of articles (CV) | weeks needed, 30% off: simple / pre-post | weeks, 40% off: simple / pre-post |
|---|---|---|---|---|---|---|
| median department | 25 | 0.28 | 1.0 | 0.99 | never / never | never / never |
| 75th percentile | 59 | 0.42 | 1.0 | 0.78 | never / 71 | never / 34 |
| largest department | 479 | 0.78 | 1.8 | 1.12 | never / 9 | never / 4 |

The median department never gets there, so the Monte-Carlo check is run on H&M below.

Share of departments where a pre/post test at 30% off reaches ±0.3 within 8 weeks: 0%; within 26 weeks: 5%.

## H&M online

| department | live articles per week | units per article and week | overdispersion φ | spread of articles (CV) | weeks needed, 30% off: simple / pre-post | weeks, 40% off: simple / pre-post |
|---|---|---|---|---|---|---|
| median department | 188 | 0.70 | 1.9 | 0.90 | never / 25 | never / 12 |
| 75th percentile | 124 | 5.72 | 12.8 | 1.17 | never / 31 | never / 15 |
| largest department | 934 | 19.19 | 27.8 | 1.60 | never / 3 | never / 2 |

Monte-Carlo check (median department, 30% off, pre/post, 25 weeks): 90% half-width 0.32 (target 0.30).


Share of departments where a pre/post test at 30% off reaches ±0.3 within 8 weeks: 3%; within 26 weeks: 19%.

