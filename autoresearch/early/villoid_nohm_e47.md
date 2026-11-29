# E78 (SIMULATION): what a first-day views signal of a given quality would be worth (Villoid replica)

The 'views' signal is synthetic: log(true weeks 2-8 units + 1) plus noise, correlated r with the truth, available from day 1. It shows the value of such data; it is not a real feature.

| views signal | ranking: model | naive | edge | margin gain, 2-week reorders (best pre-buy) | 4-week reorders | share of the oracle gain (2 weeks) |
|---|---|---|---|---|---|---|
| product_and_customer_only | 0.447 | 0.361 | +0.086 | +2.8 (model 50.6% at 70% vs 47.8% at 90%) | +2.7 | 5% |
