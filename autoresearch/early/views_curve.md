# E78 (SIMULATION): what a first-day views signal of a given quality would be worth (Villoid replica)

The 'views' signal is synthetic: log(true weeks 2-8 units + 1) plus noise, correlated r with the truth, available from day 1. It shows the value of such data; it is not a real feature.

| views signal | ranking: model | naive | edge | margin gain, 2-week reorders (best pre-buy) | 4-week reorders | share of the oracle gain (2 weeks) |
|---|---|---|---|---|---|---|
| none | 0.469 | 0.361 | +0.108 | +3.3 (model 51.1% at 70% vs 47.8% at 90%) | +3.0 | 6% |
| r0.3 | 0.526 | 0.361 | +0.165 | +4.7 (model 52.6% at 50% vs 47.8% at 90%) | +4.0 | 9% |
| r0.5 | 0.596 | 0.361 | +0.234 | +7.7 (model 55.5% at 50% vs 47.8% at 90%) | +6.0 | 15% |
| r0.7 | 0.703 | 0.361 | +0.342 | +13.0 (model 60.8% at 50% vs 47.8% at 90%) | +9.4 | 25% |
