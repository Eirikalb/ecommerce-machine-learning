# E78 (SIMULATION): what a first-day views signal of a given quality would be worth (Villoid replica)

The 'views' signal is synthetic: log(true weeks 2-8 units + 1) plus noise, correlated r with the truth, available from day 1. It shows the value of such data; it is not a real feature.

| views signal | ranking: model | naive | edge | margin gain, 2-week reorders (best pre-buy) | 4-week reorders | share of the oracle gain (2 weeks) |
|---|---|---|---|---|---|---|
| hm_all_channels_W2only | 0.624 | 0.542 | +0.083 | +5.0 (model 63.2% at 50% vs 58.2% at 70%) | +4.3 | 12% |
| hm_online_only | 0.597 | 0.511 | +0.085 | +4.7 (model 59.1% at 50% vs 54.4% at 70%) | +4.4 | 10% |
