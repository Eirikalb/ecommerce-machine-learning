# E78 (SIMULATION): what a first-day views signal of a given quality would be worth (Villoid replica)

The 'views' signal is synthetic: log(true weeks 2-8 units + 1) plus noise, correlated r with the truth, available from day 1. It shows the value of such data; it is not a real feature.

| views signal | ranking: model | naive | edge | margin gain, 2-week reorders (best pre-buy) | 4-week reorders | share of the oracle gain (2 weeks) |
|---|---|---|---|---|---|---|
| s0 | 0.447 | 0.361 | +0.086 | +2.8 (model 50.6% at 70% vs 47.8% at 90%) | +2.7 | 5% |
| s1 | 0.472 | 0.375 | +0.097 | +2.7 (model 50.4% at 70% vs 47.7% at 70%) | +2.7 | 5% |
| s2 | 0.482 | 0.395 | +0.086 | +2.8 (model 51.0% at 70% vs 48.2% at 70%) | +2.7 | 5% |
| s3 | 0.459 | 0.382 | +0.077 | +2.5 (model 50.1% at 70% vs 47.6% at 70%) | +2.5 | 5% |
| s4 | 0.467 | 0.367 | +0.100 | +3.0 (model 50.7% at 70% vs 47.7% at 70%) | +2.9 | 6% |
