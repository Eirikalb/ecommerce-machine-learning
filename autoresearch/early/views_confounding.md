# E78 (SIMULATION): what a first-day views signal of a given quality would be worth (Villoid replica)

The 'views' signal is synthetic: log(true weeks 2-8 units + 1) plus noise, correlated r with the truth, available from day 1. It shows the value of such data; it is not a real feature.

| views signal | ranking: model | naive | edge | margin gain, 2-week reorders (best pre-buy) | 4-week reorders | share of the oracle gain (2 weeks) |
|---|---|---|---|---|---|---|
| r0.5_clean | 0.596 | 0.361 | +0.234 | +7.7 (model 55.5% at 50% vs 47.8% at 90%) | +6.0 | 15% |
| r0.5_exposure_sd0.5 | 0.585 | 0.361 | +0.224 | +7.3 (model 55.1% at 50% vs 47.8% at 90%) | +5.7 | 14% |
| r0.5_exposure_sd1.0 | 0.572 | 0.361 | +0.210 | +6.5 (model 54.4% at 50% vs 47.8% at 90%) | +5.3 | 13% |
| r0.5_feedback_sd1.0 | 0.599 | 0.361 | +0.238 | +7.9 (model 55.7% at 50% vs 47.8% at 90%) | +6.2 | 15% |
