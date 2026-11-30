# C90: drift and retrain cadence (H&M, full data)

The model fitted for date Ti is scored at later dates Tj without refitting (features recomputed at Tj); the diagonal is the usual refit at each date. 8 weeks between dates.

## Check: frozen models re-scored at their own date (training rows rebuilt with 2,000 per cutoff)

| date | PR-AUC refit | PR-AUC reloaded | 5% reach refit / reloaded |
|---|---|---|---|
| 2019-10-22 | 0.8202 | 0.8202 | 20.5% / 20.5% |
| 2020-02-11 | 0.8385 | 0.8385 | 20.5% / 20.6% |

## PR-AUC: rows = fitted for, columns = scored at

| fitted for | 2019-10-22 | 2019-12-17 | 2020-02-11 | 2020-04-07 | 2020-06-02 | 2020-07-28 |
|---|---|---|---|---|---|---|
| 2019-10-22 | 0.8202 | 0.8338 | 0.8364 | 0.8290 | 0.8066 | 0.8369 |
| 2019-12-17 |  | 0.8360 | 0.8386 | 0.8312 | 0.8081 | 0.8389 |
| 2020-02-11 |  |  | 0.8385 | 0.8298 | 0.8108 | 0.8396 |
| 2020-04-07 |  |  |  | 0.8347 | 0.8100 | 0.8369 |
| 2020-06-02 |  |  |  |  | 0.8097 | 0.8366 |
| 2020-07-28 |  |  |  |  |  | 0.8389 |

## share of value at risk reached by the top 5%: rows = fitted for, columns = scored at

| fitted for | 2019-10-22 | 2019-12-17 | 2020-02-11 | 2020-04-07 | 2020-06-02 | 2020-07-28 |
|---|---|---|---|---|---|---|
| 2019-10-22 | 20.5% | 21.5% | 20.4% | 20.1% | 21.5% | 20.6% |
| 2019-12-17 |  | 21.6% | 20.6% | 20.3% | 21.5% | 20.6% |
| 2020-02-11 |  |  | 20.5% | 20.2% | 21.5% | 20.6% |
| 2020-04-07 |  |  |  | 20.4% | 21.4% | 20.4% |
| 2020-06-02 |  |  |  |  | 21.4% | 20.5% |
| 2020-07-28 |  |  |  |  |  | 20.7% |

## Loss from not refitting, by model age

Frozen minus refit at the same scoring date, averaged over the pairs of that age.

| age (weeks) | pairs | PR-AUC | ROC-AUC | 5% reach (points) | 10% reach (points) | value Spearman | level error, frozen / refit (points) |
|---|---|---|---|---|---|---|---|
| 8 | 5 | -0.0018 | -0.0016 | -0.12 | -0.12 | -0.0034 | 4.4 / 3.4 |
| 16 | 4 | -0.0016 | -0.0013 | -0.09 | -0.11 | -0.0024 | 5.4 / 3.5 |
| 24 | 3 | -0.0022 | -0.0027 | -0.10 | -0.08 | -0.0028 | 3.5 / 3.3 |
| 32 | 2 | -0.0015 | -0.0019 | -0.03 | +0.05 | -0.0036 | 2.5 / 4.8 |
| 40 | 1 | -0.0020 | -0.0022 | -0.12 | -0.09 | -0.0104 | 1.2 / 3.1 |
