# C51: level calibration of the churn probabilities

A market-level forecast of the next 56-day churn rate (ridge on the last fully observed rate, the share of the base that bought in the last 28 days and the weekly active-customer momentum, fitted on weekly cutoffs whose outcome ended before the date), then one logit shift per window so the mean probability equals the forecast. Ranking, AP and worth_saving do not change.

| window | actual rate | raw model: mean (error) | persistence r(T-56): mean (error) | forecast: mean (error) | best level: mean (error) |
|---|---|---|---|---|---|
| 2019-10-22 | 0.584 | 0.557 (-0.027) | 0.595 (+0.011) | 0.605 (+0.021) | 0.584 (+0.000) |
| 2019-12-17 | 0.604 | 0.575 (-0.029) | 0.584 (-0.020) | 0.592 (-0.013) | 0.604 (-0.000) |
| 2020-02-11 | 0.634 | 0.594 (-0.040) | 0.604 (-0.030) | 0.551 (-0.083) | 0.634 (+0.000) |
| 2020-04-07 | 0.632 | 0.637 (+0.004) | 0.634 (+0.002) | 0.572 (-0.060) | 0.632 (-0.000) |
| 2020-06-02 | 0.556 | 0.621 (+0.065) | 0.632 (+0.076) | 0.592 (+0.036) | 0.556 (-0.000) |
| 2020-07-28 | 0.606 | 0.575 (-0.031) | 0.556 (-0.050) | 0.593 (-0.013) | 0.606 (-0.000) |

| metric (mean over windows) | raw model | persistence r(T-56) | forecast | best level |
|---|---|---|---|---|
| mean absolute level error (points) | 3.3 | 3.1 | 3.8 | 0.0 |
| ECE | 0.0331 | 0.0320 | 0.0387 | 0.0103 |
| mean absolute error, expected churners | 5.6% | 5.3% | 6.2% | 0.0% |
| mean absolute error, expected lost value | 7.6% | 7.7% | 8.4% | 1.7% |

Per window, expected lost value vs actual: 2019-10-22 raw model -6%, persistence r(T-56) +4%, forecast +6%; 2019-12-17 raw model -8%, persistence r(T-56) -6%, forecast -5%; 2020-02-11 raw model -7%, persistence r(T-56) -5%, forecast -16%; 2020-04-07 raw model +2%, persistence r(T-56) +2%, forecast -12%; 2020-06-02 raw model +18%, persistence r(T-56) +21%, forecast +11%; 2020-07-28 raw model -5%, persistence r(T-56) -9%, forecast -1%
