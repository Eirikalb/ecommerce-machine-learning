# C141: the churn level on the fresh dates (full H&M)

C131's nowcasts unchanged (the same signals, ridge and refitting rule), on a weekly series anchored on the fresh dates' Friday grid. Level error = predicted − actual churn rate, in points; budget error = expected lost value (P(churn) × trailing spend, the model's probabilities shifted to the nowcast's level) against the realised value at risk.

| nowcast | 2019-11-22 | 2020-01-17 | 2020-03-13 | 2020-05-08 | mean absolute level error | mean absolute budget error |
|---|---|---|---|---|---|---|
| actual churn rate | 57.5% | 60.8% | 68.1% | 56.5% | | |
| raw model | +0.8 (+0.4%) | -1.2 (-2.7%) | -11.0 (-21.7%) | +7.0 (+18.0%) | 5.0 | 10.7% |
| last observed rate | +1.4 (+2.0%) | -3.2 (-7.5%) | -7.3 (-14.5%) | +11.6 (+30.3%) | 5.9 | 13.6% |
| same weeks last year | – | – | – | -1.3 (-2.4%) | 1.3 (1 date) | 2.4% |
| market signals at T | -0.2 (-2.0%) | -1.3 (-3.1%) | -10.1 (-19.9%) | +1.5 (+4.3%) | 3.3 | 7.3% |
| buying in the window's first week | +0.1 (-1.2%) | -1.9 (-4.5%) | -7.6 (-15.2%) | +4.5 (+11.7%) | 3.6 | 8.1% |

On the six test dates (C131): raw model 3.3, last observed rate 3.1, market 3.2, first week 3.1, same weeks last year 2.6 (3 dates) points.

**Villoid replica, the raw model on the fresh dates** (5 samples × 4 dates): level error -0.5 points on average (-5.3 to +6.3), budget error -1.4% (-12.4% to +12.5%), about €10.6k of a 56-day value at risk of €191k.

- **The level is worse on the fresh dates than on the six:** the raw model misses by 5.0 points on average (six dates: 3.3), most at 2020-03-13 (-11.0 points, -22% of the value-at-risk budget). Two fresh dates have outcome windows over a COVID shock: 2020-03-13 over the first lockdown and 2020-05-08 over the reopening. Nothing known at the date foresaw either.
- **The market nowcast generalises best** (3.3 points, 7.3% budget error), ahead of the window's first week (3.6) and the last observed rate (5.9). The same weeks last year exist for one fresh date only (1.3 points there), so C131's advice cannot be re-tested here.
- **For a budget:** C131's ±3–4-point band holds on the two pre-COVID fresh dates and fails on the two COVID ones: the raw model is 7–11 points off there, and even a week into the window the nowcast still misses by 4.5–7.6. Quote the band for normal trading, and when the market shifts budget for scenarios rather than one level.

