# C131: a nowcast of the churn level (full H&M)

The active base's 56-day churn rate at weekly cutoffs (C51's series). Each nowcast is a ridge regression refitted at every date on past cutoffs whose outcome had ended; the in-window variants are made one or two weeks into the window. Level error = |predicted − actual| in percentage points.

| at the six test dates | 2019-10-22 | 2019-12-17 | 2020-02-11 | 2020-04-07 | 2020-06-02 | 2020-07-28 | mean absolute error |
|---|---|---|---|---|---|---|---|
| actual rate | 58.4% | 60.4% | 63.4% | 63.2% | 55.6% | 60.6% | |
| raw model | -2.7% | -2.9% | -4.0% | +0.4% | +6.5% | -3.1% | 3.3 |
| persistence | +1.1% | -2.0% | -3.0% | +0.2% | +7.6% | -5.0% | 3.1 |
| same as last year | - | - | - | -4.5% | -2.1% | +1.2% | 2.6 (3 dates) |
| market | -2.2% | -1.3% | -5.6% | -4.1% | +5.2% | -1.0% | 3.2 |
| market + yoy sales | - | - | -8.0% | +0.8% | +12.5% | -6.8% | 7.0 (4 dates) |
| market + first 7 days | -1.6% | -1.4% | -5.6% | -3.9% | +5.2% | -1.0% | 3.1 |
| market + first 14 days | -1.3% | -1.5% | -5.4% | -3.4% | +5.4% | -0.8% | 3.0 |
| first 7 days alone | -0.2% | -4.0% | -4.7% | -4.0% | +4.0% | -1.6% | 3.1 |
| first 7 days, ratio | -2.6% | -19.3% | +0.1% | -2.1% | -4.4% | -4.7% | 5.5 |
| first 14 days, ratio | -4.1% | -10.4% | +2.0% | +5.3% | -2.3% | +0.5% | 4.1 |

| every week, 2019-10-22 .. 2020-07-28 | mean absolute error | weeks |
|---|---|---|
| persistence | 4.0 | 41 |
| same as last year | 2.7 | 20 |
| market | 3.5 | 41 |
| market + yoy sales | 7.9 | 26 |
| market + first 7 days | 3.5 | 41 |
| market + first 14 days | 3.5 | 41 |
| first 7 days alone | 3.0 | 41 |
| first 7 days, ratio | 7.9 | 41 |
| first 14 days, ratio | 6.1 | 41 |

On the 20 weeks where last year exists (2020-03-17 .. 2020-07-28): persistence 5.4; same as last year 2.7; market 4.1; market + yoy sales 8.5; market + first 7 days 4.1; market + first 14 days 3.9; first 7 days alone 2.8; first 7 days, ratio 10.6; first 14 days, ratio 7.7.

- **Before the window opens, market signals barely help:** the market nowcast misses by 3.5 points every week against 4.0 for the last observed rate, and by 3.2 at the six test dates against the raw model's 3.3. Sales against a year earlier makes it worse (7.9): too few points, and 2020 broke the relation.
- **The same week last year is the best level where it exists:** 2.7 points over 20 weeks of 2020, against 5.4 for persistence and 4.1 for the market nowcast. Villoid, with years of history, can use it from day one.
- **One or two weeks into the window helps less than expected:** the best in-window nowcast (first 7 days alone) misses by 3.0 points. Early buying explains part of the level, but its link to the 56-day rate moves with the season and broke at the lockdown and the reopening.
- **For a budget:** quote the level from the same weeks last year, revise it after the first week of the window, and carry a ±3–4-point band; nothing known at T foresaw the 2020 closures or the reopening.

