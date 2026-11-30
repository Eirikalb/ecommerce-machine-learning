# C77: department demand forecast (Villoid replica)

292 departments, weekly units, 9 rolling origins every 4 weeks from 2019-11-14 to 2020-06-25; 14 units per department and week on average.

## WAPE by horizon (weeks ahead)

| method | h = 1 | h = 2 | h = 4 | h = 8 | h = 12 | h 1–4 | h 5–12 |
|---|---|---|---|---|---|---|---|
| seasonal naive | 43.9% | 56.5% | 55.5% | 61.0% | 63.7% | 53.1% | 58.8% |
| exp. smoothing | 37.0% | 44.7% | 44.0% | 52.3% | 65.0% | 43.1% | 54.2% |
| last 4 weeks | 39.0% | 44.5% | 44.5% | 50.6% | 66.1% | 44.2% | 54.5% |
| global LightGBM | 34.5% | 39.5% | 45.3% | 50.7% | 56.1% | 41.3% | 46.3% |

## Budget split: error in the departments' shares of the next 12 weeks

Half the sum of absolute share errors (0 = perfect split; the share of the budget in the wrong department).

| method | mean over origins | worst origin |
|---|---|---|
| last year's shares | 14.2% | 16.9% |
| seasonal naive | 16.3% | 27.7% |
| global LightGBM | 12.8% | 14.4% |
