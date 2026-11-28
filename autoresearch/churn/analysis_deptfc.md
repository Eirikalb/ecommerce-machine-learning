# C77: department demand forecast (H&M)

299 departments, weekly units, 9 rolling origins every 4 weeks from 2019-11-14 to 2020-06-25; 960 units per department and week on average.

## WAPE by horizon (weeks ahead)

| method | h = 1 | h = 2 | h = 4 | h = 8 | h = 12 | h 1–4 | h 5–12 |
|---|---|---|---|---|---|---|---|
| seasonal naive | 33.5% | 43.1% | 46.9% | 55.6% | 61.4% | 44.4% | 57.5% |
| exp. smoothing | 24.3% | 28.3% | 35.7% | 44.1% | 53.5% | 30.6% | 42.6% |
| last 4 weeks | 25.6% | 27.8% | 35.3% | 43.0% | 53.7% | 30.9% | 42.4% |
| global LightGBM | 23.6% | 31.4% | 30.9% | 34.4% | 38.2% | 30.7% | 33.8% |

## Budget split: error in the departments' shares of the next 12 weeks

Half the sum of absolute share errors (0 = perfect split; the share of the budget in the wrong department).

| method | mean over origins | worst origin |
|---|---|---|
| last year's shares | 11.3% | 14.3% |
| seasonal naive | 19.8% | 43.5% |
| global LightGBM | 10.1% | 12.6% |
