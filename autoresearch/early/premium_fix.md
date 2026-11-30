# E93: the most expensive fifth of a department (E18a dumps, seed 0, 7 windows)

## Diagnosis by price band (1 = cheapest fifth of the department)

| band | winner rate | median weeks 2-8 units | median day 1-3 units | online share of early units |
|---|---|---|---|---|
| 1 | 0.124 | 46 | 3 | 0.66 |
| 2 | 0.108 | 48 | 3 | 0.72 |
| 3 | 0.089 | 47 | 3 | 0.74 |
| 4 | 0.079 | 42 | 3 | 0.79 |
| 5 | 0.057 | 29 | 2 | 0.84 |

## Gating the top price fifth (units captured, mean of days 1-3)

| ranking | overall | top price fifth | windows overall >= model |
|---|---|---|---|
| model | 0.3429 | 0.144 | 7/7 |
| naive | 0.2579 | 0.269 | 0/7 |
| gate_naive | 0.3309 | 0.233 | 2/7 |
| gate_blend | 0.3415 | 0.153 | 4/7 |
