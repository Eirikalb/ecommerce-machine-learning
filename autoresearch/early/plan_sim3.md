# E57 / E58 / E60 (seed 0, 7 windows)

## E57. When to decide the reorder (70% pre-buy; % of max gross margin)

| lead time | rule | day 1 | day 2 | day 3 | day 7 | day 14 | best day |
|---|---|---|---|---|---|---|---|
| 1 week | naive | 56.7% | 58.3% | 59.1% | 61.4% | 64.4% | day 14 |
| 1 week | model | 60.7% | 61.5% | 62.0% | 64.2% | 67.1% | day 14 |
| 2 weeks | naive | 56.7% | 58.3% | 59.1% | 61.4% | 64.2% | day 14 |
| 2 weeks | model | 60.7% | 61.5% | 62.0% | 64.1% | 66.8% | day 14 |
| 4 weeks | naive | 56.4% | 57.8% | 58.4% | 59.9% | 59.7% | day 7 |
| 4 weeks | model | 60.7% | 61.5% | 62.0% | 62.7% | 62.5% | day 7 |

## E58. Department totals set wrong (gain = model - naive, points of max gross margin)

| department totals | E47 naive | E47 model | E47 gain | E52 (40% drop-ship) naive | model | gain |
|---|---|---|---|---|---|---|
| right | 58.3% | 61.9% | +3.6 | 55.9% | 63.9% | +8.0 |
| all 25% too low | 51.5% | 54.5% | +3.0 | 49.4% | 55.7% | +6.3 |
| all 10% too low | 56.1% | 59.5% | +3.4 | 53.8% | 61.2% | +7.4 |
| all 10% too high | 59.8% | 63.6% | +3.8 | 57.4% | 65.9% | +8.4 |
| all 25% too high | 61.1% | 64.9% | +3.8 | 59.0% | 67.7% | +8.8 |
| random, sd 10% | 57.9% | 61.4% | +3.5 | 55.9% | 63.6% | +7.7 |
| random, sd 25% | 57.0% | 60.3% | +3.3 | 54.9% | 62.6% | +7.7 |

Department totals from the W=0 forecast vs last year's shares (same season total, windows 2-6, model rules, E47 set-up): 58.6% vs 55.9% of max (perfect totals 61.8%); forecast ahead in 5/5 windows.

## E60. Calibrated P(winner) (isotonic on earlier windows; windows 1-6 scored)

W=1: Brier constant 10% 0.0831, raw percentile 0.3048, calibrated 0.0784 (5.6% better than constant).

| predicted P(winner) | articles | actual winner rate |
|---|---|---|
| 0.00-0.05 (mean 0.030) | 8312 | 0.035 |
| 0.05-0.10 (mean 0.069) | 4039 | 0.072 |
| 0.10-0.15 (mean 0.116) | 4457 | 0.116 |
| 0.15-0.20 (mean 0.161) | 1696 | 0.154 |
| 0.20-0.30 (mean 0.252) | 1338 | 0.247 |
| 0.30-1.00 (mean 0.348) | 604 | 0.291 |

W=2: Brier constant 10% 0.0831, raw percentile 0.3000, calibrated 0.0767 (7.7% better than constant).

| predicted P(winner) | articles | actual winner rate |
|---|---|---|
| 0.00-0.05 (mean 0.026) | 8613 | 0.031 |
| 0.05-0.10 (mean 0.075) | 5359 | 0.078 |
| 0.10-0.15 (mean 0.120) | 2530 | 0.115 |
| 0.15-0.20 (mean 0.179) | 2120 | 0.167 |
| 0.20-0.30 (mean 0.263) | 954 | 0.274 |
| 0.30-1.00 (mean 0.365) | 870 | 0.326 |

