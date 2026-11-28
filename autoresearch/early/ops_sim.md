# E37 / E39: early losers, markdown timing and an operating P&L (E18a, seed 0, 7 windows)

Assumptions: price 1, unit cost 0.4, markdown 33% with elasticity -1.06 (demand x 1.53 while marked down), outlet salvage 0.2 after week 8, weeks 2-8 demand spread evenly, not capped by stock. The week-4 markdown is given perfect loser detection (sales seen by week 4 rank articles by true demand).

## E37a. Spotting losers (bottom 10% / 20% of the department by weeks 2-8 units)

| flag bottom | day | rule | precision = recall | share of all future units in flagged |
|---|---|---|---|---|
| 10% | 1 | model | 0.255 | 0.039 |
| 10% | 1 | naive | 0.131 | 0.077 |
| 10% | 2 | model | 0.276 | 0.033 |
| 10% | 2 | naive | 0.169 | 0.057 |
| 20% | 1 | model | 0.375 | 0.096 |
| 20% | 1 | naive | 0.245 | 0.153 |
| 20% | 2 | model | 0.398 | 0.087 |
| 20% | 2 | naive | 0.306 | 0.117 |

## E37b / E39. Season P&L, pooled over 7 windows (gross margin as % of the best possible)

| lift | scenario | gross margin, % of max | sell-through | units left for outlet, % of stock |
|---|---|---|---|---|
| constant | equal stock, no markdown | 55.6% | 67% | 33% |
| 4 weeks | equal stock, no markdown | 55.6% | 67% | 33% |
| constant | equal stock, week-4 markdown (perfect detection) | 55.3% | 68% | 32% |
| 4 weeks | equal stock, week-4 markdown (perfect detection) | 55.3% | 68% | 32% |
| constant | equal stock, early markdown, naive flags | 52.3% | 69% | 31% |
| 4 weeks | equal stock, early markdown, naive flags | 51.7% | 68% | 32% |
| constant | equal stock, early markdown, model flags | 53.3% | 69% | 31% |
| 4 weeks | equal stock, early markdown, model flags | 52.6% | 68% | 32% |
| constant | NAIVE RULES: naive stock + week-4 markdown | 46.3% | 61% | 39% |
| 4 weeks | NAIVE RULES: naive stock + week-4 markdown | 46.3% | 61% | 39% |
| constant | MODEL RULES: newsvendor stock + early model markdown | 57.5% | 70% | 30% |
| 4 weeks | MODEL RULES: newsvendor stock + early model markdown | 57.3% | 69% | 31% |
| constant | MODEL stock + week-4 markdown | 59.4% | 70% | 30% |
| 4 weeks | MODEL stock + week-4 markdown | 59.4% | 70% | 30% |

## E39. Per window (constant lift): gross margin % of max, naive rules vs model rules

| window | naive rules | model rules | difference (points) |
|---|---|---|---|
| 0 | 41.8% | 60.4% | +18.6 |
| 1 | 44.5% | 51.5% | +7.0 |
| 2 | 49.3% | 52.9% | +3.7 |
| 3 | 52.5% | 60.9% | +8.4 |
| 4 | 49.2% | 55.9% | +6.7 |
| 5 | 44.4% | 61.1% | +16.7 |
| 6 | 42.8% | 60.5% | +17.8 |
| mean | 46.3% | 57.6% | +11.3 (ahead in 7/7) |
