# E52 / E54 / E55 (seed 0, 7 windows; W=0 forecast = merged E49 model)

## E52. Mix of drop-ship / consignment departments

Drop-ship departments: everything ordered after 2 days, arriving for week 2, unsold units returned at 0.32 (0.8 of cost). Other departments: 90% pre-buy, 4-week lead time, outlet 0.20.

| share of departments on drop-ship terms | naive | model | gain (points) | windows model ahead |
|---|---|---|---|---|
| 0% | 57.3% | 61.3% | +4.1 | 7/7 |
| 20% | 56.9% | 63.0% | +6.1 | 7/7 |
| 40% | 55.4% | 64.4% | +9.0 | 7/7 |
| 60% | 55.7% | 66.0% | +10.3 | 7/7 |
| 100% | 54.7% | 68.7% | +14.0 | 7/7 |

## E54. Buy-depth cap on the model's pre-buy (x the department's average buy per product)

| lead time | pre-buy | naive | model, no cap | cap 2x | cap 1.5x |
|---|---|---|---|---|---|
| 2 weeks | 50% | 56.7% | 62.1% | 62.1% | 62.1% |
| 2 weeks | 70% | 58.2% | 62.3% | 62.3% | 62.3% |
| 4 weeks | 90% | 57.3% | 61.3% | 61.4% | 61.4% |

## E55. Reorder sized by the model, with and without a confidence gate

| lead time | pre-buy | fixed reorder volume (E47) | model-sized, ungated | model-sized, gated by P10 > stock left |
|---|---|---|---|---|
| 2 weeks | 50% | 62.1% | 60.6% | 55.5% |
| 2 weeks | 70% | 62.3% | 62.2% | 57.4% |
| 2 weeks | 90% | 61.5% | 63.5% | 60.1% |
| 4 weeks | 50% | 57.2% | 54.9% | 54.0% |
| 4 weeks | 70% | 60.7% | 59.7% | 58.7% |
| 4 weeks | 90% | 61.3% | 62.4% | 61.5% |
