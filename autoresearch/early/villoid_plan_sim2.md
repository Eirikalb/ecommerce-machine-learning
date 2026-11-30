# E52 / E54 / E55 (seed 0, 7 windows; W=0 forecast = merged E49 model)

## E52. Mix of drop-ship / consignment departments

Drop-ship departments: everything ordered after 2 days, arriving for week 2, unsold units returned at 0.32 (0.8 of cost). Other departments: 90% pre-buy, 4-week lead time, outlet 0.20.

| share of departments on drop-ship terms | naive | model | gain (points) | windows model ahead |
|---|---|---|---|---|
| 0% | 47.8% | 50.8% | +3.0 | 7/7 |
| 20% | 48.6% | 52.2% | +3.5 | 7/7 |
| 40% | 49.7% | 53.8% | +4.0 | 7/7 |
| 60% | 50.9% | 55.4% | +4.5 | 7/7 |
| 100% | 52.6% | 58.1% | +5.5 | 7/7 |

## E54. Buy-depth cap on the model's pre-buy (x the department's average buy per product)

| lead time | pre-buy | naive | model, no cap | cap 2x | cap 1.5x |
|---|---|---|---|---|---|
| 2 weeks | 50% | 47.3% | 50.9% | 50.9% | 50.9% |
| 2 weeks | 70% | 47.8% | 51.1% | 51.1% | 51.1% |
| 4 weeks | 90% | 47.8% | 50.8% | 50.9% | 50.9% |

## E55. Reorder sized by the model, with and without a confidence gate

| lead time | pre-buy | fixed reorder volume (E47) | model-sized, ungated | model-sized, gated by P10 > stock left |
|---|---|---|---|---|
| 2 weeks | 50% | 50.9% | 52.2% | 37.2% |
| 2 weeks | 70% | 51.1% | 52.6% | 43.2% |
| 2 weeks | 90% | 50.8% | 53.3% | 48.2% |
| 4 weeks | 50% | 48.3% | 48.3% | 39.9% |
| 4 weeks | 70% | 50.6% | 51.2% | 44.9% |
| 4 weeks | 90% | 50.8% | 52.8% | 48.9% |
