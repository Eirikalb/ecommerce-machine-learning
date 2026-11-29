# E52 / E54 / E55 (seed 0, 7 windows; W=0 forecast = merged E49 model)

## E52. Mix of drop-ship / consignment departments

Drop-ship departments: everything ordered after 2 days, arriving for week 2, unsold units returned at 0.32 (0.8 of cost). Other departments: 90% pre-buy, 4-week lead time, outlet 0.20.

| share of departments on drop-ship terms | naive | model | gain (points) | windows model ahead |
|---|---|---|---|---|
| 0% | 47.8% | 50.4% | +2.6 | 7/7 |
| 20% | 48.6% | 51.8% | +3.1 | 7/7 |
| 40% | 49.7% | 53.4% | +3.7 | 7/7 |
| 60% | 50.9% | 54.9% | +4.0 | 7/7 |
| 100% | 52.6% | 57.6% | +5.0 | 7/7 |

## E54. Buy-depth cap on the model's pre-buy (x the department's average buy per product)

| lead time | pre-buy | naive | model, no cap | cap 2x | cap 1.5x |
|---|---|---|---|---|---|
| 2 weeks | 50% | 47.3% | 50.3% | 50.3% | 50.3% |
| 2 weeks | 70% | 47.8% | 50.6% | 50.6% | 50.6% |
| 4 weeks | 90% | 47.8% | 50.4% | 50.6% | 50.7% |

## E55. Reorder sized by the model, with and without a confidence gate

| lead time | pre-buy | fixed reorder volume (E47) | model-sized, ungated | model-sized, gated by P10 > stock left |
|---|---|---|---|---|
| 2 weeks | 50% | 50.3% | 51.6% | 35.8% |
| 2 weeks | 70% | 50.6% | 52.0% | 42.6% |
| 2 weeks | 90% | 50.5% | 52.8% | 47.8% |
| 4 weeks | 50% | 47.9% | 47.9% | 39.0% |
| 4 weeks | 70% | 50.1% | 50.8% | 44.2% |
| 4 weeks | 90% | 50.4% | 52.4% | 48.4% |
