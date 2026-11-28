# E52 / E54 / E55 (seed 0, 7 windows; W=0 forecast = merged E49 model)

## E52. Mix of drop-ship / consignment departments

Drop-ship departments: everything ordered after 2 days, arriving for week 2, unsold units returned at 0.32 (0.8 of cost). Other departments: 90% pre-buy, 4-week lead time, outlet 0.20.

| share of departments on drop-ship terms | naive | model | gain (points) | windows model ahead |
|---|---|---|---|---|
| 0% | 47.8% | 50.1% | +2.3 | 6/7 |
| 20% | 48.6% | 51.7% | +3.1 | 7/7 |
| 40% | 49.7% | 53.4% | +3.6 | 7/7 |
| 60% | 50.9% | 55.0% | +4.1 | 7/7 |
| 100% | 52.6% | 57.9% | +5.3 | 7/7 |

## E54. Buy-depth cap on the model's pre-buy (x the department's average buy per product)

| lead time | pre-buy | naive | model, no cap | cap 2x | cap 1.5x |
|---|---|---|---|---|---|
| 2 weeks | 50% | 47.3% | 47.8% | 47.8% | 47.8% |
| 2 weeks | 70% | 47.8% | 48.7% | 48.7% | 48.6% |
| 4 weeks | 90% | 47.8% | 50.1% | 50.2% | 50.2% |

## E55. Reorder sized by the model, with and without a confidence gate

| lead time | pre-buy | fixed reorder volume (E47) | model-sized, ungated | model-sized, gated by P10 > stock left |
|---|---|---|---|---|
| 2 weeks | 50% | 47.8% | 46.5% | 36.8% |
| 2 weeks | 70% | 48.7% | 48.5% | 43.0% |
| 2 weeks | 90% | 50.3% | 50.7% | 48.0% |
| 4 weeks | 50% | 44.5% | 43.8% | 39.2% |
| 4 weeks | 70% | 47.5% | 47.4% | 44.3% |
| 4 weeks | 90% | 50.1% | 50.3% | 48.4% |
