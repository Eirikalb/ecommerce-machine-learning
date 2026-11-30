# E34: newsvendor value of the calibrated forecast ranges (decision after 2 days of sales; 7 windows, seed 0)

Profit as % of the maximum gross margin (every unit of weeks 2-8 demand stocked exactly). Margin 1 per unit sold, cost (1 - CR) / CR per unit left over.

| critical ratio | policy | profit, % of max | sell-through | demand served | windows ahead of naive_prop |
|---|---|---|---|---|---|
| 0.5 | newsvendor | 41.1% | 73% | 64% | 7/7 |
| 0.5 | model_prop | 41.9% | 74% | 65% | 7/7 |
| 0.5 | naive_prop | 21.3% | 62% | 54% | – |
| 0.5 | p50 | 41.1% | 73% | 64% | 7/7 |
| 0.6 | newsvendor | 49.1% | 69% | 70% | 7/7 |
| 0.6 | model_prop | 49.6% | 69% | 71% | 7/7 |
| 0.6 | naive_prop | 30.3% | 58% | 59% | – |
| 0.6 | p50 | 48.9% | 73% | 64% | 7/7 |
| 0.7 | newsvendor | 57.4% | 63% | 76% | 7/7 |
| 0.7 | model_prop | 57.8% | 63% | 77% | 7/7 |
| 0.7 | naive_prop | 39.6% | 53% | 64% | – |
| 0.7 | p50 | 54.4% | 73% | 64% | 7/7 |

Per window, profit % of max at CR 0.6:

| policy | w0 | w1 | w2 | w3 | w4 | w5 | w6 |
|---|---|---|---|---|---|---|---|
| newsvendor | 53.8 | 47.3 | 48.4 | 51.1 | 44.6 | 50.5 | 48.4 |
| model_prop | 54.6 | 47.3 | 49.3 | 51.6 | 45.0 | 51.6 | 48.5 |
| naive_prop | 28.2 | 30.0 | 34.6 | 37.9 | 32.1 | 26.6 | 21.5 |
| p50 | 52.6 | 44.8 | 46.0 | 51.5 | 45.5 | 51.6 | 50.8 |
