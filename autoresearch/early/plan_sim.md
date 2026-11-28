# E47-E50: pre-buy share, pre-buy rules, pre-launch model variants, open-to-buy (seed 0, 7 windows)

Price 1, cost 0.40, outlet 0.20; each department buys exactly its weeks 2-8 demand; a share f before launch, the rest after 2 days of sales arriving L weeks later. Gross margin as % of the best possible.

## E47. How much to buy before launch

| lead time | rules | f = 30% | 50% | 70% | 90% | 100% (no reorder) | best f | margin at best |
|---|---|---|---|---|---|---|---|---|
| 2 weeks | naive | 52.2% | 56.7% | 58.2% | 57.3% | 55.8% | 70% | 58.2% |
| 2 weeks | model | 61.4% | 61.9% | 61.8% | 60.5% | 58.0% | 50% | 61.9% |
| 4 weeks | naive | 42.1% | 52.3% | 57.1% | 57.3% | 55.8% | 90% | 57.3% |
| 4 weeks | model | 49.0% | 56.7% | 60.1% | 60.3% | 58.0% | 90% | 60.3% |

Lead time 2 weeks: naive is best at f = 70% (58.2%), the model at f = 50% (61.9%): **+3.7 points** at each one's best.

Lead time 4 weeks: naive is best at f = 90% (57.3%), the model at f = 90% (60.3%): **+3.0 points** at each one's best.

## E48. Pre-buy rule (model reorders, lead time 2 and 4 weeks)

| lead time | f | equal (department average) | W=0 forecast-proportional | W=0 newsvendor quantile (CR 0.6) |
|---|---|---|---|---|
| 2 weeks | 50% | 61.7% | 61.9% | 62.1% |
| 2 weeks | 70% | 60.5% | 61.8% | 61.8% |
| 2 weeks | 90% | 58.3% | 60.5% | 60.6% |
| 4 weeks | 50% | 56.2% | 56.7% | 57.1% |
| 4 weeks | 70% | 59.1% | 60.1% | 60.3% |
| 4 weeks | 90% | 58.2% | 60.3% | 60.5% |

## E49. Pre-launch (W=0) model variants

| W=0 model | units captured | top-10% winner rate | windows up vs E43 (units) |
|---|---|---|---|
| E43 (merged) | 0.4935 | 0.2146 | – |
| + launch price | 0.5159 | 0.2253 | 5/7 |
| + season-matched weights x2 | 0.4929 | 0.2097 | 2/7 |
| + both | 0.5222 | 0.2209 | 6/7 |

## E50. Open-to-buy across departments (windows 2-6, all bought before launch)

Budget = total weeks 2-8 demand of the scored departments; within a department the budget is split by the W=0 forecast in every case.

| allocation across departments | gross margin, % of max | windows ahead of last year |
|---|---|---|
| last year's department shares | 52.4% | – |
| W=0 forecast | 55.2% | 5/5 |
| equal per launch (no department plan) | 28.5% | 0/5 |
| perfect (actual demand) | 58.0% | 5/5 |
