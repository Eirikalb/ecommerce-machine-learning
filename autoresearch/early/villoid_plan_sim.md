# E47-E50: pre-buy share, pre-buy rules, pre-launch model variants, open-to-buy (seed 0, 7 windows)

Price 1, cost 0.40, outlet 0.20; each department buys exactly its weeks 2-8 demand; a share f before launch, the rest after 2 days of sales arriving L weeks later. Gross margin as % of the best possible.

## E47. How much to buy before launch

| lead time | rules | f = 30% | 50% | 70% | 90% | 100% (no reorder) | best f | margin at best |
|---|---|---|---|---|---|---|---|---|
| 2 weeks | naive | 45.9% | 47.3% | 47.8% | 47.8% | 47.6% | 90% | 47.8% |
| 2 weeks | model | 50.4% | 50.9% | 51.1% | 50.8% | 49.8% | 70% | 51.1% |
| 4 weeks | naive | 38.5% | 45.5% | 47.7% | 47.8% | 47.6% | 90% | 47.8% |
| 4 weeks | model | 41.9% | 48.4% | 50.6% | 50.8% | 49.8% | 90% | 50.8% |

Lead time 2 weeks: naive is best at f = 90% (47.8%), the model at f = 70% (51.1%): **+3.3 points** at each one's best.

Lead time 4 weeks: naive is best at f = 90% (47.8%), the model at f = 90% (50.8%): **+3.0 points** at each one's best.

## E48. Pre-buy rule (model reorders, lead time 2 and 4 weeks)

| lead time | f | equal (department average) | W=0 forecast-proportional | W=0 newsvendor quantile (CR 0.6) |
|---|---|---|---|---|
| 2 weeks | 50% | 50.6% | 50.9% | 50.9% |
| 2 weeks | 70% | 50.4% | 51.1% | 51.1% |
| 2 weeks | 90% | 49.1% | 50.8% | 51.0% |
| 4 weeks | 50% | 47.6% | 48.4% | 48.6% |
| 4 weeks | 70% | 49.9% | 50.6% | 50.8% |
| 4 weeks | 90% | 49.1% | 50.8% | 51.0% |

## E49. Pre-launch (W=0) model variants

| W=0 model | units captured | top-10% winner rate | windows up vs E43 (units) |
|---|---|---|---|
| E43 (merged) | 0.4490 | 0.1736 | – |
| + launch price | 0.4490 | 0.1736 | 0/7 |
| + season-matched weights x2 | 0.4449 | 0.1689 | 2/7 |
| + both | 0.4449 | 0.1689 | 2/7 |

## E50. Open-to-buy across departments (windows 2-6, all bought before launch)

Budget = total weeks 2-8 demand of the scored departments; within a department the budget is split by the W=0 forecast in every case.

| allocation across departments | gross margin, % of max | windows ahead of last year |
|---|---|---|
| last year's department shares | 44.0% | – |
| W=0 forecast | 47.2% | 5/5 |
| equal per launch (no department plan) | 36.5% | 0/5 |
| perfect (actual demand) | 50.6% | 5/5 |
