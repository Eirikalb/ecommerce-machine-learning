# E73: decomposing the P&L gain (online 5%; 90% pre-buy; % of max gross margin, mean of 7 windows)

| lead time | variant | naive | model | gain (points) |
|---|---|---|---|---|
| 2 weeks | base | 52.8% | 55.9% | +3.2 |
| 2 weeks | poisson | 52.8% | 56.3% | +3.5 |
| 2 weeks | integer | 52.6% | 55.8% | +3.3 |
| 2 weeks | oracle allocation (ceiling) | – | 100.0% | +47.2 vs naive; model reaches 7% of the possible gain |
| 4 weeks | base | 52.8% | 55.7% | +2.9 |
| 4 weeks | poisson | 52.8% | 56.3% | +3.5 |
| 4 weeks | integer | 52.6% | 55.6% | +3.0 |
| 4 weeks | oracle allocation (ceiling) | – | 100.0% | +47.2 vs naive; model reaches 6% of the possible gain |
