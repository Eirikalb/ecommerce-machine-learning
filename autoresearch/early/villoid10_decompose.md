# E73: decomposing the P&L gain (online 10%; 90% pre-buy; % of max gross margin, mean of 7 windows)

| lead time | variant | naive | model | gain (points) |
|---|---|---|---|---|
| 2 weeks | base | 54.9% | 58.2% | +3.3 |
| 2 weeks | poisson | 54.9% | 58.8% | +3.9 |
| 2 weeks | integer | 54.9% | 58.2% | +3.3 |
| 2 weeks | oracle allocation (ceiling) | – | 100.0% | +45.1 vs naive; model reaches 7% of the possible gain |
| 4 weeks | base | 54.9% | 58.0% | +3.1 |
| 4 weeks | poisson | 54.9% | 58.8% | +3.9 |
| 4 weeks | integer | 54.9% | 58.0% | +3.2 |
| 4 weeks | oracle allocation (ceiling) | – | 100.0% | +45.1 vs naive; model reaches 7% of the possible gain |
