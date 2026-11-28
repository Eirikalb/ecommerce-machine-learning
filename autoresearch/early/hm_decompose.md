# E73: decomposing the P&L gain (full H&M; 90% pre-buy; % of max gross margin, mean of 7 windows)

| lead time | variant | naive | model | gain (points) |
|---|---|---|---|---|
| 2 weeks | base | 57.3% | 60.5% | +3.2 |
| 2 weeks | poisson | 57.3% | 60.8% | +3.5 |
| 2 weeks | integer | 57.3% | 60.5% | +3.2 |
| 2 weeks | oracle allocation (ceiling) | – | 100.0% | +42.7 vs naive; model reaches 7% of the possible gain |
| 4 weeks | base | 57.3% | 60.3% | +3.0 |
| 4 weeks | poisson | 57.3% | 60.8% | +3.5 |
| 4 weeks | integer | 57.3% | 60.3% | +3.0 |
| 4 weeks | oracle allocation (ceiling) | – | 100.0% | +42.7 vs naive; model reaches 7% of the possible gain |
