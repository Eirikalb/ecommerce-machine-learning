# E73: decomposing the P&L gain (Villoid replica (online, 2%); 90% pre-buy; % of max gross margin, mean of 7 windows)

| lead time | variant | naive | model | gain (points) |
|---|---|---|---|---|
| 2 weeks | base | 47.8% | 50.3% | +2.5 |
| 2 weeks | poisson | 47.8% | 50.8% | +3.0 |
| 2 weeks | integer | 47.5% | 50.0% | +2.5 |
| 2 weeks | Poisson vs log-normal, model | | | +0.48 (better in 7/7 windows) |
| 2 weeks | oracle allocation (ceiling) | – | 100.0% | +52.2 vs naive; model reaches 5% of the possible gain |
| 4 weeks | base | 47.8% | 50.2% | +2.4 |
| 4 weeks | poisson | 47.8% | 50.8% | +3.0 |
| 4 weeks | integer | 47.5% | 49.8% | +2.3 |
| 4 weeks | Poisson vs log-normal, model | | | +0.63 (better in 7/7 windows) |
| 4 weeks | oracle allocation (ceiling) | – | 100.0% | +52.2 vs naive; model reaches 5% of the possible gain |
