# E44 / E45: how robust is the operating P&L gain? (E18a, seed 0, 7 windows)

Base (CR 0.6, salvage 0.20, markdown 33%, elasticity -1.06): naive rules 46.3%, model rules 57.6% of the maximum gross margin, gap +11.3 points (7/7 windows).

## E44. One assumption at a time (gap = model rules - naive rules, points of max gross margin)

| assumption | low value | gap at low | high value | gap at high | swing |
|---|---|---|---|---|---|
| critical ratio (model stock) | 0.5 | +8.4 (6/7) | 0.8 | +12.8 (7/7) | 4.4 |
| outlet salvage | 0.1 | +12.6 (7/7) | 0.4 | +8.5 (5/7) | 4.1 |
| markdown depth | 0.2 | +12.1 (7/7) | 0.5 | +10.1 (7/7) | 2.0 |
| elasticity | -0.6 | +11.3 (7/7) | -1.6 | +11.2 (7/7) | 0.0 |

All 16 corner combinations: smallest gap +1.8 points at CR, salvage, depth, elasticity = (0.5, 0.4, 0.5, -1.6) (5/7 windows).

## E45. Supplier lead time: reorder decided after 2 days, arriving L weeks later

| pre-launch buy | lead time L (weeks after the decision) | no reorder | naive reorder | model reorder | model - naive (points) | windows model ahead |
|---|---|---|---|---|---|---|
| 70% | 0 | 47.6% | 57.4% | 61.2% | +3.7 | 7/7 |
| 70% | 2 | 47.6% | 56.6% | 59.8% | +3.2 | 7/7 |
| 70% | 4 | 47.6% | 54.1% | 56.3% | +2.2 | 7/7 |
| 70% | 6 | 47.6% | 50.0% | 50.8% | +0.8 | 7/7 |
| 0% | 0 | 0.0% | 44.6% | 59.8% | +15.2 | 7/7 |
| 0% | 2 | 0.0% | 31.9% | 42.7% | +10.9 | 7/7 |
| 0% | 4 | 0.0% | 19.1% | 25.6% | +6.5 | 7/7 |
| 0% | 6 | 0.0% | 6.4% | 8.5% | +2.2 | 7/7 |
