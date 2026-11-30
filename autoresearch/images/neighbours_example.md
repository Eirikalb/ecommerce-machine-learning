# Visual neighbours: buyer-facing format (E23)

For each new launch, the five most similar earlier launches by photo (same department, other products, outcome complete before the forecast date) and how they sold. It explains the photo part of the forecast in the buyer's own terms. Example from the public H&M data, window starting 2019-10-01, department Knitwear; the new launch's actual sales are shown because this is a backtest.

## Dinara (Green)

**Looks like these five past launches, which sold a median of 892 units in weeks 2-8** (department median 342; neighbour score +1.70: their mean log sales vs the department). Actual: 1952 units.

| Past launch | Colour | Launched | Units weeks 2-8 | Photo similarity |
|---|---|---|---|---|
| Flirt mini | Beige | Jul 2019 | 1771 | 0.92 |
| Peg | Greenish Khaki | Jul 2019 | 811 | 0.91 |
| Chip | Beige | Dec 2018 | 1655 | 0.90 |
| Cinderella 1 | Dark Beige | Dec 2018 | 647 | 0.90 |
| Peg fineknit | Dark Beige | Jul 2019 | 892 | 0.90 |

## Kenza (Black)

**Looks like these five past launches, which sold a median of 347 units in weeks 2-8** (department median 342; neighbour score +0.95: their mean log sales vs the department). Actual: 207 units.

| Past launch | Colour | Launched | Units weeks 2-8 | Photo similarity |
|---|---|---|---|---|
| Chip | Grey | Nov 2018 | 332 | 0.91 |
| Disco | Dark Beige | Jan 2019 | 477 | 0.89 |
| Peg | Grey | Jul 2019 | 327 | 0.88 |
| Flirt mini | Beige | Jul 2019 | 1771 | 0.87 |
| Barley | Beige | Aug 2019 | 347 | 0.86 |

## Bisbee (Red)

**Looks like these five past launches, which sold a median of 129 units in weeks 2-8** (department median 342; neighbour score -1.15: their mean log sales vs the department). Actual: 165 units.

| Past launch | Colour | Launched | Units weeks 2-8 | Photo similarity |
|---|---|---|---|---|
| Pudding | Red | Nov 2018 | 9 | 0.89 |
| Womans best friend | Red | Nov 2018 | 3 | 0.88 |
| Ivy | Off White | Nov 2018 | 512 | 0.83 |
| Dee | Grey | Nov 2018 | 129 | 0.81 |
| Bama(1) | Dark Beige | Jul 2019 | 335 | 0.79 |

**How to read it.** Higher neighbour sales suggest a safer bet. A spread-out set of neighbours (one hit, four misses) says the look is uncertain. Each past product appears once, in its most similar colour.

**What it is for.** On its own the neighbour score ranks about as well as the ridge photo score and below the photo network. It adds to the network when the two are blended (E23), but inside the full model, which also knows the earlier colours, the text and the price, it added nothing (E11a). So show the neighbours next to the forecast as its explanation, not as a second forecast.
