# E28: the model's edge at a smaller retailer's volume (E18a, seed 0, 7 windows)

Customers kept at random (all their purchases); model retrained and scored on each sample with the harness rule (departments with >= 30 test launches).

| customers kept | transactions | scored launches / window | departments | median day 1-3 units | no sale on day 1 | median weeks 2-8 units | naive score | model score | edge | windows up | W=0 units | model W1 winners caught | naive W1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2% | 0.64M | 2051 | 40 | 1 | 0% | 3 | 0.400 | 0.505 | +0.104 | 7/7 | 0.383 | 0.208 | 0.128 |
| 5% | 1.6M | 2418 | 47 | 1 | 0% | 5 | 0.451 | 0.547 | +0.096 | 7/7 | 0.411 | 0.216 | 0.130 |
| 20% | 6.4M | 3037 | 59 | 1 | 0% | 12 | 0.492 | 0.593 | +0.101 | 6/7 | 0.440 | 0.247 | 0.148 |
| 100% | 31.8M | 3334 | 64 | 3 | 0% | 47 | 0.532 | 0.618 | +0.086 | 6/7 | 0.436 | 0.264 | 0.177 |
