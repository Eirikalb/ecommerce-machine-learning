# E88 / E89: the model's edge and H&M's store rollout (full H&M, seed 0, 7 windows)

Scored launches with a store sale in days 1-3: 28% (holding 35% of weeks 2-8 units). Online-only in days 1-3 and then a first store sale in days 7-20 ('rolled out'): 15% of launches; among department winners 28%, among the rest 14%.

| set | model | naive | edge (windows up) |
|---|---|---|---|
| all scored launches | 0.621 | 0.532 | +0.089 (6/7) |
| E88: already in stores in days 1-3 (ranked among themselves) | 0.632 | 0.604 | +0.029 (6/7) |
| E88: online-only in days 1-3 (ranked among themselves) | 0.616 | 0.518 | +0.098 (7/7) |
| E89: excluding launches later rolled out to stores | 0.633 | 0.525 | +0.108 (6/7) |
| E89: rolled-out launches' store units removed from the outcome | 0.618 | 0.508 | +0.110 (6/7) |

E89 rollout classifier (online-only in days 1-3 -> first store sale in days 7-20), AUC on test launches: 0.745 (per window 0.73, 0.73, 0.78, 0.77, 0.70, 0.76, 0.75).
