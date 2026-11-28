# C80: markdown elasticity by department (Villoid replica)

8,195 first markdowns (≥ 10% below the running full price for two weeks, after ≥ 4 weeks on sale; online sales), median depth 25%, median 0 units in the two weeks before. Difference in differences against uncut articles of the same department, weeks −2..−1 vs +1..+2 (the cut week itself is left out: a cut can only be seen in a week with a sale, so counting that week would add at least one unit to every 'after' by construction).

**Pooled elasticity -1.55** (90% interval -1.60 to -1.51); the notebook's event study (weeks 0–3 vs −1, fixed effects): −1.06.

Robustness of the pooled value: smoothing +1 instead of +0.5 -1.32; only events with 5+ units in the two weeks before 1.99; the notebook's transform: log(1 + weekly units) -1.13. With one or two units a week, log(1 + units) compresses proportional changes (1 → 2 units counts as +0.41 instead of +0.69), which pulls the notebook's estimate towards zero.

## Departments (112 with ≥ 5 events)

Between-department spread τ = 0.43 around -1.50. Elastic (shrunk |e| > 1.5): 48 departments (10 with the 90% interval beyond −1.5); inelastic (|e| < 1): 9 (2 with the interval above −1). Departments with ≥ 30 events: 71.

| department | events | raw elasticity (s.e.) | shrunk, 90% interval |
|---|---|---|---|
| Nightwear (Ladieswear) | 88 | -2.73 (0.32) | **-2.29** [-2.71, -1.87] |
| Skirt (Ladieswear) | 83 | -2.58 (0.30) | **-2.21** [-2.62, -1.81] |
| Campaigns (Ladieswear) | 27 | -3.45 (0.60) | **-2.15** [-2.73, -1.58] |
| Tops Fancy Jersey (Divided) | 277 | -2.03 (0.13) | **-1.99** [-2.19, -1.79] |
| Blouse (Ladieswear) | 308 | -1.98 (0.13) | **-1.94** [-2.14, -1.73] |
| Young Girl Denim (Baby/Children) | 5 | -3.03 (0.70) | **-1.91** [-2.51, -1.31] |
| Men Sport Woven (Sport) | 5 | -2.22 (0.40) | **-1.88** [-2.36, -1.40] |
| Knitwear (Ladieswear) | 196 | -1.98 (0.23) | **-1.87** [-2.20, -1.54] |
| Dress (Ladieswear) | 103 | -1.98 (0.23) | **-1.87** [-2.21, -1.54] |
| Dress (Ladieswear) | 239 | -1.91 (0.15) | **-1.86** [-2.10, -1.63] |
| Basic 1 (Divided) | 215 | -0.92 (0.19) | **-1.01** [-1.29, -0.73] |
| Jersey Occasion (Ladieswear) | 24 | -0.57 (0.37) | **-0.96** [-1.42, -0.50] |
| Denim shorts (Menswear) | 10 | -0.47 (0.39) | **-0.93** [-1.41, -0.46] |
| Woven bottoms (Ladieswear) | 35 | -0.52 (0.34) | **-0.89** [-1.33, -0.46] |
| Jersey Fancy (Menswear) | 16 | 0.53 (0.59) | **-0.80** [-1.37, -0.23] |
| Other items (Ladieswear) | 10 | -0.47 (0.28) | **-0.77** [-1.15, -0.39] |
| UW (Divided) | 12 | -0.61 (0.18) | **-0.74** [-1.01, -0.47] |
| Trouser (Menswear) | 8 | 0.09 (0.42) | **-0.69** [-1.18, -0.19] |
| Knitwear (Menswear) | 6 | 2.19 (0.66) | **-0.40** [-0.99, 0.19] |
| Outdoor/Blazers DS (Divided) | 8 | 2.30 (0.55) | **-0.05** [-0.61, 0.50] |

(The 10 most and the 10 least elastic departments after shrinkage.)

## Price bands (quartiles of the article's full price)

| band | events | median depth | elasticity, 90% interval |
|---|---|---|---|
| lowest quarter | 1,716 | 20% | -1.61 [-1.72, -1.49] |
| second | 2,086 | 23% | -1.55 [-1.63, -1.46] |
| third | 2,344 | 25% | -1.55 [-1.64, -1.46] |
| highest quarter | 2,049 | 33% | -1.54 [-1.62, -1.46] |

## Depth of the cut

| depth | events | elasticity, 90% interval |
|---|---|---|
| 10%–20% | 2,318 | -1.74 [-2.03, -1.45] |
| 20%–35% | 2,677 | -1.32 [-1.46, -1.18] |
| 35%–50% | 1,615 | -1.91 [-1.99, -1.82] |
| 50%–100% | 1,584 | -1.44 [-1.50, -1.39] |
