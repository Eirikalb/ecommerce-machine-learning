# C80: markdown elasticity by department (H&M)

22,448 first markdowns (≥ 10% below the running full price for two weeks, after ≥ 4 weeks on sale; online sales), median depth 22%, median 3 units in the two weeks before. Difference in differences against uncut articles of the same department, weeks −2..−1 vs +1..+2 (the cut week itself is left out: a cut can only be seen in a week with a sale, so counting that week would add at least one unit to every 'after' by construction).

**Pooled elasticity -1.36** (90% interval -1.39 to -1.32); the notebook's event study (weeks 0–3 vs −1, fixed effects): −1.06.

Robustness of the pooled value: smoothing +1 instead of +0.5 -1.27; only events with 5+ units in the two weeks before -0.86; the notebook's transform: log(1 + weekly units) -1.19. With one or two units a week, log(1 + units) compresses proportional changes (1 → 2 units counts as +0.41 instead of +0.69), which pulls the notebook's estimate towards zero.

## Departments (258 with ≥ 5 events)

Between-department spread τ = 0.65 around -1.35. Elastic (shrunk |e| > 1.5): 89 departments (23 with the 90% interval beyond −1.5); inelastic (|e| < 1): 76 (16 with the interval above −1). Departments with ≥ 30 events: 199.

| department | events | raw elasticity (s.e.) | shrunk, 90% interval |
|---|---|---|---|
| Baby Girl Knitwear (Baby/Children) | 29 | -5.31 (0.61) | **-3.46** [-4.20, -2.73] |
| Knitwear (Menswear) | 57 | -3.89 (0.44) | **-3.09** [-3.69, -2.48] |
| Knitwear (Ladieswear) | 62 | -3.20 (0.51) | **-2.49** [-3.15, -1.83] |
| Knitwear (Ladieswear) | 161 | -2.72 (0.30) | **-2.48** [-2.93, -2.04] |
| Denim trousers (Menswear) | 79 | -2.72 (0.31) | **-2.47** [-2.93, -2.00] |
| Kids Boy Knitwear (Baby/Children) | 58 | -3.07 (0.53) | **-2.38** [-3.06, -1.70] |
| Blouse (Ladieswear) | 363 | -2.35 (0.11) | **-2.33** [-2.50, -2.15] |
| Baby Girl Woven (Baby/Children) | 73 | -2.78 (0.48) | **-2.27** [-2.91, -1.63] |
| Kids Girl Knitwear (Baby/Children) | 111 | -2.52 (0.34) | **-2.27** [-2.76, -1.77] |
| Kids Boy Jersey Fancy (Baby/Children) | 376 | -2.31 (0.16) | **-2.25** [-2.51, -1.99] |
| Swimwear (Ladieswear) | 711 | -0.33 (0.08) | **-0.35** [-0.48, -0.21] |
| Hair Accessories (Ladieswear) | 75 | 0.27 (0.49) | **-0.32** [-0.97, 0.33] |
| Sneakers big girl inactive from s2 (Baby/Children) | 8 | 0.17 (0.45) | **-0.32** [-0.93, 0.29] |
| Underwear Jersey (Menswear) | 35 | 2.18 (1.01) | **-0.30** [-1.21, 0.60] |
| UW (Divided) | 34 | 0.56 (0.58) | **-0.27** [-0.98, 0.44] |
| Bags (Divided) | 43 | 0.74 (0.61) | **-0.24** [-0.97, 0.50] |
| Dress-up Boys (Baby/Children) | 19 | 0.79 (0.60) | **-0.18** [-0.91, 0.54] |
| Functional Lingerie (Ladieswear) | 42 | 0.75 (0.48) | **0.03** [-0.61, 0.66] |
| Casual Lingerie (Ladieswear) | 94 | 1.00 (0.39) | **0.39** [-0.16, 0.94] |
| Equatorial (Divided) | 14 | 1.04 (0.30) | **0.63** [0.18, 1.08] |

(The 10 most and the 10 least elastic departments after shrinkage.)

## Price bands (quartiles of the article's full price)

| band | events | median depth | elasticity, 90% interval |
|---|---|---|---|
| lowest quarter | 2,938 | 20% | -1.21 [-1.32, -1.09] |
| second | 7,758 | 23% | -1.27 [-1.32, -1.21] |
| third | 4,370 | 25% | -1.38 [-1.46, -1.30] |
| highest quarter | 7,382 | 25% | -1.50 [-1.56, -1.44] |

## Depth of the cut

| depth | events | elasticity, 90% interval |
|---|---|---|
| 10%–20% | 6,564 | 0.10 [-0.10, 0.29] |
| 20%–35% | 8,173 | -0.72 [-0.80, -0.64] |
| 35%–50% | 3,955 | -2.06 [-2.12, -1.99] |
| 50%–100% | 3,752 | -1.29 [-1.33, -1.24] |
