# E105b: early markdown of predicted losers (Villoid replica, 5 samples x 7 windows)

Assumptions: price 1, cost 0.40, outlet 0.20 after week 8 (flat), or the churn lookup's value per unit. Weeks 2-8 units are full-price demand, spread over weeks 2-8 like each launch's own weekly sales on the replica (E105b; day-14 rules see week-2 sales; weekly counts match the dump's total for 100% of launches, the rest even), capped by stock. A cut of depth d multiplies demand by (1 - d)^e until week 8: e = -1.55 (churn C80, 8,195 first markdowns on this replica, median depth 25%; 25% cut -> x1.56), e = -1.06 as a sensitivity (x1.36). The extra demand is new, not taken from other launches. Stock (E47 rules, 2-week reorders) does not react to the cut. Flags: 30% of each department with the lowest day-2 (day-3) forecast or units, random tie-break; the dumps hold forecasts to day 3, not day 7. Ranges are the min-max of the per-sample 7-window means.

## Main setting: 25% cut from life week 3 (day 14), e = -1.55, model stock rule, flat valuation

| who is cut | margin, % of max | vs no early markdown (points) | windows better than none | units left for outlet, % of stock | full-price margin of the cut launches, % of max |
|---|---|---|---|---|---|
| no early markdown | 49.4% (49.1-49.9) |  |  | 37.9% | 0.0% |
| model bottom 30%, day 2 | 47.3% (46.9-47.8) | -2.14 (-2.20 to -2.06) | 0/35 | 36.9% | 19.3% |
| counting bottom 30%, day 2 | 46.3% (45.9-46.8) | -3.16 (-3.24 to -3.08) | 0/35 | 35.9% | 27.2% |
| model bottom 30%, day 3 | 47.3% (47.0-47.8) | -2.10 (-2.14 to -2.06) | 0/35 | 36.8% | 18.8% |
| counting bottom 30%, day 3 | 46.3% (46.0-46.8) | -3.13 (-3.20 to -3.05) | 0/35 | 35.9% | 26.2% |
| model: most stock per forecast unit, day 2 | 46.1% (45.7-46.6) | -3.32 (-3.39 to -3.24) | 0/35 | 35.8% | 27.9% |
| counting: most stock per 2-day unit | 44.9% (44.6-45.3) | -4.54 (-4.63 to -4.36) | 0/35 | 34.5% | 37.5% |
| true bottom 30% (upper bound) | 49.6% (49.2-50.1) | +0.16 (+0.15 to +0.17) | 35/35 | 36.5% | 3.7% |
| model: stock above 1.5x the day-2 forecast | 49.3% (48.9-49.7) | -0.16 (-0.21 to -0.14) | 0/35 | 37.8% | 1.3% |
| cut exactly where it pays (upper bound) | 50.4% (50.1-50.9) | +1.00 (+0.99 to +1.01) | 35/35 | 32.0% | 14.0% |
| day 14 sell-through: stock > 1.5x projected from week-2 sales | 45.6% (45.2-46.0) | -3.86 (-3.95 to -3.72) | 0/35 | 33.2% | 25.6% |
| day 14: stock > 1.5x projected, half week-2 sales, half model forecast | 46.5% (46.0-46.9) | -2.95 (-3.06 to -2.85) | 0/35 | 34.0% | 20.0% |

## Model flags against counting flags, every setting

Points of margin (% of max) vs no early markdown; last columns: model bottom 30% minus counting bottom 30% (day 2) and windows where the model's flags beat the counting flags.

| stock rule | valuation | setting | model bottom 30% | counting bottom 30% | model minus counting | windows | true bottom 30% | stock above 1.5x forecast | cut exactly where it pays |
|---|---|---|---|---|---|---|---|---|---|
| model | flat | main: 25% cut from week 3, e -1.55 | -2.14 (-2.20 to -2.06) | -3.16 (-3.24 to -3.08) | +1.02 (+0.94 to +1.17) | 35/35 | +0.16 (+0.15 to +0.17) | -0.16 (-0.21 to -0.14) | +1.00 (+0.99 to +1.01) |
| model | flat | e -1.06 | -2.40 (-2.45 to -2.33) | -3.71 (-3.78 to -3.63) | +1.30 (+1.22 to +1.45) | 35/35 | -0.31 (-0.33 to -0.30) | -0.19 (-0.23 to -0.17) | +0.00 (+0.00 to +0.00) |
| model | flat | 33% cut | -3.00 (-3.08 to -2.89) | -4.52 (-4.61 to -4.40) | +1.52 (+1.40 to +1.72) | 35/35 | +0.14 (+0.11 to +0.16) | -0.24 (-0.29 to -0.20) | +0.94 (+0.93 to +0.95) |
| model | flat | cut from week 5 | -0.95 (-0.98 to -0.93) | -1.37 (-1.42 to -1.29) | +0.41 (+0.36 to +0.49) | 35/35 | +0.12 (+0.11 to +0.12) | -0.07 (-0.09 to -0.06) | +0.73 (+0.72 to +0.74) |
| model | lookup | main: 25% cut from week 3, e -1.55 | -1.86 (-1.95 to -1.81) | -2.58 (-2.65 to -2.52) | +0.72 (+0.64 to +0.83) | 35/35 | +0.31 (+0.30 to +0.33) | -0.12 (-0.15 to -0.11) | +1.58 (+1.56 to +1.59) |
| model | lookup | e -1.06 | -2.15 (-2.23 to -2.11) | -3.14 (-3.20 to -3.09) | +0.99 (+0.93 to +1.09) | 35/35 | -0.17 (-0.18 to -0.17) | -0.15 (-0.17 to -0.14) | +0.00 (+0.00 to +0.00) |
| model | lookup | 33% cut | -2.62 (-2.74 to -2.56) | -3.72 (-3.80 to -3.64) | +1.09 (+1.00 to +1.24) | 35/35 | +0.37 (+0.35 to +0.40) | -0.18 (-0.21 to -0.16) | +1.68 (+1.65 to +1.70) |
| model | lookup | cut from week 5 | -0.81 (-0.83 to -0.78) | -1.07 (-1.12 to -0.99) | +0.26 (+0.19 to +0.30) | 33/35 | +0.21 (+0.19 to +0.22) | -0.05 (-0.06 to -0.04) | +1.14 (+1.12 to +1.17) |
| naive | flat | main: 25% cut from week 3, e -1.55 | -2.14 (-2.22 to -2.06) | -2.98 (-3.06 to -2.89) | +0.84 (+0.71 to +1.00) | 35/35 | +0.28 (+0.27 to +0.29) | -1.28 (-1.34 to -1.26) | +0.97 (+0.96 to +0.99) |
| naive | flat | e -1.06 | -2.78 (-2.85 to -2.69) | -3.57 (-3.62 to -3.49) | +0.79 (+0.67 to +0.94) | 35/35 | -0.26 (-0.26 to -0.25) | -1.74 (-1.80 to -1.72) | +0.00 (+0.00 to +0.00) |
| naive | flat | 33% cut | -3.19 (-3.30 to -3.06) | -4.29 (-4.40 to -4.16) | +1.10 (+0.94 to +1.34) | 35/35 | +0.34 (+0.34 to +0.35) | -1.94 (-2.00 to -1.91) | +0.92 (+0.91 to +0.94) |
| naive | flat | cut from week 5 | -0.89 (-0.92 to -0.85) | -1.20 (-1.25 to -1.17) | +0.31 (+0.25 to +0.36) | 34/35 | +0.17 (+0.16 to +0.17) | -0.53 (-0.58 to -0.47) | +0.65 (+0.65 to +0.67) |
| naive | lookup | main: 25% cut from week 3, e -1.55 | -1.67 (-1.76 to -1.63) | -2.40 (-2.50 to -2.33) | +0.73 (+0.65 to +0.87) | 35/35 | +0.45 (+0.44 to +0.45) | -0.96 (-1.02 to -0.90) | +1.59 (+1.55 to +1.64) |
| naive | lookup | e -1.06 | -2.37 (-2.46 to -2.32) | -3.02 (-3.10 to -2.96) | +0.65 (+0.55 to +0.77) | 35/35 | -0.11 (-0.11 to -0.11) | -1.47 (-1.51 to -1.41) | +0.00 (+0.00 to +0.00) |
| naive | lookup | 33% cut | -2.53 (-2.65 to -2.47) | -3.49 (-3.63 to -3.39) | +0.96 (+0.85 to +1.16) | 35/35 | +0.60 (+0.59 to +0.62) | -1.49 (-1.56 to -1.42) | +1.69 (+1.67 to +1.73) |
| naive | lookup | cut from week 5 | -0.63 (-0.66 to -0.58) | -0.92 (-0.98 to -0.89) | +0.29 (+0.26 to +0.32) | 34/35 | +0.27 (+0.25 to +0.28) | -0.35 (-0.40 to -0.30) | +1.06 (+1.05 to +1.10) |

## Whole rule sets (flat valuation, main markdown setting)

| rules | margin, % of max |
|---|---|
| counting stock, no early markdown | 47.5% (47.2-47.8) |
| counting stock + counting flags cut | 44.5% (44.2-44.9) |
| model stock, no early markdown | 49.4% (49.1-49.9) |
| model stock + model flags cut | 47.3% (46.9-47.8) |

## When H&M itself first cuts these launches (sales prices, all samples pooled)

| launches | n | first cut by life week 8 | first cut by week 26 | median life week of first cut |
|---|---|---|---|---|
| all scored | 91015 | 11% | 22% | 8 |
| model bottom 30% (day 2) | 27220 | 10% | 20% | 8 |
| counting bottom 30% (day 2) | 27220 | 11% | 23% | 8 |
| true bottom 30% | 27220 | 3% | 14% | 11 |
| not in the true bottom 30% | 63795 | 14% | 25% | 8 |
