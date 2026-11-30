# E105: early markdown of predicted losers (Villoid replica, 5 samples x 7 windows)

Assumptions: price 1, cost 0.40, outlet 0.20 after week 8 (flat), or the churn lookup's value per unit. Weeks 2-8 units are full-price demand, even over 7 weeks, capped by stock. A cut of depth d multiplies demand by (1 - d)^e until week 8: e = -1.55 (churn C80, 8,195 first markdowns on this replica, median depth 25%; 25% cut -> x1.56), e = -1.06 as a sensitivity (x1.36). The extra demand is new, not taken from other launches. Stock (E47 rules, 2-week reorders) does not react to the cut. Flags: 30% of each department with the lowest day-2 (day-3) forecast or units, random tie-break; the dumps hold forecasts to day 3, not day 7. Ranges are the min-max of the per-sample 7-window means.

## Main setting: 25% cut from life week 3 (day 14), e = -1.55, model stock rule, flat valuation

| who is cut | margin, % of max | vs no early markdown (points) | windows better than none | units left for outlet, % of stock | full-price margin of the cut launches, % of max |
|---|---|---|---|---|---|
| no early markdown | 50.9% (50.6-51.3) |  |  | 36.8% | 0.0% |
| model bottom 30%, day 2 | 48.8% (48.3-49.2) | -2.19 (-2.23 to -2.15) | 0/35 | 35.7% | 19.3% |
| counting bottom 30%, day 2 | 47.6% (47.3-48.1) | -3.32 (-3.46 to -3.22) | 0/35 | 34.5% | 27.2% |
| model bottom 30%, day 3 | 48.8% (48.4-49.2) | -2.14 (-2.17 to -2.09) | 0/35 | 35.6% | 18.8% |
| counting bottom 30%, day 3 | 47.7% (47.4-48.1) | -3.24 (-3.27 to -3.18) | 0/35 | 34.6% | 26.2% |
| model: most stock per forecast unit, day 2 | 47.4% (47.1-47.8) | -3.52 (-3.54 to -3.48) | 0/35 | 34.4% | 27.9% |
| counting: most stock per 2-day unit | 46.0% (45.7-46.4) | -4.91 (-5.04 to -4.74) | 0/35 | 33.1% | 37.5% |
| true bottom 30% (upper bound) | 51.2% (50.8-51.6) | +0.21 (+0.20 to +0.22) | 35/35 | 35.2% | 3.7% |
| model: stock above 1.5x the day-2 forecast | 50.8% (50.4-51.2) | -0.18 (-0.20 to -0.15) | 0/35 | 36.7% | 1.3% |
| cut exactly where it pays (upper bound) | 52.1% (51.7-52.5) | +1.14 (+1.13 to +1.14) | 35/35 | 30.0% | 14.3% |

## Model flags against counting flags, every setting

Points of margin (% of max) vs no early markdown; last columns: model bottom 30% minus counting bottom 30% (day 2) and windows where the model's flags beat the counting flags.

| stock rule | valuation | setting | model bottom 30% | counting bottom 30% | model minus counting | windows | true bottom 30% | stock above 1.5x forecast | cut exactly where it pays |
|---|---|---|---|---|---|---|---|---|---|
| model | flat | main: 25% cut from week 3, e -1.55 | -2.19 (-2.23 to -2.15) | -3.32 (-3.46 to -3.22) | +1.13 (+1.03 to +1.31) | 35/35 | +0.21 (+0.20 to +0.22) | -0.18 (-0.20 to -0.15) | +1.14 (+1.13 to +1.14) |
| model | flat | e -1.06 | -2.50 (-2.53 to -2.46) | -3.93 (-4.06 to -3.85) | +1.44 (+1.34 to +1.60) | 35/35 | -0.33 (-0.33 to -0.32) | -0.21 (-0.23 to -0.18) | +0.00 (+0.00 to +0.00) |
| model | flat | 33% cut | -3.08 (-3.14 to -3.01) | -4.75 (-4.93 to -4.62) | +1.67 (+1.53 to +1.92) | 35/35 | +0.21 (+0.18 to +0.24) | -0.25 (-0.29 to -0.22) | +1.10 (+1.08 to +1.12) |
| model | flat | cut from week 5 | -0.74 (-0.76 to -0.71) | -1.17 (-1.22 to -1.12) | +0.43 (+0.40 to +0.50) | 35/35 | +0.16 (+0.15 to +0.16) | -0.07 (-0.08 to -0.06) | +0.92 (+0.91 to +0.93) |
| model | lookup | main: 25% cut from week 3, e -1.55 | -1.88 (-1.95 to -1.84) | -2.68 (-2.78 to -2.60) | +0.79 (+0.71 to +0.92) | 35/35 | +0.38 (+0.36 to +0.40) | -0.13 (-0.14 to -0.12) | +1.80 (+1.79 to +1.82) |
| model | lookup | e -1.06 | -2.22 (-2.28 to -2.19) | -3.30 (-3.39 to -3.24) | +1.08 (+1.02 to +1.19) | 35/35 | -0.17 (-0.18 to -0.17) | -0.16 (-0.17 to -0.15) | +0.00 (+0.00 to +0.00) |
| model | lookup | 33% cut | -2.67 (-2.77 to -2.60) | -3.86 (-3.99 to -3.76) | +1.19 (+1.09 to +1.37) | 35/35 | +0.46 (+0.43 to +0.51) | -0.19 (-0.21 to -0.18) | +1.95 (+1.91 to +1.98) |
| model | lookup | cut from week 5 | -0.57 (-0.60 to -0.54) | -0.83 (-0.86 to -0.80) | +0.26 (+0.22 to +0.30) | 35/35 | +0.27 (+0.26 to +0.28) | -0.05 (-0.05 to -0.04) | +1.44 (+1.42 to +1.47) |
| naive | flat | main: 25% cut from week 3, e -1.55 | -2.28 (-2.37 to -2.22) | -3.19 (-3.32 to -3.08) | +0.90 (+0.73 to +1.07) | 35/35 | +0.31 (+0.30 to +0.31) | -1.38 (-1.45 to -1.31) | +1.08 (+1.06 to +1.11) |
| naive | flat | e -1.06 | -3.00 (-3.06 to -2.93) | -3.83 (-3.94 to -3.75) | +0.84 (+0.69 to +0.99) | 35/35 | -0.28 (-0.28 to -0.27) | -1.89 (-1.97 to -1.83) | +0.00 (+0.00 to +0.00) |
| naive | flat | 33% cut | -3.40 (-3.51 to -3.32) | -4.58 (-4.75 to -4.44) | +1.18 (+0.97 to +1.41) | 35/35 | +0.38 (+0.37 to +0.39) | -2.09 (-2.17 to -2.01) | +1.04 (+1.03 to +1.06) |
| naive | flat | cut from week 5 | -0.82 (-0.87 to -0.79) | -1.06 (-1.12 to -1.00) | +0.24 (+0.16 to +0.30) | 33/35 | +0.21 (+0.20 to +0.21) | -0.50 (-0.54 to -0.47) | +0.87 (+0.85 to +0.89) |
| naive | lookup | main: 25% cut from week 3, e -1.55 | -1.77 (-1.87 to -1.69) | -2.55 (-2.68 to -2.46) | +0.78 (+0.67 to +0.90) | 35/35 | +0.49 (+0.48 to +0.49) | -1.03 (-1.10 to -0.94) | +1.76 (+1.73 to +1.81) |
| naive | lookup | e -1.06 | -2.55 (-2.64 to -2.47) | -3.23 (-3.34 to -3.15) | +0.68 (+0.57 to +0.79) | 35/35 | -0.12 (-0.12 to -0.12) | -1.59 (-1.65 to -1.50) | +0.00 (+0.00 to +0.00) |
| naive | lookup | 33% cut | -2.69 (-2.82 to -2.60) | -3.70 (-3.87 to -3.57) | +1.01 (+0.88 to +1.19) | 35/35 | +0.66 (+0.65 to +0.67) | -1.60 (-1.69 to -1.48) | +1.89 (+1.86 to +1.93) |
| naive | lookup | cut from week 5 | -0.52 (-0.57 to -0.48) | -0.73 (-0.80 to -0.69) | +0.21 (+0.15 to +0.27) | 33/35 | +0.32 (+0.32 to +0.33) | -0.29 (-0.35 to -0.24) | +1.40 (+1.36 to +1.44) |

## Whole rule sets (flat valuation, main markdown setting)

| rules | margin, % of max |
|---|---|
| counting stock, no early markdown | 47.7% (47.4-48.0) |
| counting stock + counting flags cut | 44.5% (44.2-45.0) |
| model stock, no early markdown | 50.9% (50.6-51.3) |
| model stock + model flags cut | 48.8% (48.3-49.2) |

## When H&M itself first cuts these launches (sales prices, all samples pooled)

| launches | n | first cut by life week 8 | first cut by week 26 | median life week of first cut |
|---|---|---|---|---|
| all scored | 91015 | 11% | 22% | 8 |
| model bottom 30% (day 2) | 27220 | 10% | 20% | 8 |
| counting bottom 30% (day 2) | 27220 | 11% | 23% | 8 |
| true bottom 30% | 27220 | 3% | 14% | 11 |
| not in the true bottom 30% | 63795 | 14% | 25% | 8 |
