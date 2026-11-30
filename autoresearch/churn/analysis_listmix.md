# C135: who ends up on the value list (aggregates only)

Share of the active base, of the value at risk (churners' trailing spend over the 56-day window) and of the value list, per group. A group is flagged when the list contacts it more than twice, or less than half, as often as its share of the base. **list / value** near 1 means the skew follows who holds the value at risk; far from 1 means the ranking itself leans.

**Villoid replica, the C112 year** (cadence (a): 5% every 4 weeks, 28-day cap; 5 samples pooled, the ratio's range over the samples in brackets; online only, so no channel dimension):

| dimension | group | share of the base | share of the value at risk | share of the list | list / base | list / value | flag |
|---|---|---|---|---|---|---|---|
| age | < 25 | 25.2% | 19.9% | 14.5% | 0.57 (0.56–0.61) | 0.73 |  |
| age | 25–39 | 38.2% | 44.7% | 51.9% | 1.36 (1.33–1.38) | 1.16 |  |
| age | 40–59 | 30.3% | 30.2% | 29.8% | 0.98 (0.95–1.00) | 0.99 |  |
| age | 60+ | 5.6% | 4.7% | 3.4% | 0.61 (0.58–0.69) | 0.74 |  |
| age | missing | 0.7% | 0.5% | 0.4% | 0.61 (0.36–0.80) | 0.74 |  |
| tenure | < 13 weeks | 18.0% | 13.1% | 9.4% | 0.52 (0.49–0.57) | 0.71 |  |
| tenure | 13–26 weeks | 19.2% | 18.7% | 16.5% | 0.86 (0.83–0.90) | 0.88 |  |
| tenure | 26–52 weeks | 25.6% | 27.7% | 26.7% | 1.04 (0.98–1.09) | 0.97 |  |
| tenure | 52+ weeks | 37.2% | 40.5% | 47.4% | 1.27 (1.26–1.29) | 1.17 |  |
| postal-code size | alone (1) | 6.8% | 6.9% | 7.1% | 1.05 (0.98–1.12) | 1.03 |  |
| postal-code size | 2–5 | 48.7% | 48.7% | 48.5% | 1.00 (0.97–1.02) | 0.99 |  |
| postal-code size | 6–20 | 38.2% | 38.7% | 39.4% | 1.03 (1.01–1.06) | 1.02 |  |
| postal-code size | 21+ | 3.5% | 3.6% | 3.9% | 1.12 (0.98–1.26) | 1.07 |  |
| postal-code size | placeholder code | 2.9% | 1.9% | 1.0% | 0.36 (0.29–0.41) | 0.54 | **under-contacted** |

**Full H&M, the best model's 5% list at the six test dates** (pooled):

| dimension | group | share of the base | share of the value at risk | share of the list | list / base | list / value | flag |
|---|---|---|---|---|---|---|---|
| age | < 25 | 26.2% | 20.8% | 13.7% | 0.52 | 0.66 |  |
| age | 25–39 | 36.1% | 41.7% | 51.7% | 1.43 | 1.24 |  |
| age | 40–59 | 30.9% | 31.6% | 30.4% | 0.98 | 0.96 |  |
| age | 60+ | 6.0% | 5.2% | 3.8% | 0.64 | 0.73 |  |
| age | missing | 0.7% | 0.6% | 0.5% | 0.67 | 0.77 |  |
| tenure | < 13 weeks | 12.6% | 9.9% | 7.0% | 0.55 | 0.71 |  |
| tenure | 13–26 weeks | 14.2% | 14.5% | 15.1% | 1.06 | 1.04 |  |
| tenure | 26–52 weeks | 18.7% | 19.2% | 18.2% | 0.97 | 0.95 |  |
| tenure | 52+ weeks | 54.4% | 56.4% | 59.7% | 1.10 | 1.06 |  |
| postal-code size | alone (1) | 6.6% | 6.7% | 6.8% | 1.04 | 1.02 |  |
| postal-code size | 2–5 | 47.4% | 47.9% | 48.7% | 1.03 | 1.02 |  |
| postal-code size | 6–20 | 37.6% | 38.0% | 38.7% | 1.03 | 1.02 |  |
| postal-code size | 21+ | 3.4% | 3.5% | 3.8% | 1.12 | 1.07 |  |
| postal-code size | placeholder code | 5.1% | 3.9% | 2.0% | 0.40 | 0.52 | **under-contacted** |
| online share | store only (0%) | 24.3% | 14.0% | 1.9% | 0.08 | 0.14 | **under-contacted** |
| online share | mostly store (< 50%) | 8.5% | 7.9% | 2.4% | 0.28 | 0.30 | **under-contacted** |
| online share | mostly online (50–99%) | 17.9% | 23.3% | 26.9% | 1.50 | 1.15 |  |
| online share | online only (100%) | 49.3% | 54.7% | 68.8% | 1.40 | 1.26 |  |

