# E30: forecast ranges for weeks 2-8 units (E18a features, LightGBM quantile, seed 0, 7 windows)

| forecast | share below P10 (target 10%) | below P50 (50%) | below P90 (90%) | inside P10-P90 (80%) | pinball P10 | P50 | P90 | mean pinball vs no model | median P90/P10 (units+1) |
|---|---|---|---|---|---|---|---|---|---|
| W=1 | 17.3% | 57.5% | 88.4% | 71.1% | 14.8 | 47.8 | 31.9 | -9% | 7.4x |
| W=2 | 17.2% | 56.8% | 88.3% | 71.2% | 14.5 | 46.1 | 30.4 | -12% | 6.9x |
| no model (dept range) | 5.3% | 51.5% | 91.5% | 86.3% | 14.9 | 52.2 | 36.6 | +0% | 24.6x |

P10-P90 coverage at W=1 per window: 74%, 70%, 71%, 73%, 69%, 69%, 71%

Calibrated (leave-one-window-out shift of P10 down / P90 up in log space):

| forecast | a (P10 down) | b (P90 up) | below P10 | below P90 | inside P10-P90 | pinball P10 | P90 | median P90/P10 |
|---|---|---|---|---|---|---|---|---|
| W=1 calibrated | +0.38 | +0.07 | 10.0% | 90.0% | 80.0% | 14.1 | 31.6 | 11.5x |
| W=2 calibrated | +0.34 | +0.08 | 9.9% | 90.1% | 80.2% | 13.8 | 30.3 | 10.5x |
