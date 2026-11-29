# E131: kept changes under candidate keep rules (no use of the Aug 2020 holdout)

Gain = new minus old, per window, averaged over the seeds. BAR = the current rule (seed-mean gain >= +0.004, no more than 2 of 7 windows down). LATE = gain on the mean of the last two windows (Apr-Jul 2020), first 2 seeds. WIN5 = at least 5 of 7 windows up, first 2 seeds. SEEDS = each of the first 2 seeds clears BAR alone. Simplifications (simp) pass a rule if they lose no more than 0.002 (WIN5: no more than 2 windows down, or a mean gain >= 0).

| change | kind | metric | seeds | gain (per seed) | windows down | windows up (2 seeds) | first 5 windows | last 2 windows | BAR | LATE | WIN5 | SEEDS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E6b | simp | score | 1 | +0.0014 (+0.0014) | 3/7 | 4/7 | +0.0009 | +0.0027 | pass | pass | pass | – |
| E6c | simp | score | 1 | +0.0011 (+0.0011) | 4/7 | 3/7 | +0.0016 | -0.0001 | pass | pass | pass | – |
| E7c | add | score | 2 | +0.0016 (+0.0042 / -0.0011) | 2/7 | 5/7 | -0.0000 | +0.0056 | **reject** | pass | pass | **reject** |
| C1 | add | score | 2 | +0.0043 (+0.0029 / +0.0057) | 3/7 | 4/7 | +0.0065 | -0.0011 | **reject** | **reject** | **reject** | **reject** |
| I1 | add | score | 2 | +0.0095 (+0.0106 / +0.0084) | 2/7 | 5/7 | +0.0028 | +0.0264 | pass | pass | pass | **reject** |
| E18a | add | score | 4 | +0.0053 (+0.0055 / +0.0086 / +0.0001 / +0.0069) | 0/7 | 7/7 | +0.0072 | +0.0066 | pass | pass | pass | **reject** |
| E36 | simp | score | 3 | +0.0026 (+0.0029 / +0.0011 / +0.0040) | 4/7 | 5/7 | +0.0024 | +0.0009 | pass | pass | pass | pass |
| E43 | add | w0_uc | 1 | +0.0578 (+0.0578) | 1/7 | 6/7 | +0.0617 | +0.0481 | pass | pass | pass | – |
| E49 | add | w0_uc | 1 | +0.0287 (+0.0287) | 1/7 | 6/7 | +0.0313 | +0.0221 | pass | pass | pass | – |
| E117 | add | score | 4 | +0.0108 (+0.0032 / +0.0117 / +0.0188 / +0.0094) | 1/7 | 6/7 | +0.0056 | +0.0122 | pass | pass | pass | **reject** |
| E117-photo-part | add | score | 4 | -0.0010 (-0.0005 / -0.0031 / -0.0042 / +0.0038) | 3/7 | 2/7 | -0.0034 | +0.0023 | **reject** | pass | **reject** | **reject** |
| E117-network-part | add | score | 4 | +0.0118 (+0.0037 / +0.0148 / +0.0230 / +0.0056) | 0/7 | 7/7 | +0.0090 | +0.0098 | pass | pass | pass | **reject** |
| h35:E7c | add | score | 1 | +0.0030 (+0.0030) | 2/7 | 5/7 | +0.0009 | +0.0082 | **reject** | pass | pass | – |
| h35:C1 | add | score | 1 | +0.0057 (+0.0057) | 2/7 | 5/7 | +0.0099 | -0.0047 | pass | **reject** | pass | – |
| h35:I1 | add | score | 2 | +0.0058 (+0.0015 / +0.0100) | 2/7 | 5/7 | +0.0064 | +0.0043 | pass | pass | pass | **reject** |
| h35:E18a | add | score | 2 | +0.0008 (+0.0015 / +0.0001) | 4/7 | 3/7 | -0.0020 | +0.0077 | **reject** | pass | **reject** | **reject** |
| h35:E36 | simp | score | 2 | +0.0048 (+0.0077 / +0.0020) | 2/7 | 5/7 | +0.0069 | -0.0003 | pass | pass | pass | pass |
| h35:E43 | add | w0_uc | 1 | +0.0762 (+0.0762) | 0/7 | 7/7 | +0.0939 | +0.0321 | pass | pass | pass | – |
| h35:E49 | add | w0_uc | 1 | +0.0264 (+0.0264) | 1/7 | 6/7 | +0.0258 | +0.0280 | pass | pass | pass | – |
| h35:E117 | add | score | 2 | +0.0051 (+0.0037 / +0.0064) | 4/7 | 3/7 | +0.0011 | +0.0150 | **reject** | pass | **reject** | **reject** |
| h35:E117-photo-part | add | score | 2 | -0.0014 (-0.0002 / -0.0026) | 4/7 | 3/7 | -0.0046 | +0.0066 | **reject** | pass | **reject** | **reject** |
| h35:E117-network-part | add | score | 2 | +0.0065 (+0.0039 / +0.0090) | 2/7 | 5/7 | +0.0057 | +0.0084 | pass | pass | pass | **reject** |

Per-window gains (seed mean, windows Jun-Jul 2019 ... Jun-Jul 2020):

| change | gains |
|---|---|
| E6b | +0.011 -0.009 +0.004 -0.005 +0.004 +0.007 -0.002 |
| E6c | -0.003 +0.008 -0.001 +0.015 -0.010 -0.004 +0.004 |
| E7c | +0.009 -0.004 +0.005 -0.015 +0.004 +0.005 +0.006 |
| C1 | -0.001 +0.007 +0.010 +0.020 -0.004 -0.002 +0.000 |
| I1 | -0.001 -0.004 +0.000 +0.002 +0.017 +0.037 +0.016 |
| E18a | +0.001 +0.007 +0.013 +0.005 +0.003 +0.003 +0.005 |
| E36 | +0.011 +0.025 +0.020 -0.005 -0.027 -0.003 -0.002 |
| E43 | +0.042 +0.099 +0.026 +0.147 -0.004 +0.019 +0.077 |
| E49 | +0.042 -0.028 +0.046 +0.037 +0.059 +0.031 +0.013 |
| E117 | -0.003 +0.003 +0.007 +0.013 +0.019 +0.027 +0.009 |
| E117-photo-part | -0.016 -0.002 -0.019 +0.007 +0.011 +0.010 +0.002 |
| E117-network-part | +0.013 +0.006 +0.026 +0.006 +0.008 +0.016 +0.007 |
| h35:E7c | +0.010 -0.035 +0.016 -0.005 +0.018 +0.010 +0.006 |
| h35:C1 | -0.005 +0.019 +0.012 +0.021 +0.003 +0.010 -0.020 |
| h35:I1 | +0.008 +0.009 +0.004 -0.008 +0.019 +0.019 -0.011 |
| h35:E18a | +0.009 -0.002 -0.006 -0.002 -0.009 +0.012 +0.003 |
| h35:E36 | -0.021 +0.011 +0.024 +0.004 +0.016 -0.008 +0.007 |
| h35:E43 | +0.091 +0.143 +0.032 +0.117 +0.086 +0.007 +0.058 |
| h35:E49 | +0.025 +0.002 +0.057 +0.047 -0.001 +0.029 +0.027 |
| h35:E117 | +0.032 -0.010 -0.017 -0.006 +0.006 -0.001 +0.031 |
| h35:E117-photo-part | -0.006 -0.010 -0.001 -0.009 +0.003 +0.000 +0.013 |
| h35:E117-network-part | +0.038 +0.000 -0.015 +0.003 +0.003 -0.001 +0.018 |
