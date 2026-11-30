# E120: rule-model vs default over 4 seeds (7 rolling windows, full H&M)

| seed | rule-model | default | difference | windows rule-model ahead |
|---|---|---|---|---|
| 0 | 0.6201 | 0.6210 | -0.0009 | 4/7 |
| 1 | 0.6169 | 0.6219 | -0.0049 | 3/7 |
| 2 | 0.6164 | 0.6184 | -0.0019 | 3/7 |
| 3 | 0.6168 | 0.6164 | +0.0004 | 4/7 |
| **mean** | **0.6176** | **0.6194** | **-0.0019** (95% t-interval over windows -0.0086 to +0.0049) | 3/7 windows on the seed mean |

| window | rule-model (seed mean) | default | difference |
|---|---|---|---|
| 2019-06-01..2019-08-01 | 0.6385 | 0.6442 | -0.0057 |
| 2019-08-01..2019-10-01 | 0.6365 | 0.6426 | -0.0061 |
| 2019-10-01..2019-12-01 | 0.6245 | 0.6203 | +0.0042 |
| 2019-12-01..2020-02-01 | 0.6441 | 0.6412 | +0.0029 |
| 2020-02-01..2020-04-01 | 0.5595 | 0.5635 | -0.0040 |
| 2020-04-01..2020-06-01 | 0.6297 | 0.6214 | +0.0083 |
| 2020-06-01..2020-08-01 | 0.5901 | 0.6028 | -0.0127 |

W=0 units captured, seed means: rule-model 0.5308 (0.5221, 0.5346, 0.5280, 0.5386); default 0.4830 (0.5221, 0.4357, 0.4357, 0.5386). The default rows for seeds 1 and 2 come from commits whose W=0 model predates E43/E49, so only seeds 0 and 3 compare W=0 like for like.
