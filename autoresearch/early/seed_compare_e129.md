# E120: photos-only vs default over 4 seeds (7 rolling windows, full H&M)

| seed | photos-only | default | difference | windows photos-only ahead |
|---|---|---|---|---|
| 0 | 0.6206 | 0.6210 | -0.0005 | 3/7 |
| 1 | 0.6188 | 0.6219 | -0.0031 | 4/7 |
| 2 | 0.6142 | 0.6184 | -0.0042 | 4/7 |
| 3 | 0.6201 | 0.6164 | +0.0038 | 5/7 |
| **mean** | **0.6184** | **0.6194** | **-0.0010** (95% t-interval over windows -0.0124 to +0.0104) | 4/7 windows on the seed mean |

| window | photos-only (seed mean) | default | difference |
|---|---|---|---|
| 2019-06-01..2019-08-01 | 0.6278 | 0.6442 | -0.0164 |
| 2019-08-01..2019-10-01 | 0.6403 | 0.6426 | -0.0022 |
| 2019-10-01..2019-12-01 | 0.6012 | 0.6203 | -0.0191 |
| 2019-12-01..2020-02-01 | 0.6480 | 0.6412 | +0.0068 |
| 2020-02-01..2020-04-01 | 0.5746 | 0.5635 | +0.0110 |
| 2020-04-01..2020-06-01 | 0.6317 | 0.6214 | +0.0103 |
| 2020-06-01..2020-08-01 | 0.6053 | 0.6028 | +0.0025 |

W=0 units captured, seed means: photos-only 0.5236 (0.5305, 0.5182, 0.5193, 0.5264); default 0.4830 (0.5221, 0.4357, 0.4357, 0.5386). The default rows for seeds 1 and 2 come from commits whose W=0 model predates E43/E49, so only seeds 0 and 3 compare W=0 like for like.
