## Calibration (10 bins of predicted P(churn))
- 2019-10-22: mean pred 0.552 vs actual 0.584; ECE 0.0329; Brier 0.1891
- 2019-12-17: mean pred 0.561 vs actual 0.604; ECE 0.0430; Brier 0.1863
- 2020-02-11: mean pred 0.583 vs actual 0.634; ECE 0.0520; Brier 0.1904
- 2020-04-07: mean pred 0.631 vs actual 0.632; ECE 0.0059; Brier 0.1883
- 2020-06-02: mean pred 0.627 vs actual 0.556; ECE 0.0708; Brier 0.1968
- 2020-07-28: mean pred 0.579 vs actual 0.606; ECE 0.0269; Brier 0.1832

Reliability table, 2020-07-28:

| bin | n | mean pred | actual |
|---|---|---|---|
| 0.0-0.1 | 27439 | 0.059 | 0.073 |
| 0.1-0.2 | 39898 | 0.151 | 0.193 |
| 0.2-0.3 | 50707 | 0.252 | 0.297 |
| 0.3-0.4 | 63092 | 0.352 | 0.390 |
| 0.4-0.5 | 82841 | 0.452 | 0.488 |
| 0.5-0.6 | 90183 | 0.550 | 0.578 |
| 0.6-0.7 | 99577 | 0.651 | 0.671 |
| 0.7-0.8 | 113858 | 0.751 | 0.771 |
| 0.8-0.9 | 121205 | 0.853 | 0.873 |
| 0.9-1.0 | 44782 | 0.921 | 0.939 |

## Segments (AP, base rate, share of customers), pooled over windows
| segment | share | churn rate | AP model | AP BG/NBD | ROC-AUC model | mean pred |
|---|---|---|---|---|---|---|
| new (tenure < 180d) | 0.265 | 0.817 | 0.9052 | 0.8923 | 0.7141 | 0.804 |
| established (tenure >= 180d) | 0.735 | 0.526 | 0.7322 | 0.7194 | 0.7350 | 0.511 |
| one purchase day in 365d | 0.227 | 0.863 | 0.9113 | 0.8857 | 0.6336 | 0.854 |
| 2-4 purchase days | 0.342 | 0.699 | 0.7832 | 0.7615 | 0.6165 | 0.680 |
| 5-11 purchase days | 0.311 | 0.464 | 0.5640 | 0.5518 | 0.6132 | 0.448 |
| loyal (12+ purchase days) | 0.120 | 0.194 | 0.3165 | 0.3046 | 0.6742 | 0.190 |
| top 20% trailing spend | 0.200 | 0.349 | 0.6245 | 0.6031 | 0.7570 | 0.336 |
| age < 30 | 0.458 | 0.591 | 0.8047 | 0.7871 | 0.7574 | 0.580 |
| age 30-49 | 0.307 | 0.603 | 0.8290 | 0.8092 | 0.7770 | 0.588 |
| age 50+ | 0.228 | 0.621 | 0.8445 | 0.8231 | 0.7837 | 0.602 |

## Who to target: share of the lost value captured when contacting the top k% of the whole base
Lost value of a customer = churned x trailing-180-day spend x 56/180 (the harness definition).
Also: next-56-day spend of the contacted group that is *not* lost (customers who buy anyway).

Columns: share of all lost value in the top k% of the base; `ws` = the harness worth_saving (share of the top-20%-spend segment's lost value in its top 10%); `fwd` = share of the *next-56-day spend of the segment's buyers* that the same 10% holds (contacting people who would buy anyway).

| rule | top 5% | top 10% | top 20% | ws | fwd | churn rate top 10% |
|---|---|---|---|---|---|---|
| random | 0.050 | 0.099 | 0.199 | 0.0988 | 0.101 | 0.602 |
| P(churn) | 0.034 | 0.068 | 0.146 | 0.1832 | 0.035 | 0.915 |
| trailing spend | 0.141 | 0.254 | 0.435 | 0.1414 | 0.256 | 0.282 |
| P(churn) x trailing spend | 0.207 | 0.327 | 0.500 | 0.2504 | 0.096 | 0.548 |
| P(churn) x predicted value | 0.133 | 0.225 | 0.369 | 0.1477 | 0.187 | 0.332 |

## Value model: money calibration (predicted vs actual 56-day spend, x100 price units)
| window | sum pred / sum actual | top-decile pred share | top-decile actual share | Spearman |
|---|---|---|---|---|
| 2019-10-22 | 1.190 | 0.398 | 0.395 | 0.4695 |
| 2019-12-17 | 1.314 | 0.387 | 0.376 | 0.4511 |
| 2020-02-11 | 1.007 | 0.365 | 0.394 | 0.4396 |
| 2020-04-07 | 0.865 | 0.401 | 0.376 | 0.4329 |
| 2020-06-02 | 0.899 | 0.385 | 0.357 | 0.4623 |
| 2020-07-28 | 1.031 | 0.367 | 0.407 | 0.4768 |

## Error analysis: confident mistakes, pooled over windows

### 2020-06-02 (n=710347, churn 0.556)
| group | n | recency med | purchase days 365 med | tenure med | trailing spend med | age med |
|---|---|---|---|---|---|---|
| all | 710347 | 54 | 4 | 498 | 14.4 | 30 |
| confident churn, but bought (p>0.85, y=0) | 12666 | 93 | 1 | 105 | 5.9 | 32 |
| confident stay, but churned (p<0.35, y=1) | 13146 | 15 | 12 | 594 | 54.3 | 31 |
| correct churn (p>0.85, y=1) | 98583 | 97 | 1 | 107 | 6.1 | 35 |
| correct stay (p<0.35, y=0) | 75775 | 11 | 15 | 600 | 62.2 | 31 |

Churn rate by decile of P(churn) (1 = highest): 0.91, 0.83, 0.75, 0.68, 0.61, 0.54, 0.46, 0.38, 0.28, 0.13

### 2020-07-28 (n=733582, churn 0.606)
| group | n | recency med | purchase days 365 med | tenure med | trailing spend med | age med |
|---|---|---|---|---|---|---|
| all | 733582 | 42 | 3 | 542 | 15.3 | 30 |
| confident churn, but bought (p>0.85, y=0) | 9503 | 97 | 1 | 106 | 6.9 | 33 |
| confident stay, but churned (p<0.35, y=1) | 35523 | 20 | 10 | 649 | 35.9 | 30 |
| correct churn (p>0.85, y=1) | 100599 | 106 | 1 | 111 | 6.8 | 35 |
| correct stay (p<0.35, y=0) | 112138 | 16 | 12 | 654 | 49.4 | 30 |

Churn rate by decile of P(churn) (1 = highest): 0.93, 0.87, 0.81, 0.74, 0.67, 0.60, 0.53, 0.44, 0.33, 0.15

