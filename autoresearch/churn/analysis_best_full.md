## Calibration (10 bins of predicted P(churn))
- 2019-10-22: mean pred 0.551 vs actual 0.584; ECE 0.0333; Brier 0.1889
- 2019-12-17: mean pred 0.577 vs actual 0.604; ECE 0.0279; Brier 0.1842
- 2020-02-11: mean pred 0.594 vs actual 0.634; ECE 0.0416; Brier 0.1892
- 2020-04-07: mean pred 0.635 vs actual 0.632; ECE 0.0050; Brier 0.1875
- 2020-06-02: mean pred 0.627 vs actual 0.556; ECE 0.0713; Brier 0.1967
- 2020-07-28: mean pred 0.579 vs actual 0.606; ECE 0.0272; Brier 0.1832

Reliability table, 2020-07-28:

| bin | n | mean pred | actual |
|---|---|---|---|
| 0.0-0.1 | 26480 | 0.059 | 0.069 |
| 0.1-0.2 | 39888 | 0.151 | 0.191 |
| 0.2-0.3 | 50527 | 0.252 | 0.295 |
| 0.3-0.4 | 64285 | 0.352 | 0.389 |
| 0.4-0.5 | 81638 | 0.452 | 0.486 |
| 0.5-0.6 | 90129 | 0.550 | 0.577 |
| 0.6-0.7 | 100380 | 0.651 | 0.669 |
| 0.7-0.8 | 115393 | 0.751 | 0.771 |
| 0.8-0.9 | 128146 | 0.850 | 0.878 |
| 0.9-1.0 | 36716 | 0.928 | 0.942 |

## Segments (AP, base rate, share of customers), pooled over windows
| segment | share | churn rate | AP model | AP BG/NBD | ROC-AUC model | mean pred |
|---|---|---|---|---|---|---|
| new (tenure < 180d) | 0.265 | 0.817 | 0.9119 | 0.8923 | 0.7252 | 0.807 |
| established (tenure >= 180d) | 0.735 | 0.526 | 0.7336 | 0.7194 | 0.7357 | 0.516 |
| one purchase day in 365d | 0.227 | 0.863 | 0.9187 | 0.8857 | 0.6527 | 0.855 |
| 2-4 purchase days | 0.342 | 0.699 | 0.7858 | 0.7615 | 0.6193 | 0.688 |
| 5-11 purchase days | 0.311 | 0.464 | 0.5660 | 0.5518 | 0.6143 | 0.454 |
| loyal (12+ purchase days) | 0.120 | 0.194 | 0.3181 | 0.3046 | 0.6753 | 0.192 |
| top 20% trailing spend | 0.200 | 0.349 | 0.6259 | 0.6031 | 0.7577 | 0.342 |
| age < 30 | 0.458 | 0.591 | 0.8082 | 0.7871 | 0.7586 | 0.585 |
| age 30-49 | 0.307 | 0.603 | 0.8319 | 0.8092 | 0.7781 | 0.593 |
| age 50+ | 0.228 | 0.621 | 0.8474 | 0.8231 | 0.7850 | 0.608 |

## Who to target: share of the lost value captured when contacting the top k% of the whole base
Lost value of a customer = churned x trailing-180-day spend x 56/180 (the harness definition).
Also: next-56-day spend of the contacted group that is *not* lost (customers who buy anyway).

Columns: share of all lost value in the top k% of the base; `ws` = the harness worth_saving (share of the top-20%-spend segment's lost value in its top 10%); `fwd` = share of the *next-56-day spend of the segment's buyers* that the same 10% holds (contacting people who would buy anyway).

| rule | top 5% | top 10% | top 20% | ws | fwd | churn rate top 10% |
|---|---|---|---|---|---|---|
| random | 0.050 | 0.099 | 0.199 | 0.0988 | 0.101 | 0.602 |
| P(churn) | 0.035 | 0.071 | 0.149 | 0.1842 | 0.035 | 0.922 |
| trailing spend | 0.141 | 0.254 | 0.435 | 0.1414 | 0.256 | 0.282 |
| P(churn) x trailing spend | 0.207 | 0.328 | 0.500 | 0.2514 | 0.096 | 0.548 |
| P(churn) x predicted value | 0.130 | 0.221 | 0.363 | 0.1457 | 0.189 | 0.326 |

## Value model: money calibration (predicted vs actual 56-day spend, x100 price units)
| window | sum pred / sum actual | top-decile pred share | top-decile actual share | Spearman |
|---|---|---|---|---|
| 2019-10-22 | 1.208 | 0.400 | 0.395 | 0.4700 |
| 2019-12-17 | 1.234 | 0.398 | 0.378 | 0.4612 |
| 2020-02-11 | 0.929 | 0.378 | 0.394 | 0.4473 |
| 2020-04-07 | 0.842 | 0.405 | 0.376 | 0.4369 |
| 2020-06-02 | 0.893 | 0.386 | 0.357 | 0.4622 |
| 2020-07-28 | 1.034 | 0.366 | 0.408 | 0.4763 |

## Error analysis: confident mistakes, pooled over windows

### 2020-06-02 (n=710347, churn 0.556)
| group | n | recency med | purchase days 365 med | tenure med | trailing spend med | age med |
|---|---|---|---|---|---|---|
| all | 710347 | 54 | 4 | 498 | 14.4 | 30 |
| confident churn, but bought (p>0.85, y=0) | 11562 | 98 | 1 | 115 | 6.1 | 34 |
| confident stay, but churned (p<0.35, y=1) | 13071 | 15 | 12 | 594 | 54.3 | 31 |
| correct churn (p>0.85, y=1) | 93299 | 103 | 1 | 115 | 6.1 | 37 |
| correct stay (p<0.35, y=0) | 75601 | 11 | 15 | 600 | 62.4 | 31 |

Churn rate by decile of P(churn) (1 = highest): 0.91, 0.83, 0.75, 0.68, 0.61, 0.54, 0.46, 0.38, 0.28, 0.13

### 2020-07-28 (n=733582, churn 0.606)
| group | n | recency med | purchase days 365 med | tenure med | trailing spend med | age med |
|---|---|---|---|---|---|---|
| all | 733582 | 42 | 3 | 542 | 15.3 | 30 |
| confident churn, but bought (p>0.85, y=0) | 8325 | 99 | 1 | 110 | 6.8 | 35 |
| confident stay, but churned (p<0.35, y=1) | 35382 | 19 | 10 | 649 | 36.1 | 30 |
| correct churn (p>0.85, y=1) | 92230 | 107 | 1 | 114 | 6.8 | 37 |
| correct stay (p<0.35, y=0) | 111673 | 16 | 12 | 654 | 49.5 | 30 |

Churn rate by decile of P(churn) (1 = highest): 0.93, 0.87, 0.81, 0.74, 0.67, 0.60, 0.53, 0.44, 0.33, 0.15

