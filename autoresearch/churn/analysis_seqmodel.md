# C132: a sequence model for loyal customers who stop

A GRU over each active customer's last 52 weeks (bought, spend, items, discount share, online share, departments), trained on the churn model's training cutoffs (all customers in screen mode, 100k per cutoff on full H&M), against the best gradient-boosted model (its dumps) and two logit blends. Loyal stoppers' segment: 12+ purchase days in the last year and top-20% trailing spend. Keep rule: a blend must lift the loyal segment's PR-AUC at every date without lowering the overall PR-AUC.

**screen mode (10% of customers), two dates, two GRU seeds:**

| date (seed) | loyal share / churn | GBM: AP / loyal AP | GRU | blend 0.25 | blend 0.5 |
|---|---|---|---|---|---|
| 2019-12-17 (0) | 8.8% / 16.7% | 0.8340 / 0.2874 | 0.8255 / 0.2807 | 0.8343 / 0.2923 | 0.8333 / 0.2931 |
| 2019-12-17 (1) | 8.8% / 16.7% | 0.8340 / 0.2874 | 0.8260 / 0.2849 | 0.8343 / 0.2934 | 0.8334 / 0.2955 |
| 2020-06-02 (0) | 7.7% / 12.1% | 0.8013 / 0.2100 | 0.7858 / 0.2012 | 0.8020 / 0.2124 | 0.8004 / 0.2112 |
| 2020-06-02 (1) | 7.7% / 12.1% | 0.8013 / 0.2100 | 0.7877 / 0.1974 | 0.8023 / 0.2120 | 0.8011 / 0.2100 |

- blend 0.25: loyal AP +0.0038 (up at 4/4), overall AP +0.0006 (not lower at 4/4); passes: yes.
- blend 0.5: loyal AP +0.0038 (up at 4/4), overall AP -0.0006 (not lower at 0/4); passes: no.

**full H&M, the six test dates:**

| date (seed) | loyal share / churn | GBM: AP / loyal AP | GRU | blend 0.25 | blend 0.5 |
|---|---|---|---|---|---|
| 2019-10-22 (0) | 9.0% / 14.8% | 0.8202 / 0.2527 | 0.8109 / 0.2470 | 0.8206 / 0.2545 | 0.8198 / 0.2544 |
| 2019-12-17 (0) | 8.9% / 16.9% | 0.8360 / 0.2910 | 0.8235 / 0.2745 | 0.8356 / 0.2907 | 0.8337 / 0.2875 |
| 2020-02-11 (0) | 9.0% / 20.5% | 0.8385 / 0.3222 | 0.8249 / 0.3233 | 0.8384 / 0.3261 | 0.8371 / 0.3279 |
| 2020-04-07 (0) | 8.5% / 20.4% | 0.8347 / 0.3495 | 0.8172 / 0.3366 | 0.8340 / 0.3508 | 0.8321 / 0.3492 |
| 2020-06-02 (0) | 7.7% / 12.1% | 0.8097 / 0.2352 | 0.7900 / 0.2198 | 0.8092 / 0.2368 | 0.8068 / 0.2348 |
| 2020-07-28 (0) | 7.5% / 14.0% | 0.8389 / 0.2543 | 0.8254 / 0.2380 | 0.8392 / 0.2546 | 0.8378 / 0.2525 |

- blend 0.25: loyal AP +0.0014 (up at 5/6), overall AP -0.0002 (not lower at 2/6); passes: no.
- blend 0.5: loyal AP +0.0002 (up at 2/6), overall AP -0.0018 (not lower at 0/6); passes: no.

- **Not kept.** On the 10% screen sample the 0.25 blend passes on both dates and both seeds (loyal AP about +0.004, overall +0.0005), but on full H&M it lowers the overall PR-AUC at four of six dates and the loyal gain shrinks to about +0.001: the GRU alone ranks worse than the gradient-boosted model everywhere, and the blend's small loyal lift is not worth a second model. As with the earlier sequence features (C16), the weekly sequence holds nothing the engineered recency, frequency and decay features do not.
- **The loyal stoppers stay hard:** PR-AUC 0.24–0.35 within the segment, against a 12–21% churn rate; what would flag them is not in purchase data (CASE_OUTLINE §10: engagement, service contacts).

