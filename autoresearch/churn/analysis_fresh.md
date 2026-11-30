# C139–C140: four fresh scoring dates

Dates never used in development: 2019-11-22, 2020-01-17, 2020-03-13, 2020-05-08 (Fridays between the six test dates; every grid used before falls on Tuesdays or Thursdays). At each date the models train only on outcomes known before it (cutoffs every 56 days back from the date; the latest four for the gradient-boosted model, all for the RFM regression). Nothing was tuned on these dates. The rebuilt final model reproduces the harness's predictions to float precision (replica sample 0, 2019-10-22: largest difference 3e-08).

## C139: does the lead hold?

**Full H&M** (PR-AUC; 95% Poisson-bootstrap intervals, 200 draws; the lead's interval is paired):

| date | customers | churn | model | RFM | BG/NBD alone | recency | lead over RFM | 5% list reach |
|---|---|---|---|---|---|---|---|---|
| 2019-11-22 | 718,377 | 57.5% | 0.8140 [0.8129, 0.8152] | 0.7602 | 0.7925 | 0.7147 | +0.0538 [+0.0527, +0.0548] | 21.5% |
| 2020-01-17 | 704,932 | 60.8% | 0.8328 [0.8315, 0.8339] | 0.7786 | 0.8115 | 0.7323 | +0.0542 [+0.0531, +0.0551] | 21.0% |
| 2020-03-13 | 705,667 | 68.1% | 0.8464 [0.8452, 0.8477] | 0.8099 | 0.8284 | 0.7729 | +0.0365 [+0.0357, +0.0373] | 19.1% |
| 2020-05-08 | 716,418 | 56.5% | 0.8030 [0.8016, 0.8042] | 0.7269 | 0.7724 | 0.6752 | +0.0760 [+0.0748, +0.0771] | 21.2% |
| **fresh, mean** | | 60.7% | **0.8240** | 0.7689 | 0.8012 | 0.7238 | **+0.0551** (+0.0365 – +0.0760) | 20.7% |
| six test dates, mean | | 60.3% | 0.8297 | 0.7701 | 0.8034 | 0.7251 | +0.0596 (+0.0488 – +0.0924) | 20.9% |

**Villoid replica, five samples** (mean of the four fresh dates; the lead's lowest paired lower bound over the dates in brackets), against the same sample's six test dates:

| sample | model | RFM | BG/NBD alone | lead over RFM | 5% list reach | six dates: model / RFM / BG / lead / reach |
|---|---|---|---|---|---|---|
| 0 | 0.8424 | 0.8034 | 0.8261 | +0.0390 (+0.0270) | 20.5% | 0.8518 / 0.8144 / 0.8371 / +0.0375 / 20.5% |
| 1 | 0.8403 | 0.8006 | 0.8246 | +0.0397 (+0.0252) | 20.8% | 0.8492 / 0.8134 / 0.8370 / +0.0358 / 20.6% |
| 2 | 0.8417 | 0.7961 | 0.8239 | +0.0456 (+0.0214) | 20.5% | 0.8523 / 0.8101 / 0.8371 / +0.0422 / 20.3% |
| 3 | 0.8388 | 0.7981 | 0.8228 | +0.0406 (+0.0251) | 20.4% | 0.8496 / 0.8121 / 0.8363 / +0.0374 / 20.5% |
| 4 | 0.8411 | 0.7979 | 0.8265 | +0.0432 (+0.0255) | 20.6% | 0.8521 / 0.8162 / 0.8400 / +0.0359 / 20.4% |

## C140: which kept steps generalise

Each step's gain = PR-AUC of the final model minus PR-AUC without the step (its column block dropped, or plain boosting for DART), trained and scored on the fresh dates. The logged gain is the bet's own increment on the six test dates, measured on top of the model of its day; the ablation removes the step from the final model, so a step that overlaps a later one shows less here.

| step | logged gain (bet) | full H&M, fresh: mean | per date | dates positive | replica, fresh (5 samples × 4 dates) | flag |
|---|---|---|---|---|---|---|
| lifetime model as input (BG/NBD) | +0.0072 (C1) | +0.0004 | -0.0005 – +0.0013 | 2/4 | +0.0006 (15/20 positive) | smaller than logged |
| neighbours (postal-code churn) | +0.0030 (C10c + C20) | +0.0037 | +0.0024 – +0.0050 | 4/4 | +0.0013 (13/20 positive) |  |
| customer attributes | +0.0034 (C5) | +0.0024 | +0.0006 – +0.0056 | 4/4 | +0.0051 (19/20 positive) |  |
| what they buy (mix, departments, discounts) | +0.0019 (C4) | +0.0004 | -0.0001 – +0.0015 | 3/4 | +0.0010 (14/20 positive) | smaller than logged |
| same season last year | +0.0009 (C9) | -0.0002 | -0.0008 – +0.0008 | 1/4 | +0.0004 (11/20 positive) | **negative on H&M** |
| DART boosting | +0.0008 (C25) | -0.0005 | -0.0016 – +0.0011 | 1/4 | +0.0063 (20/20 positive) | **negative on H&M** |
| market state | +0.0008 (C35) | -0.0005 | -0.0018 – +0.0014 | 1/4 | +0.0003 (10/20 positive) | **negative on H&M** |
| co-buyers (product churn) | +0.0006 (C19b) | +0.0003 | -0.0004 – +0.0011 | 2/4 | +0.0002 (12/20 positive) |  |

## What it shows

- **The lead over RFM holds at nearly the same size.** On full H&M: +0.055 on the fresh dates against +0.060 on the six, every fresh date's paired interval above 0. The smallest, +0.036, is at 2020-03-13, whose window covers the first lockdown, when almost everyone stopped buying and recency alone ranked well. On the replica the lead is +0.042 against +0.038, every date's interval above 0 on every sample. The 5% list reaches 20.7% of the value at risk on H&M (six dates 20.9%).
- **On H&M the model scores a little lower** (0.824 against 0.830) while RFM, BG/NBD and recency score as on the six dates (0.769, 0.801, 0.724), so the lead is 0.0044 smaller: about a tenth of the six dates' edge does not carry over. On the replica every score is about 0.01 lower, and the lead is as large.
- **Steps that generalise on full H&M:** neighbours (postal-code churn), customer attributes (positive on all four dates, as large as logged or close).
- **Steps that do not: same season last year, DART boosting, market state.** Each is slightly negative on average (-0.0002, -0.0005, -0.0005), up on one date in four. Their logged gains (+0.0008 to +0.0009) were just over the +0.0005 merge bar, and a 4-date mean moves by about ±0.0003 with the seed. On the fresh dates they are noise. DART is the exception at Villoid's size: +0.0063 on the replica, on all 20 sample-dates.
- **The lifetime model and the purchase mix show much less than logged** (+0.0004 and +0.0004). Both were added early (C1, C4) and later features carry much of the same information, so removing one from the final model costs little. That is overlap, not a failure: on the replica, BG/NBD alone still scores 0.825.
- **Not acted on.** The model is left as it is. Dropping the three steps because of these dates would be tuning on them, and the cost of keeping them is nil.

