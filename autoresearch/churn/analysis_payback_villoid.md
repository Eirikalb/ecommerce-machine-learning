# C70: cohort payback curves (Villoid replica)

Scale assumption: 1 data price unit = 4,700 NOK (mean item 141 NOK; chosen so the mean basket is ~460 NOK = EUR 40). Gross margin 50% of spend. Month = 30.4 days from the first order; the first order is in month 1.

## Cumulative gross margin per new customer (NOK) and payback month

| acquired | first order | new customers | month 1 | month 2 | month 3 | month 6 | month 9 | month 12 | payback at CAC 100 | payback at CAC 200 | payback at CAC 400 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2019 Q1 | all | 3,000 | 352 | 408 | 472 | 650 | 808 | 930 | 1 | 1 | 2 |
| 2019 Q2 | all | 2,814 | 363 | 399 | 451 | 549 | 639 | 767 | 1 | 1 | 3 |
| 2019 Q3 | all | 1,751 | 297 | 328 | 362 | 428 | 515 | 613 | 1 | 1 | 5 |
| 2019 Q4 | all | 1,826 | 277 | 301 | 323 | 406 |  |  | 1 | 1 | 6 |
| 2020 Q1 | all | 1,558 | 292 | 328 | 365 |  |  |  | 1 | 1 | 5 |

## Payback with value-based bids (C50's predicted 6-month value; 12-month cohorts)

Diminishing returns raise the average cost per acquired customer (the CAC column is multiplied by the factor shown).

| cohort (customers) | bidding | margin month 3 | month 6 | month 12 | CAC factor | payback at CAC 100 | payback at CAC 200 | payback at CAC 400 |
|---|---|---|---|---|---|---|---|---|
| 2019-07-02 (760) | flat bids | 338 | 410 | 593 | 1.00 | 1 | 1 | 6 |
| 2019-07-02 (760) | bids ∝ order value (ROAS), constant CAC | 338 | 410 | 593 | 1.00 | 1 | 1 | 6 |
| 2019-07-02 (760) | bids ∝ predicted value, constant CAC | 338 | 410 | 593 | 1.00 | 1 | 1 | 6 |
| 2019-07-02 (760) | bids ∝ predicted value, diminishing returns | 338 | 410 | 593 | 1.00 | 1 | 1 | 6 |
| 2019-07-02 (760) | bid only for the predicted top 20% | 288 | 343 | 517 | 1.00 | 1 | 1 | 10 |
| 2019-07-02 | (the model's predictions are constant here: too few training customers) | | | | | | | |
| 2019-08-27 (449) | flat bids | 396 | 459 | 637 | 1.00 | 1 | 1 | 4 |
| 2019-08-27 (449) | bids ∝ order value (ROAS), constant CAC | 656 | 747 | 952 | 1.00 | 1 | 1 | 1 |
| 2019-08-27 (449) | bids ∝ predicted value, constant CAC | 638 | 729 | 930 | 1.00 | 1 | 1 | 1 |
| 2019-08-27 (449) | bids ∝ predicted value, diminishing returns | 505 | 581 | 773 | 1.06 | 1 | 1 | 1 |
| 2019-08-27 (449) | bid only for the predicted top 20% | 898 | 1,009 | 1,273 | 1.00 | 1 | 1 | 1 |
