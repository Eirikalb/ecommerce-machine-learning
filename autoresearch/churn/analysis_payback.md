# C70: cohort payback curves (H&M)

Scale assumption: 1 data price unit = 4,700 NOK (mean item 131 NOK; chosen so the mean basket is ~460 NOK = EUR 40). Gross margin 50% of spend. Month = 30.4 days from the first order; the first order is in month 1.

## Cumulative gross margin per new customer (NOK) and payback month

| acquired | first order | new customers | month 1 | month 2 | month 3 | month 6 | month 9 | month 12 | payback at CAC 100 | payback at CAC 200 | payback at CAC 400 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2019 Q1 | all | 185,595 | 294 | 345 | 403 | 571 | 709 | 829 | 1 | 1 | 3 |
| 2019 Q1 | first order online | 112,157 | 346 | 402 | 467 | 652 | 806 | 940 | 1 | 1 | 2 |
| 2019 Q1 | first order in store | 73,438 | 215 | 257 | 306 | 446 | 559 | 661 | 1 | 1 | 5 |
| 2019 Q2 | all | 150,656 | 334 | 380 | 424 | 534 | 629 | 737 | 1 | 1 | 3 |
| 2019 Q2 | first order online | 104,868 | 370 | 415 | 457 | 568 | 661 | 776 | 1 | 1 | 2 |
| 2019 Q2 | first order in store | 45,788 | 252 | 300 | 346 | 456 | 556 | 647 | 1 | 1 | 5 |
| 2019 Q3 | all | 89,563 | 280 | 311 | 346 | 432 | 517 | 623 | 1 | 1 | 5 |
| 2019 Q3 | first order online | 65,339 | 304 | 335 | 369 | 453 | 542 | 646 | 1 | 1 | 5 |
| 2019 Q3 | first order in store | 24,224 | 214 | 246 | 282 | 373 | 449 | 562 | 1 | 1 | 8 |
| 2019 Q4 | all | 99,196 | 266 | 295 | 321 | 404 |  |  | 1 | 1 | 6 |
| 2019 Q4 | first order online | 70,062 | 283 | 312 | 338 | 426 |  |  | 1 | 1 | 6 |
| 2019 Q4 | first order in store | 29,134 | 223 | 253 | 280 | 352 |  |  | 1 | 1 | 8 |
| 2020 Q1 | all | 78,437 | 267 | 300 | 334 |  |  |  | 1 | 1 | 5 |
| 2020 Q1 | first order online | 60,151 | 284 | 320 | 358 |  |  |  | 1 | 1 | 5 |
| 2020 Q1 | first order in store | 18,286 | 211 | 232 | 256 |  |  |  | 1 | 1 | > 5 |

## Payback with value-based bids (C50's predicted 6-month value; 12-month cohorts)

Diminishing returns raise the average cost per acquired customer (the CAC column is multiplied by the factor shown).

| cohort (customers) | bidding | margin month 3 | month 6 | month 12 | CAC factor | payback at CAC 100 | payback at CAC 200 | payback at CAC 400 |
|---|---|---|---|---|---|---|---|---|
| 2019-07-02 (39,116) | flat bids | 334 | 421 | 606 | 1.00 | 1 | 1 | 6 |
| 2019-07-02 (39,116) | bids ∝ order value (ROAS), constant CAC | 527 | 630 | 849 | 1.00 | 1 | 1 | 1 |
| 2019-07-02 (39,116) | bids ∝ predicted value, constant CAC | 524 | 630 | 856 | 1.00 | 1 | 1 | 1 |
| 2019-07-02 (39,116) | bids ∝ predicted value, diminishing returns | 414 | 509 | 713 | 1.04 | 1 | 1 | 4 |
| 2019-07-02 (39,116) | bid only for the predicted top 20% | 754 | 888 | 1,168 | 1.00 | 1 | 1 | 1 |
| 2019-08-27 (24,084) | flat bids | 377 | 459 | 657 | 1.00 | 1 | 1 | 4 |
| 2019-08-27 (24,084) | bids ∝ order value (ROAS), constant CAC | 607 | 708 | 941 | 1.00 | 1 | 1 | 1 |
| 2019-08-27 (24,084) | bids ∝ predicted value, constant CAC | 622 | 729 | 971 | 1.00 | 1 | 1 | 1 |
| 2019-08-27 (24,084) | bids ∝ predicted value, diminishing returns | 476 | 569 | 787 | 1.05 | 1 | 1 | 2 |
| 2019-08-27 (24,084) | bid only for the predicted top 20% | 852 | 987 | 1,285 | 1.00 | 1 | 1 | 1 |
