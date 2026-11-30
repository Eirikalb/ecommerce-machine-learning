# C110: what customer value adds to reorders (Villoid replica)

**Set-up.** A buyer reorders the top 10% of launches in each department x 13-week group (the early-winner case's winner rule), choosing by (i) weeks 2-4 units or (ii) weeks 2-4 units x the predicted 12-month value of their buyers, at day 28. Stated assumptions: the reorder is what lets the launch keep selling, so it brings the launch's actual weeks 5-8 sales, to the same buyers; the value it adds is the gross margin on those units (50%) plus the 12-month forward margin of the new customers it acquires (credited by the launch's share of their first basket); returning buyers' value is reached, not created. Scale C70 (the parent's C63): 1 data unit = 4,700 NOK = EUR 409. Launches 2019-06-01 .. 2020-07-28 (13.9 months), scaled to a year.

**Sample 0 (the replica used so far), per year:**

| reorder rule (day 28) | weeks 5-8 units | buyers' 12-month value per unit, NOK | new customers acquired | gross margin, NOK | new customers' 12-month margin, NOK | incremental value, NOK | vs (i) |
|---|---|---|---|---|---|---|---|
| (i) weeks 2-4 units | 4,967 | 4,968 | 557 | 346,146 | 72,965 | 419,111 | +0 (+0.0%) |
| (ii) units x buyers' 12-month value | 4,392 | 5,096 | 473 | 312,310 | 61,541 | 373,850 | -45,260 (-10.8%) |
| (iii) margin + new-customer value | 4,540 | 5,054 | 501 | 363,001 | 72,276 | 435,277 | +16,166 (+3.9%) |
| for reference: margin alone | 4,670 | 5,085 | 513 | 375,974 | 75,748 | 451,722 | +32,612 (+7.8%) |

**Five samples** (C104 replicas), change against (i) in NOK a year, mean (min - max):

| rule | incremental value | the same with the new customers' realised value (launches to Jan 2020) | buyers' value per unit | weeks 5-8 units |
|---|---|---|---|---|
| (ii) units x buyers' 12-month value | -41,740 (-47,195 to -35,230) | -16,339 (-25,065 to -4,067) | +3.7% (+1.4% to +6.5%) | -11.3% (-12.2% to -10.1%) |
| (iii) margin + new-customer value | +19,387 (+14,188 to +30,253) | +10,502 (+5,922 to +16,934) | +1.8% (+0.9% to +2.5%) | -8.7% (-8.9% to -8.5%) |
| for reference: margin alone | +25,476 (+14,690 to +32,612) | +14,349 (+9,689 to +17,205) | +2.6% (+1.4% to +3.3%) | -8.4% (-9.8% to -6.0%) |

For scale: (i)'s reorders carry 429,014 NOK a year of incremental value (EUR 37,333) across the five samples.

**Perfect foresight** (the C109 sets on actual weeks 2-8, sample 0): (ii)'s buyers are worth 29% more per unit, but its launches sell 11% fewer units and bring 24% fewer new customers; incremental value -156,556 NOK a year. At Villoid's size the top by buyer value is single-unit launches bought by one valuable customer.

**Full H&M, the same rules** (no small-sample noise; money scaled to the replica's launch revenue, x 0.0213):

| rule | buyers' value per unit | weeks 5-8 units | new customers | incremental value | at Villoid's size, NOK a year | realised check |
|---|---|---|---|---|---|---|
| (ii) units x buyers' 12-month value | +3.7% | -4.0% | -8.3% | -2.3% | -16,167 | -1.4% |
| (iii) margin + new-customer value | +2.1% | -7.8% | -6.8% | +6.1% | +42,150 | +5.2% |
| for reference: margin alone | +2.7% | -7.7% | -7.8% | +6.9% | +47,465 | +5.7% |

