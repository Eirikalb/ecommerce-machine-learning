# C102 (SIMULATION): uplift targeting against risk targeting, Villoid replica

*Simulated message effects (mean +3 points of 56-day return probability) with three plausible shapes; the churn model's P(churn) stands in for the true risk. Contribution = expected extra margin per 1,000 contacts of a 10% list. Prices a method Villoid could adopt once it has randomised contact history.*

## Effect shape: mid-risk (base 10,880 customers, 0% with a negative effect)

| 10% list ranked by | contribution per 1,000 contacts | share of the oracle |
|---|---|---|
| random | €586 | 22% |
| P(churn) | €67 | 2% |
| expected lost value | €2,095 | 77% |
| best model on risk and value | €2,421 | 89% |
| true uplift (oracle) | €2,717 | 100% |

An uplift model learnt from randomised waves (the whole base, 50/50, one wave per 4 weeks):

| waves (weeks) | 1 (4) | 2 (8) | 4 (16) | 8 (32) | 16 (64) | 32 (128) | 64 (256) |
|---|---|---|---|---|---|---|---|
| cells | €1,887 | €1,919 | €2,089 | €2,180 | €2,263 | €2,295 | €2,312 |
| quadratic | €2,277 | €2,314 | €2,366 | €2,375 | €2,398 | €2,406 | €2,410 |

Risk targeting (expected lost value) leaves €622 per 1,000 contacts against the oracle, €326 against the best a model on risk and value can do. The quadratic uplift model closes half of that gap after 1 waves (4 weeks).

## Effect shape: risk (base 10,880 customers, 0% with a negative effect)

| 10% list ranked by | contribution per 1,000 contacts | share of the oracle |
|---|---|---|
| random | €401 | 26% |
| P(churn) | €226 | 14% |
| expected lost value | €1,363 | 87% |
| best model on risk and value | €1,363 | 87% |
| true uplift (oracle) | €1,572 | 100% |

An uplift model learnt from randomised waves (the whole base, 50/50, one wave per 4 weeks):

| waves (weeks) | 1 (4) | 2 (8) | 4 (16) | 8 (32) | 16 (64) | 32 (128) | 64 (256) |
|---|---|---|---|---|---|---|---|
| cells | €976 | €969 | €1,073 | €1,116 | €1,204 | €1,247 | €1,275 |
| quadratic | €1,198 | €1,233 | €1,284 | €1,301 | €1,334 | €1,342 | €1,350 |

Risk targeting (expected lost value) leaves €209 per 1,000 contacts against the oracle, €0 against the best a model on risk and value can do. Here risk targeting is already as good as any model on risk and value.

## Effect shape: sleeping dogs (base 10,880 customers, 2% with a negative effect)

| 10% list ranked by | contribution per 1,000 contacts | share of the oracle |
|---|---|---|
| random | €497 | 20% |
| P(churn) | €73 | 3% |
| expected lost value | €1,968 | 81% |
| best model on risk and value | €2,173 | 89% |
| true uplift (oracle) | €2,441 | 100% |

An uplift model learnt from randomised waves (the whole base, 50/50, one wave per 4 weeks):

| waves (weeks) | 1 (4) | 2 (8) | 4 (16) | 8 (32) | 16 (64) | 32 (128) | 64 (256) |
|---|---|---|---|---|---|---|---|
| cells | €1,444 | €1,453 | €1,591 | €1,689 | €1,741 | €1,789 | €1,806 |
| quadratic | €1,951 | €2,020 | €2,124 | €2,133 | €2,164 | €2,168 | €2,170 |

Risk targeting (expected lost value) leaves €473 per 1,000 contacts against the oracle, €205 against the best a model on risk and value can do. The quadratic uplift model closes half of that gap after 4 waves (16 weeks).

