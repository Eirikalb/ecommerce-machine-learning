# C136: ranking by lost value directly

One model on the lost value instead of P(churn) × trailing spend from the churn classifier, on the same features and training cutoffs. Value at risk as in the case: churners' trailing spend over the 56 days. The product form is already the zero-inflated decomposition of the first target (P(lost > 0) = P(churn); given churn the loss is trailing spend × 56/180, known at T).

**Full H&M, 6 test dates** (5% list's share of the value at risk; the 10% list in brackets):

| ranking | 2019-10-22 | 2019-12-17 | 2020-02-11 | 2020-04-07 | 2020-06-02 | 2020-07-28 | mean | vs today, dates up |
|---|---|---|---|---|---|---|---|---|
| P(churn) × trailing spend (today) | 20.5% | 21.6% | 20.5% | 20.4% | 21.4% | 20.7% | 20.87% (32.9%) |  |
| BG/NBD × trailing spend (C127) | 20.1% | 20.9% | 20.2% | 19.8% | 21.0% | 20.2% | 20.37% (32.3%) | -0.50 points, 0/6 |
| one Tweedie model on lost value | 20.0% | 21.1% | 20.1% | 20.1% | 21.4% | 20.5% | 20.53% (32.5%) | -0.34 points, 1/6 |
| one Tweedie model on realised shortfall | 17.2% | 18.8% | 17.7% | 17.9% | 17.7% | 17.7% | 17.82% (29.6%) | -3.05 points, 0/6 |
| classifier weighted by spend, × spend | 20.3% | 21.6% | 20.4% | 20.4% | 21.3% | 20.7% | 20.77% (32.8%) | -0.10 points, 0/6 |

**Villoid replica, 5 samples, the 13 wave dates of the C112 year** (cadence (a) + nudge, 35% returns):

| ranking | 5% list reach | vs today, per sample | programme at 10% a year | vs today, per sample | kept |
|---|---|---|---|---|---|
| P(churn) × trailing spend (today) | 20.34% |  | €22.0k |  | baseline |
| BG/NBD × trailing spend (C127) | 20.30% | -0.05 (-0.29 – +0.12) | €22.1k | €+32 (€-120 – €+172) | no |
| one Tweedie model on lost value | 19.48% | -0.87 (-1.07 – -0.65) | €21.6k | €-437 (€-622 – €-259) | no |
| one Tweedie model on realised shortfall | 18.07% | -2.27 (-2.45 – -2.05) | €21.2k | €-828 (€-958 – €-632) | no |
| classifier weighted by spend, × spend | 19.82% | -0.52 (-0.62 – -0.46) | €21.9k | €-127 (€-172 – €-75) | no |

The product form's own reach range across the samples: 0.62 points.

- **Not kept: one model on the lost value ranks worse than the product.** The Tweedie model on lost value moves the 5% list's reach by -0.34 points on H&M and -0.87 on the replica (every sample lower; €-437 a year at 10%). Given churn, the loss is trailing spend × 56/180, which is known at T; the product uses it exactly, while a single model has to relearn that scale through its trees, and the spread of spend, not churn, dominates its loss.
- **Realised shortfall is the wrong target for this list** (-3.0 and -2.3 points): it also counts customers who buy a little less, which is mostly noise in a 56-day window and is not what a win-back message can recover.
- **Weighting the classifier by spend** comes closest (-0.10 on H&M, -0.52 on the replica): heavy-tailed weights shrink the effective sample without telling the model anything new.
- **Keep the two-part form:** an unweighted P(churn) times the known trailing spend. It is also what BG/NBD × spend does (C127, C130), and why the list's money hardly depends on the churn model.

