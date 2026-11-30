# C142: a pre-registered simplification

The test as committed before any run (`PREREG_C142.md`, 39efa38). The candidate is the final model without same window last year, market state and DART. It was judged on full H&M at the six original test dates, seeds 0 and 1 (two-seed means).

| date | PR-AUC full | PR-AUC candidate | loss | within noise (≤ 0.0005) | 5% reach full | candidate |
|---|---|---|---|---|---|---|
| 2019-10-22 | 0.81979 | 0.81883 | +0.00096 | no | 20.51% | 20.41% |
| 2019-12-17 | 0.83600 | 0.83453 | +0.00146 | no | 21.62% | 21.52% |
| 2020-02-11 | 0.83847 | 0.83733 | +0.00114 | no | 20.54% | 20.42% |
| 2020-04-07 | 0.83460 | 0.83324 | +0.00136 | no | 20.40% | 20.29% |
| 2020-06-02 | 0.80942 | 0.80463 | +0.00479 | no | 21.39% | 21.33% |
| 2020-07-28 | 0.83906 | 0.83753 | +0.00153 | no | 20.70% | 20.66% |
| **mean** | 0.82956 | 0.82768 | **+0.00187** | **0/6** | 20.86% | 20.77% |

Pre-registered criteria:
1. PR-AUC loss under 0.0005: +0.00187, **not met**;
2. reach within 0.2 points: -0.09 points, met;
3. at least 4 of 6 dates within noise: 0 of 6, **not met**.

**Decision on the six dates: not accepted.**

Checks: seed-0 rebuild against the C35 dump at 2019-10-22: largest difference in P(churn) 0.0e+00; seed-1 refit at 2019-10-22: PR-AUC 0.819339 against logged 0.819339 (ok); seed-1 refit at 2019-12-17: PR-AUC 0.835960 against logged 0.835960 (ok); seed-1 refit at 2020-02-11: PR-AUC 0.838444 against logged 0.838444 (ok); seed-1 refit at 2020-04-07: PR-AUC 0.834529 against logged 0.834529 (ok); seed-1 refit at 2020-06-02: PR-AUC 0.809177 against logged 0.809177 (ok); seed-1 refit at 2020-07-28: PR-AUC 0.839175 against logged 0.839175 (ok).

Fit (classifier only, full H&M, seed 1, mean of six dates): full model 173 s with 74 features; candidate 27 s with 67 features.

Replica, fresh dates (reported, not decisive): the candidate loses +0.0064 PR-AUC on average (20 of 20 sample-dates lower), mostly DART's share (C140).

**What it means:**
- **The current default stays,** as pre-registered. No fresh-date confirmation was run: the rule allows one only after acceptance. On the dates they were chosen on, the three steps are worth +0.0019, close to their summed logged gains (+0.0025). They are positive at every date, most at 2020-06-02 (+0.0048), the reopening, where the market state was built to help.
- **On the fresh dates the same three steps came out at about zero** (C140: −0.0002, −0.0005, −0.0005, each removed alone). Two kinds of evidence disagree:
  - the six dates, which favour the incumbent because the steps were selected on them;
  - four new dates, at one seed and judged one step at a time.
  The honest reading is that the three steps are worth between 0 and +0.002. That is too uncertain to drop them, and not worth adding them again elsewhere.
- **The cost of keeping them is fit time:** 173 s against 27 s for the classifier on full H&M, a factor of 6, almost all from DART. The feature count goes from 74 to 67. A monthly refit of a few minutes does not justify a change.
- **At Villoid's size the decision is not close:** without DART the replica loses 0.0064 PR-AUC on all 20 sample-dates.

