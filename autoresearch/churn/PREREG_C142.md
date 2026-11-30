# C142 pre-registration: a simpler churn model

*Written and committed before any C142 run. Nothing below changes after the first result.*

## Candidate

The final model (C35 configuration) with three steps removed:
- **same window last year:** the season block, 5 features;
- **market state:** the market block, 2 features;
- **DART:** replaced by plain gradient boosting (learning rate 0.05, 400 rounds), the configuration before C25.

Everything else is identical: features, training rows, training cutoffs, seeds, value models.

These three are the steps that came out as noise on the four fresh dates (C140). They were selected on the six test
dates, so this primary test favours the incumbent.

## Primary test

- **Data:** full H&M, the six original test dates, seeds 0 and 1. A seed changes the training sample, the BG/NBD
  fit sample and the trees.
- **Full model:**
  - seed 0 = the C35 dumps;
  - seed 1 = refitted the same way. It must reproduce the logged C35 seed-1 PR-AUC at every date to within 1e-5.
    If it does not, C142 stops and reports that.
- **Measures per date:** PR-AUC, and the 5% list's reach (ranked by P(churn) × trailing spend), each the mean of
  the two seeds.

**Accept only if all three hold:**
1. the mean PR-AUC loss over the six dates (full − candidate) is under 0.0005;
2. the mean 5% reach differs by at most 0.2 points;
3. at least 4 of the 6 dates are within noise, meaning |ΔPR-AUC| ≤ 0.0005 at that date (two-seed means). 0.0005 is
   the loop's merge bar; the full model's own seed-to-seed difference per date is 0.00005–0.0009.

## Confirmation (only if accepted)

Once, on the four fresh dates of C139 (seed 0), with the same thresholds and at least 3 of 4 dates within noise. No
changes after it.

## Decision

- **If accepted and confirmed:** the candidate becomes MODEL_CARD's default for H&M-sized data.
- **At Villoid's size DART stays either way.** C140 measured +0.0063 for it on the replica, on all 20 sample-dates.
  This is reported, not part of the decision.
- **If not accepted or not confirmed:** the current default stays.

**Also reported, not decisive:** fit time and feature count of both models; the candidate on the replica's fresh
dates.
