# Measuring retention at Villoid's scale

*Consolidates the holdout sizing of C18, C72 and C78 with C99 (`measure.py`, `analysis_measure.md`). Inputs are
the replica's segments (customers per segment and 56-day churn, means over six dates) and the weekly value list
of the pipeline demo (about 592 customers a week, list churn about 61%). A lift = percentage points more of the
contacted customers buying again within 56 days. Tests are two-sided at 5% with 80% power.*

## How long until a lift is detectable

**Whole segments, each contacted once every 4 weeks (the 28-day cap):**

| segment | customers | churn | 2-point lift: 10% holdout / 50-50 | 5 points | 10 points |
|---|---|---|---|---|---|
| new | 1,816 | 84% | 64 / 23 weeks | 10 / 4 | 3 / 1 |
| one-off | 1,900 | 88% | 48 / 17 weeks | 8 / 3 | 2 / 1 |
| loyal, full price | 1,633 | 37% | 124 / 45 weeks | 20 / 7 | 5 / 2 |
| loyal, deal-seeking | 872 | 35% | 227 / 82 weeks | 36 / 13 | 9 / 3 |
| occasional, lapsing | 2,561 | 73% | 67 / 24 weeks | 11 / 4 | 3 / 1 |
| occasional, active | 2,098 | 66% | 93 / 34 weeks | 15 / 5 | 4 / 1 |

**The weekly value-ranked list:** a 2-point lift needs 5,181 control customers with a 10% holdout (88 weeks) or
9,326 per arm in a 50/50 test (32 weeks). A 5-point lift needs 829 (14 weeks) or 1,492 per arm (5 weeks).

*With whole segments the same customers recur every 4 weeks, and their repeated outcomes are correlated, so these
weeks are a lower bound. Analyse by customer (cluster the standard errors), not by contact.*

## What follows

1. **A 2-point lift cannot be measured per segment in any reasonable time at this size.** Even a 50/50 split
   takes 17–82 weeks; the 10% holdout an operating system keeps takes one to four years.
2. **Test big, decisive differences with time-limited 50/50 experiments.** A voucher against a plain message, or
   message against none, is worth testing when the plausible effect is 5 points or more. That is detectable in
   3–13 weeks per segment and 5 weeks on the value list. Run one experiment per segment at a time.
3. **Keep a persistent 10% holdout for the long run.** It does not decide anything within a quarter, but pooled
   over a year it measures the programme's total effect (a 5-point lift on the list in 14 weeks, 2 points in
   about 20 months) and guards against drifting into contacting people who would buy anyway.
4. **Measure on the return rate, never on spend:** spend needs about 4–5× more customers (C18, C72).
5. **Pool where the decision allows:** one-off and new customers churn above 80% and fill holdouts fastest; loyal
   deal-seekers are the slowest (872 customers, 35% churn). Decide their treatment from the pooled result plus
   the economics (C78: messages pay everywhere, vouchers never on a whole segment), not from a segment test.

## What to report each month

| block | content |
|---|---|
| volume | waves sent, customers listed, treated and held out, by segment; suppressed by the cap and by consent |
| ranking quality | for the cohort listed 56 days earlier: the list's share of the value at risk (normally 20–21%), the model's lead over RFM on the whole base (normally +0.03 to +0.05 PR-AUC on the replica) |
| level | predicted against realised churn of last month's base, and the shift applied to this month's budget |
| outcome, pooled since launch | return rate treated vs holdout with a 95% interval, overall and per segment; the interval's width and the weeks still needed to reach a ±2-point interval |
| money | incremental gross margin = lift × contacted × value per return, minus incentive and contact costs; the same with the interval's ends |
| experiments | each running 50/50 test: arm sizes, weeks left to its planned end, the effect it is powered for; a decision only at the planned end |
| hygiene | arm balance (standardised differences under 0.1 on P(churn) and expected lost value), holdout share actually kept, contact-log completeness |

Readouts happen 56 days after each wave. Do not stop a test early on a promising interim result: with these
sample sizes, early stopping mostly picks up noise. The A/A backtest showed differences of +2 to +6 points from
one wave alone.
