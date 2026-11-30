# A weekly retention pipeline (demo on the Villoid replica)

`retention_pipeline.py` runs one weekly wave end to end, the way an operating system would. It runs on the
Villoid-sized replica (online only, 2% of H&M's customers, money at €409 per data price unit).

## What one run does

1. **Fit** the churn, log-spend and money models on data before the wave date only (`churn_train.py`, C35). About
   23 seconds on a laptop.
2. **Score** every active customer (bought in the last 180 days): P(churn in 56 days), predicted 56-day spend,
   expected lost value (P(churn) × trailing 180-day spend × 56/180), the three strongest reasons (SHAP), the
   segment (C76) and its playbook action (C78).
3. **Apply rules:** a frequency cap drops anyone listed, in either arm, in the last 28 days. A consent file
   (`--consent-file`) restricts the list to customers who opted in; the replica has no consent data, so the run only
   logs how many hold the newsletter flag (37%).
4. **Rank** by expected lost value and take the budget (5% of the active base, or `--max-contacts`).
5. **Split** off a holdout: sha256 of `salt:customer id` mapped to [0, 1), holdout below 0.10. The same customer
   is in the same arm every week for a given salt, a persistent control group.
6. **Write** `contacts.csv` and `holdout.csv` (rank, customer id, arm, segment, action, P(churn), predicted
   spend, trailing spend, expected lost value, reasons) to `.cache/pipeline*/<date>/`. These hold customer ids
   and stay out of git. It also writes `run_log.json` (aggregates only) and a row in `runs.tsv`.
7. **Read out** the wave once its 56 days have passed: churn in the treated arm against the holdout. In this
   backtest nobody was contacted, so it is an A/A check.

## Commands

```bash
python retention_pipeline.py 2020-06-30 --out-dir .cache/pipeline_run
python retention_pipeline.py 2020-07-07 --out-dir .cache/pipeline_run
python retention_pipeline.py 2020-07-14 --out-dir .cache/pipeline_run
```

Run from `autoresearch/churn/` with the repo's `.venv` Python. Options: `--budget 0.05`, `--max-contacts N`,
`--holdout 0.10`, `--salt retention-v1`, `--cap-days 28`, `--consent-file ids.txt`, `--data hm`.

## Sample output (aggregates of the three waves above)

| wave | active | capped (listed in the last 28 days) | list | treated / holdout | mean P(churn) on the list | expected lost value on the list | share of all expected lost value |
|---|---|---|---|---|---|---|---|
| 2020-06-30 | 11,826 | 0 | 592 | 522 / 70 | 0.59 | €43.8k | 21.4% |
| 2020-07-07 | 11,871 | 588 | 594 | 530 / 64 | 0.58 | €26.5k | 12.9% |
| 2020-07-14 | 11,829 | 1,178 | 592 | 524 / 68 | 0.59 | €21.1k | 10.2% |

- **List make-up (wave 1):** occasional active 30%, loyal full price 27%, occasional lapsing 18%, new 10%, one-off
  8%, loyal deal-seeking 7%. Most common reasons: few purchase days in the year (43%), low spend per visit (39%),
  high BG/NBD churn probability (37%).
- **Arm balance:** standardised mean difference in P(churn) −0.04 / +0.18 / −0.09 and in expected lost value
  −0.12 / +0.04 / −0.04 (a holdout of about 65 customers is noisy, but not biased).
- **A/A readout** (nobody contacted): holdout churn minus treated churn +6.4 / +2.4 / +5.2 points, each with a
  standard error of about 6 points. One wave's holdout cannot measure a win-back; see the measurement plan
  (`CASE_OUTLINE.md`, "From research to operations").
- **Level:** predicted churn of the whole base 65%, realised 71–72% (summer 2020). The ranking holds (the list
  reaches 21% of the value at risk in wave 1), but a budget from the raw level would be 7 points off. Shift it to
  the plan before budgeting.

## What the demo taught

1. **Cap both arms.** The first version capped only treated customers, so last week's holdout came back at the top
   of this week's list: the holdout grew to 21% of the list and its expected lost value was 0.68 standard deviations
   above the treated arm's. Rules must apply before the split, to everyone listed.
2. **A cap pushes later waves down the ranking.** With a 28-day cap and a weekly 5% list, the best customers are
   used up: the share of expected lost value on the list falls from 21% to 13% to 10% over three weeks. Either
   size the list to the cap (a monthly 5% list, or a weekly 1.25% list) or accept that later waves reach less.
3. **Holdouts must be pooled.** About 65 holdout customers per wave give a ±12-point interval on churn. Readouts
   need months of waves pooled (C99).

## What a real system would track (the log has the first half)

| logged now | what a real system adds |
|---|---|
| run id, code commit, data cutoff, model training cutoffs, fit time | model registry id, feature snapshot hash, approval of the refit (C90: monthly) |
| active base, score quantiles, mean P(churn), expected churners and lost value | the plan's churn level and the logit shift applied; a drift alert on key feature means (`key_feature_means` in the log) |
| suppressed by the frequency cap; consent source | point-in-time consent per channel, unsubscribes, bounces, global suppression (complaints, legal holds) |
| list size, arms, balance (standardised differences), segment mix, top reasons | channel and creative per customer, incentive and its cost, send / open / click / unsubscribe per contact |
| readout due date; A/A or treatment readout (churn by arm) | incremental revenue and margin per arm, returns netted out, cost per contact, pooled monthly uplift with intervals |
| — | a contact log every later model and readout can join on: who, when, which channel, which offer |
