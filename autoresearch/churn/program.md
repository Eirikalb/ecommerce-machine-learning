# autoresearch: H&M customer churn and short-term value

A Karpathy-style autoresearch brief (see [`../NOTES.md`](../NOTES.md) and [`../hm_program.md`](../hm_program.md)).
The H&M log stands in for a multi-brand fashion retailer: predicted churn and short-term value feed retention
targeting and value-based ad bidding.

**The task.** At a cutoff T, take every customer with at least one purchase in the 180 days before T. Predict
(1) **churn**: no purchase in the 56 days from T, and (2) **value**: spend in those 56 days. The data has purchases
only: no returns, sessions or email engagement.

## Files

| File | Who edits it | What it holds |
|---|---|---|
| `churn_prepare.py` | nobody (fixed) | Windows, population, targets, the leak-proof `Ctx`, metrics, the recency and RFM baselines, the watchdog, logging, `selftest` |
| `churn_train.py` | **the agent** | `fit_predict(ctx)`: features and models |
| `program.md` | the human | This brief |
| `agenda.md` | the agent | What each bet taught |

## Windows

Cutoffs every 56 days. 2019-05-07, 2019-07-02 and 2019-08-27 are training-only. The six test windows:

| T | Phase |
|---|---|
| 2019-10-22 | pre-COVID |
| 2019-12-17 | pre-COVID (outcome spans Christmas and the January sale) |
| 2020-02-11 | COVID onset (outcome spans the March lockdowns) |
| 2020-04-07 | COVID lockdown |
| 2020-06-02 | COVID reopening |
| 2020-07-28 | COVID summer (last T with 56 days of outcome) |

A window's model trains only on cutoffs t with t + 56 ≤ T (`ctx.train_cutoffs`; `ctx.labels(t, ids)` refuses any
other t), and `ctx.tx` holds only transactions before T. `screen` = a fixed 10% customer sample (hash of cid),
windows 2019-12-17 and 2020-06-02, about 20 s. `full` = all customers, six windows.

## Metrics

- **score** = mean over windows of churn **average precision** (PR-AUC). Higher is better. Churn base rates are
  0.55–0.65, so AP is far from 0; compare against the baselines, not against 0.
- `roc_auc`, `top_decile_lift` (churn rate in the top 10% by p_churn ÷ base rate), `value_spearman` (predicted vs
  actual 56-day spend, all customers incl. zeros).
- `worth_saving`: the valuable segment is the top 20% by trailing-180-day spend. Lost value = churn × trailing spend ×
  56/180. worth_saving = share of the segment's lost value held by its top 10% by the targeting score
  (`target`, default p_churn). Random = 0.10.
- Every run also scores the two fixed baselines on the same windows: **recency** (days since last purchase) and
  **RFM** (logistic regression on log R, F, M). `d_recency` prints the per-window gain over recency.
- `--ci` adds a 200-draw Poisson bootstrap per window: 95% intervals of AP for model, recency, RFM and the paired
  differences, written to `results_ci.tsv`.

## Rules for `churn_train.py`

**You CAN** change anything in `churn_train.py`: features, extra training cutoffs (any t with t + 56 ≤ T and
t ≥ 180), sampling, models, objectives, ensembles.

**You CANNOT:**
- Edit `churn_prepare.py`, read the parquet files yourself, or reach data from T on.
  `grep -nE "_load|_outcome|\.base|read_parquet|read_csv|_STATE|np\.load" churn_train.py` must print nothing.
- Use more than `ctx.num_threads` (3) threads, or more than `MEM_HARD_GB` = 3.5 GB (the watchdog kills the run).
  Two other loops share this 16 GB Mac.
- Install packages or use the network.
- Pass anything but `ctx.seed` as the seed of models and samplers (seed noise is measured through it).

## Baselines (full, 6 windows)

| | AP | ROC-AUC | top-decile lift | value Spearman | worth_saving |
|---|---|---|---|---|---|
| recency | 0.7251 | 0.656 | 1.316 | 0.273 | 0.159 |
| RFM logistic | 0.7701 | 0.736 | 1.343 | 0.421 | 0.164 |
| starting GBDT (61e1364) | 0.8103 | 0.755 | 1.505 | 0.451 | 0.174 |

## Keep rule

- Each bet runs on its own branch `bet/<name>` from the current best, for about 2 hours.
- Screen first (`python churn_prepare.py screen --bet C1 --desc "..." --status discard|keep`). Screens catch crashes
  and large losses only; promote plausible ideas to full runs.
- **Merge into the loop branch only if the full score beats the current best by more than 0.0005**, and the change
  does not lose AP in more than 2 of 6 windows. Measured seed noise of a full run (starting GBDT, 61e1364, seeds
  0–2): 0.810288, 0.810544, 0.810660, sd 0.00019; the sd of a difference of two runs is about 0.00027, so 0.0005 is
  about 2 sd. Screen seed sd is 0.0004 on 2 windows.
- Bootstrap intervals (`--ci`) of a single window's AP are about ±0.0015; paired differences between two models on
  the same customers are tighter, about ±0.001.
- Status in `results.tsv`: `keep`, `discard`, `crash`, `base` (baselines and noise runs).
- After each bet, write what it taught in `agenda.md`.

### Added in C144: the early-winner loop's six-part rule, translated

Adopted after C139–C140 showed that three kept steps did not hold on dates never used in development: same season,
DART and market state. Their logged gains were just over the bar. The evidence is in `analysis_keeprule.md`
(`keeprule.py`). The rule comes from `autoresearch/early/program.md`, E131. A change is kept only if all of these
hold:

1. **Two seeds, always.** Judge the change and the current best on the mean of seeds 0 and 1, per window: +0.0005
   and at most 2 of 6 windows down.
2. **Breadth:** at least 5 of 6 windows up on that mean.
3. **Recency:** a gain on the mean of the last two windows (2020-06-02, 2020-07-28).
4. **Part by part.** A bundle of separable parts (two feature families, a feature plus a model change) is kept part
   by part. Each part must pass 1–3 on top of the others.
5. **A second scoring at the deployment's design.** Score the change on the Villoid replica's five samples. A
   change that does not help there may still be kept for H&M, but only after rule 6.
6. **A fresh-period check before anything reaches the money or production.**
   - Score a kept change once against the incumbent on dates that no decision has used, two seeds. If it is lower,
     switch it off.
   - If several parts fail, test the whole model that removing them implies, pre-registered, before changing the
     default (C142, as in the early loop's E132).
   - The four fresh dates of C139 are now used. Next time, use new non-Tuesday dates, or wait for new data. At a
     retailer, run the change in shadow for a month.

Replayed on the kept steps (C144):
- Rules 1–3 reject none. Rule 1 could not be checked for 6 of 10 steps, which had no seed-1 logs.
- Rule 4 rejects C19b's article-level part (+0.0001).
- Rule 6 switches off same season, DART and market state.

## Running

Every run in the foreground under `timeout`:

```
timeout 590 ../../.venv/bin/python churn_prepare.py full --bet C2 --desc "..." --status keep > run.log 2>&1
tail -n 14 run.log
```

## Log

`results.tsv` (untracked; the main session syncs it to the Autoresearch Lab dashboard, so the name and column order
are fixed):

```
commit	score	roc_auc	top_decile_lift	value_spearman	peak_rss_gb	wall_s	status	description	mode	bet
```

`results_windows.tsv` holds the per-window metrics of every run, including `worth_saving`, `ap_recency`, `ap_rfm`.
