# autoresearch: H&M early winners

The brief for an autoresearch loop (Karpathy style, see [`../NOTES.md`](../NOTES.md)) on the early-winner task from
`hm_fashion_exploration.ipynb`, section 4. Its structure follows [`../hm_program.md`](../hm_program.md).

**The task.** A new article goes on sale. After its first W days of sales (W = 1, 2, 3), predict whether it will be a
top-10% seller *within its department* by units sold on days 7–55 after launch. The data has purchases only: no
stock, views or returns.

**History.** Phase 1 (harness 57662ab, log `results.tsv`, 47 runs) scored winners across the whole assortment. On
2026-11-27 the human switched the primary metric to within-group winners (harness commit after 97dc2ea, log
`results_wg.tsv`, 7 runs, best 0.717477 at b3c5a5d). Later on 2026-11-27 the human switched again, to
**department-level** winners (log `results_dept.tsv`). Both were one-time, human-authorised harness changes;
`early_prepare.py` is frozen again.

**Test period caveat.** The val test window is spring–summer 2020 (launches 2020-03-09 to 2020-07-29), the first
COVID lockdowns and store closures. Absolute numbers are less representative of a normal season; lean on `check`
mode (autumn–winter 2019) when judging whether a result generalises.

## Files

| File | Who edits it | What it holds |
|---|---|---|
| `early_prepare.py` | nobody (fixed) | Eligible set, target, time split, the leak-proof data view, the scorer, `report()`, the watchdog |
| `runseeds.sh` | nobody (fixed) | Runs `early_train.py` with seeds 0..4 and prints the mean score |
| `early_train.py` | **the agent** | Features and models. Produces one prediction per test article for W = 0, 1, 2, 3 |
| `program.md` | the human | This brief |

### What `early_prepare.py` fixes

- **Eligible articles:** `first_sale` (the first date the article appears in the data) ≥ data start + 56 days, so the
  launch is observed, and ≤ data end − 56 days, so there are 56 days of follow-up.
- **Target:** units sold at age 7..55, where age = days since `first_sale`.
- **Target:** lives in `compute_target(rows)`, the single place to swap in a stock-aware target later (sell-outs make
  raw sales a censored demand signal at a real retailer).
- **Winners:** the top 10% of test articles by target **within each `department_no`**. Only departments with at least
  30 test articles are scored: 135 departments, 10,825 of 12,336 test articles in val (144 departments in check). So
  each scored department's top 10% has at least 3 articles. Training uses every article.
- `report()` also prints the earlier phases' views as references: `aa_w*` (whole assortment) and `pg_w*` (merged
  product groups, 9 groups; `product_groups()` in `early_prepare`). `ref_dept_prior` is constant within a department,
  so under department-level scoring it carries no information (winners_caught ≈ 0.10).
- **Scoring is within department:** per department take the true and predicted top 10%, then pool. `units_captured` = Σ_groups
  future units in the predicted top 10% ÷ Σ_groups future units in the true top 10%. `winners_caught` = caught ÷
  winners, pooled. `rank_corr` = article-weighted mean of per-group Spearman.
- **`report(preds)`** takes `{0: p0, 1: p1, 2: p2, 3: p3}`. Each is an array in `split.test.index` order, or a Series
  indexed by `article_id`. Higher means more likely a winner. Key 0 is the attributes-only (pre-launch) model.
- **Watchdog:** peak RSS > `MEM_HARD_GB = 3.0` or wall time > 1.2 × `TIME_BUDGET` (300 s) prints `BUDGET_KILL` and
  exits. Another loop shares this 16 GB Mac. The baseline peaks at about 1.9 GB.

## Leakage check (done before the harness was frozen)

The notebook's attributes-only model (W = 0) has rank_corr 0.829 and catches 47% of winners with no sales data. That
looked suspicious, so it was checked:

- **Not a bug.** `first_sale`, eligibility and the split are built correctly. No train target window overlaps the
  test period. Test articles never appear in the training transactions. The launch date carries almost nothing
  (launch month + weekday alone: winners_caught 0.12).
- **It is the product hierarchy.** `department_no` alone explains 72% of the variance of log1p(target) in the test
  set (55% in train). A model on department alone gets rank_corr 0.82 and winners_caught 0.46. Baby/Children are 33%
  of test articles and have zero winners: their median target is 3 units. Menswear (10% of articles) has 0.6%.
  Ladieswear is 38% of articles but 76% of winners. So a ranking across all departments is mostly a ranking of
  departments. `report()` therefore prints a fixed `ref_dept_prior` line: the train mean of log1p(target) per
  department. In val it scores units_captured 0.646 and winners_caught 0.450.
- **Two smaller effects.** (1) Launches on Sunday sell about 60% less than Monday launches. (2) About 4% of test
  articles have an old `product_code` (< 600000) and probably existed before the data starts but sold too rarely to
  appear in the first 56 days. They count as "launches" but are slow sellers (13% have target 0). Both are
  properties of the data, not leaks, and the task definition was kept as is.
- **Consequence.** The harness was not changed, so the numbers reproduce the notebook exactly with seed 0: W=1/2/3
  `winners_caught` 0.490 / 0.533 / 0.539, `units_captured` 0.705 / 0.747 / 0.752, W=0 rank_corr 0.829,
  winners_caught 0.471. Keep in mind that every metric here rewards getting the department right. Within one
  department, early sales matter much more than these totals suggest.

## Within-group finding (2026-11-27)

Does the pre-launch model's skill vanish once winners are defined within a category? Seed 0, 3 groupings:

| Winner groups | W=0 caught | W=1 | W=2 | W=3 | W=0 units | W=1..3 units |
|---|---|---|---|---|---|---|
| whole assortment (phase 1) | 0.471 | 0.530 | 0.547 | 0.551 | 0.673 | 0.743 / 0.757 / 0.764 |
| product group, merged (primary now) | 0.412 | 0.465 | 0.491 | 0.518 | 0.609 | 0.680 / 0.705 / 0.731 |
| index group × product group (41) | 0.238 | 0.314 | 0.317 | 0.346 | 0.495 | 0.599 / 0.610 / 0.632 |
| department, ≥ 30 test articles (135) | **0.165** | 0.243 | 0.260 | 0.272 | 0.425 | 0.523 / 0.552 / 0.584 |

(Rows 2–4 use the current best `early_train.py`, 97dc2ea. Random picking catches 0.10.)

- **Product group is too coarse to remove the hierarchy.** "Garment Upper body" mixes Ladieswear with Baby/Children,
  so the attributes model still catches 41% of winners before launch.
- **Within department, W=0 falls to 0.165,** close to random, while W ≥ 1 stays at 0.24–0.27. So once "dresses vs
  socks" and "ladies vs kids" are taken away, nearly all the skill comes from early sales.
- **That is why the primary metric is now department-level.** Baseline under it (b3c5a5d, seed 0): W=0 catches
  0.165 of winners (units 0.426); W=1/2/3 catch 0.261 / 0.286 / 0.271 (units 0.544 / 0.561 / 0.564). Naive early
  units: 0.181 / 0.207 / 0.214. Check mode: W=0 0.145, W=1/2/3 0.219 / 0.266 / 0.272.

## Rules for `early_train.py`

**You CAN:** edit `early_train.py`, which is the only file you edit. Features, models, objectives, target transforms,
one model across W or one per W, ensembles: everything is fair game.

**You CANNOT:**
- Edit `early_prepare.py` or `runseeds.sh`, or read the parquet files or CSVs yourself.
- Touch anything private in `early_prepare` (names that start with `_`, such as `_STATE` or `split._test_rows`), or
  set `EARLY_MODE`. `grep -nE "_STATE|_test_rows|_evaluate|EARLY_MODE|read_parquet|read_csv" early_train.py` must
  print nothing.
- **Use information from after a test article's prediction time.** A test article launched on day d is scored as if
  predicted at the end of day d + W − 1. Its features may use `split.tx` (all before test_start), its own
  `test_early(W)` rows, and other test articles' `test_early(W)` rows only where `day <= d + W − 1`. For example, a
  "sibling launches this week" feature must not count siblings that launch later. Build train features with the same
  point-in-time rule (data up to the train article's own day d + W − 1), or the model learns from signals it won't
  have at test time.
- Use more than `NUM_THREADS = 4` threads (pass `num_threads=NUM_THREADS` to LightGBM), install packages, or use
  the network. Available: pandas, numpy, pyarrow, scipy, lightgbm, scikit-learn if present.
- Pass `random_state=SEED` (or `seed=SEED`) to every model and every sampler, so `runseeds.sh` gives seed variation.

## The metric and the keep rule

- **`score`** = the mean **within-department** `units_captured` over W ∈ {1, 2, 3}, scored departments only. Higher
  is better. `results_dept.tsv` calls it `mean_score`.
- **Measured seed noise** (b3c5a5d under the department metric, seeds 0–4): 0.556222, 0.559423, 0.556961, 0.560812,
  0.564188. Mean 0.559521, sd 0.0032. (Product-group phase: sd 0.0040; phase 1: sd 0.0015.)
- **Every experiment runs `./runseeds.sh` (5 seeds, about 75 s)**, and the decision uses `mean_score`, the 5-seed
  mean. The sd of a 5-seed mean is about 0.0014, and of the difference of two such means about 0.0020.
- **Keep** if `mean_score` beats the current best by **≥ 0.0040** (about 2 sd of the difference).
- **Borderline changes (+0.0020 to +0.0040 on the 5 seeds):** rerun on 5 more val seeds (`EARLY_SEED=5..9`) and in
  `check` mode on 3 seeds (0–2), with the current best measured the same way. Keep only if the 10-seed val mean beats
  the current best's 10-seed mean by **≥ 0.0020** *and* the 3-seed check mean does not fall. (Added 2026-11-27 at the
  human's request, after a +0.0088 val keep failed to hold in check mode and was reverted. This is the one sanctioned
  use of check mode in decisions.)
- **Every keep must also hold in check mode** (added 2026-11-27 by the agent, after two +0.004–0.009 val keeps, the
  colour trend and the text winner classifier, both fell in check mode): before a keep stands, run check mode on
  seeds 0–2. If the 3-seed check mean falls below the current best's, revert it.
- **Simplicity:** a gain under 0.006 that adds a lot of fragile code is probably not worth it. Deleting code at equal
  score (within 0.002) is a keep.
- Also watch the per-W lines, `w0_attrs_only` and the `aa_*` / `pg_*` lines. They are not part of the decision, but write a
  note when a change helps one and hurts another.

### Design / confirmation keep rule for the 7 rolling windows (added 2026-11-30, E33; see `HOLDOUT.md`)

Re-using all 7 windows for every keep let a trained probe through whose day 1–3 gain the August 2020 holdout did not
confirm (E30). From now on, a bet scored on the 7 rolling windows (`eval_v2.py full`, or `inner_check.py`) is kept
only if:

1. **Design pick on windows 0–3** (Jun 2019–Jan 2020). Tune, compare variants and choose on these windows only. The
   chosen variant's gain over the current best, averaged over windows 0–3, must clear
   **bar(n) = 0.004 + 0.001 · log2(n)** on the two-seed mean, and be positive on **both seeds (0 and 1)**. Here n is
   the number of variants tried in this bet's family so far, counted from the log, including this one. Examples:
   n = 1 → 0.004, n = 4 → 0.006, n = 16 → 0.008.
2. **Confirm once on windows 4–6** (Feb–Jul 2020). Score the chosen variant there once, and only after the design
   pick. Keep it if the two-seed mean gain over windows 4–6 is above 0 and both seeds are positive. Report the
   windows 4–6 gain as the effect size: it was not used to choose, so it is not inflated by the pick. If it fails,
   the bet is discarded. Don't re-tune and re-confirm on the same windows.
3. **Pre-launch (W=0) changes** use the same rule on W=0 units captured.
4. **Trained probes (GPU networks)** need their per-window outputs cached. Both seeds must use fresh realisations,
   because realisation noise (±0.003) is as large as the base bar.
5. **The August 2020 holdout** (`holdout.py`) is scored at most once per shipped default, never to choose between
   variants.

Applied after the fact to this loop's photo components (`inner_check.py`, `inner_check.txt`, `results_inner.tsv`):
photos as ridge + PCA and the photo + text network would still have been kept. PCA on top of the ridge (+0.004)
would not. The confirmation windows had already been seen when these were first kept, so this check is optimistic.
It binds only future bets.

## Output

`runseeds.sh` prints seed 0's block (within-group lines, then `aa_*` all-assortment and `dept_*` within-department
references), then the per-seed scores. Phase-1 example (the line set has grown since):

```
w1:               units_captured 0.7052  winners_caught 0.4899  rank_corr 0.8371
w2:               ...
w0_attrs_only:    units_captured 0.6728  winners_caught 0.4712  rank_corr 0.8292
ref_naive_w1:     ...           (fixed reference: rank by early units)
ref_dept_prior:   ...           (fixed reference: department mean)
wall_seconds:     11.4
peak_rss_gb:      1.52
seed0: 0.734844
seed1: 0.737372
seed2: 0.737393
mean_score: 0.736536
```

Read it with `tail -n 25 run.log`. A crash prints `CRASH`, the traceback tail and `mean_score: 0.000000`.

## Logging

`results_dept.tsv` (tab-separated, untracked by git) for the department phase. `results.tsv` (all-assortment) and
`results_wg.tsv` (product group) are the frozen records of the earlier phases. One row per experiment, same header in both:

```
commit	mean_score	w1_uc	w2_uc	w3_uc	w1_wc	w0_uc	peak_rss_gb	wall_s	status	description
```

`w*_uc` = units_captured and `w1_wc` = winners_caught at W=1 (all from seed 0); status is `keep`, `discard`, `crash`
or `budget`. The description is short and has no tabs.

## The loop

LOOP FOREVER:

1. Check the git state: branch and commit.
2. Edit `early_train.py` to try one idea.
3. Commit it.
4. Run `./runseeds.sh > run.log 2>&1`. Never let the output flood your context.
5. Read `tail -n 25 run.log`. On a crash, read the traceback, fix a trivial bug and re-run. If the idea itself is
   broken, log `crash` and move on.
6. Log the run in `results_dept.tsv`.
7. Keep by the rule above (the branch advances), or `git reset --hard` to the last kept commit.

**NEVER STOP.** Don't ask whether to continue. When you run out of ideas, look at where the misses are (which
departments, which launch weeks, which W) and combine near-misses.

Ideas, roughly by expected payoff:
- Department and section context: a department prior from train, the department's recent sales trend before launch,
  and the article's rank within its department and launch week.
- The sibling `product_code` history: units of earlier colours of the same product in their first weeks.
- Buyer quality in the first W days: repeat buyers, buyers' past spend and purchase counts, buyers' age, the share
  of buyers who bought this department before.
- Sales shape: units by day, the day-over-day slope, online vs store per day.
- Price relative to the department, and price vs the sibling product.
- Target transforms and objectives: log1p regression, ranking objectives, a classifier for top 10%.
- One model across all W with W as a feature vs one model per W; more trees with a lower learning rate.

## Guarding the test window (for the human)

The agent sees only the `val` split. Every ~10 keeps, the human runs the current best in check mode:
`EARLY_MODE=check EARLY_SEED=0 .venv/bin/python early_train.py`. That tests on launches between the 60th and 80th
percentile (2019-10-20 to 2020-03-09) and trains on launches before 2019-08-25. Append the score to the untracked
`check.tsv`. If `check` stops rising while `val` keeps rising, the loop is fitting the test window. Phase-1 check
mode (all-assortment): 57662ab 0.751953, 97dc2ea 0.768081. Product-group check numbers are in `check_wg.tsv`; department-level ones go in `check_dept.tsv`.
