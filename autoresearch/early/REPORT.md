# Spotting winning products after 1–3 days of sales: H&M backtest

**Question.** After a new product's first 1–3 days on sale, can we tell which products will be the best sellers over the
following seven weeks? The data is the public H&M purchase log: 31.8M transactions over two years. It has purchases
only: no views, no stock, no returns.

**Why winners are scored within department.** Our first definition took the top 10% of the whole assortment. Then a
model that never saw a single sale caught 47% of the winners, simply by learning that ladies' dresses outsell baby
socks. A buyer already knows that. The useful question is which of *this department's* new launches will win. So a
**winner = the top 10% of its department by units sold on days 7–55 after launch**. We score the 135-odd departments
with at least 30 launches in a window. Random picking catches 10% of winners and about 32% of the winners' units.

## Headline: 7 rolling launch windows, June 2019 to July 2020

Each window is trained only on launches whose 7-week outcome had finished before the window opened. Figures are means
over the 7 windows; ranges are the spread across windows. The per-window 95% bootstrap intervals are in
`rolling_eval.tsv`, and are typically ±0.04–0.06. Model = `early_train.py` at 0188024 (I1), seed 0; the earlier
c6493d5 model is shown for comparison.

| Signal available | Winners caught, W = 0 / 1 / 2 / 3 days | Future units captured, W = 0 / 1 / 2 / 3 |
|---|---|---|
| Random | 0.09 at every W | 0.33 at every W |
| Before launch: attributes, season, price (W=0 model) | 0.16 / – / – / – | 0.44 / – / – / – |
| Before launch + text + images (sibling W=0 model, d53a95a) | 0.21 / – / – / – | 0.49 / – / – / – |
| **Naive:** sort by units sold | – / 0.18 / 0.23 / 0.24 | – / 0.49 / 0.54 / 0.56 |
| Purchases-only best (32857a7: attributes, text, sibling history, launch waves) | – / 0.25 / 0.29 / 0.31 | – / 0.56 / 0.61 / 0.63 |
| With images (I1, 0188024: + CLIP images, weather) | – / 0.26 / 0.30 / 0.30 | – / 0.58 / 0.62 / 0.63 |
| **Final: I1 + buyer signals (E18a, 0b60695: repeat-day and multi-unit buyers)** | – / **0.26 / 0.29 / 0.31** | – / **0.60 / 0.63 / 0.63** |

Seed 0, mean over the 7 windows (`robustness.md`, `robust.py`). The 7-window score (units captured, mean of
W=1–3): purchases-only 0.5991, I1 0.6126, E18a 0.6182. Over 4 seeds: I1 0.6126 / 0.6122 / 0.6144 / 0.6135
(mean 0.6132); E18a 0.6182 / 0.6208 / 0.6144 / 0.6204 (mean 0.6184, +0.0053, seed-averaged score up in 7/7
windows). The image gain is almost all in days 1 and 2, when there are only one or two sales to go on; the buyer
signals (did an early buyer come back on another day, or take two?) add most at day 1.

**Style level** (a buyer decides per style: colours of one style launched within 7 days pooled, units captured
within department, `style_uc` in eval_v2): naive 0.598, purchases-only 0.751, I1 0.765, E18a 0.763. A model
trained on style totals directly (E7b) did worse at both levels than summing article predictions.

**Robustness of E18a** (department bootstrap within each window, 1000 draws, paired across models):
- vs naive: +0.086 [+0.061, +0.112] over all 7 windows. Ahead in 6/7 windows; the exception is Feb–Apr 2020
  (−0.026 [−0.079, +0.023]), whose launches ran into the lockdown.
- vs purchases-only: +0.018 [+0.008, +0.030] (P > 0.999). Pre-COVID +0.019 [+0.004, +0.035], COVID +0.017
  [+0.000, +0.034]. Up in 6/7 windows (Jun–Aug 2019 −0.001). (I1 alone: +0.013 [+0.001, +0.025].)
- Per-window intervals on the score itself are ±0.05–0.07, so single windows say little; the pooled numbers carry
  the conclusion.
- Memory: peak RSS 1.9–2.7 GB per window (seed 2 reached 2.71 GB, above the 2.5 GB loop target but under the
  3.0 GB harness cap).

- **Model vs naive.** The model beats the naive sort in all 7 windows on winners caught, at every W, by about +0.07
  on average. On units captured it wins 6/7 at every W. The loss is the Feb–Apr 2020 window, whose launches ran
  straight into the lockdown.
- **Stability.** Pre-COVID windows (Jun 2019–Jan 2020) average 0.25 / 0.30 / 0.33 winners caught; the COVID windows
  (Feb–Jul 2020) average 0.24 / 0.28 / 0.28. In spring 2020, 86% of early sales were online while stores were shut,
  and early sales then predicted later sales less well. Correlation within department fell from 0.35 to 0.25.
- **Ceiling.** Sampling noise is not the limit: a model that knew true demand would capture about 99.7% of units.
  The limit is information. The day-3 model is worth about a week of waiting for the naive sort (naive after 7 days:
  0.54). Training the same features inside the test window, with no time shift, reaches only about 0.61–0.64.

## What three rounds taught us

1. **Whole assortment** (47 runs): the scores looked impressive (0.75 units captured), but were mostly "department
   size". The pre-launch model caught 47% of winners.
2. **Product group** (7 runs): the groups are still too coarse. "Upper body" mixes ladies' and kids' wear, so
   pre-launch still caught 41%.
3. **Department** (about 55 runs): pre-launch falls to 16%, near random. Only here does the value of early sales show
   honestly.

Lesson: two changes that improved the main test window did *not* hold one window earlier, and were reverted. A
6-bet agenda scored on all 7 windows (analogs, text embeddings, trendsetter customers, censoring, LambdaRank, and
near-misses) found nothing that beats the model by the +0.004 merge bar; it only simplified it (0.5923 -> 0.5949). With
about 25 winners per department per window, small gains are hard to tell from noise. Every keep now has to hold in
both windows.

## What mattered

- **The objective:** Tweedie regression on raw units, rather than log units, which puts the weight on the big
  sellers.
- **History of earlier colours of the same product,** point-in-time: how they sold in their first 28 days.
- **Seasonal department prior** (department × launch month), and **launch price relative to the department.**
- **Product text** (TF-IDF of name + description): the only gain that held in both windows (+0.005 units captured in the main window, +0.008 one window earlier).
- **Early units relative to same-group launches of the past week** (removing it costs 0.003 over 7 windows).
- **Product images** (CLIP ViT-B-32 embedding → out-of-fold ridge to the department-relative outcome, + 8 PCA
  dims): +0.018 on its own, the largest single gain (sibling branch, ported here).
- **Launch waves:** the other colours of the same style launched in the same week, pooled (a style-level forecast
  times an empirical-Bayes colour share), as features: +0.004; removing it from the final model costs 0.0035.
- **Stockholm weather** over the early days (temperature, anomaly vs normal, rain, sun): helps pre-COVID windows,
  hurts the lockdown windows; about neutral once images are in.
- **Where it still fails** (`error_analysis.md`): dresses are 30% of the lost winner units, and there the model
  is no better than the naive sort by day 3. Spring 2020 (lockdown) launches: no edge over naive. Missed winners
  sold a median of 4 units in 3 days, caught ones 11.
- **What did not help:** buyer profiles, buyer "taste" and trendsetter scores, analog (nearest-past-launch)
  features, text embeddings beyond the supervised text score, colour trends, geographic spread, launch-drop size,
  un-censored labels, ranking objectives (LambdaRank), Poisson–Gamma shrinkage of early rates, exposure
  normalisation (same-day cohort, weekday), tilting toward the raw early count, a second "growth" image score,
  feature-diverse ensembles and most tuning. A department offset and a sold-out share of
  earlier colours looked useful in one window but not over 7, so they were removed. See `agenda.md`.

## All bets on the 7-window score (merge bar +0.004, no fall in more than 2 of 7 windows)

| Bet | Best variant | Change | Verdict |
|---|---|---|---|
| E1 analog forecasting (nearest past launches) | 20 same-dept analogs | −0.002 | no |
| E2 text embeddings (TF-IDF SVD) | 16 dims | +0.004, falls 3/7 | no |
| E3 trendsetter customers | point-in-time hit rate | −0.003 | no |
| E4 censoring / sell-out | un-censored labels | −0.0006 | no |
| E5 within-department ranking (LambdaRank) | 0.3 rank blend | −0.008 | no |
| E6 near-misses and ablations | remove dept offset + sold-out share | +0.0025 | merged as simplification |
| E7 launch waves (style forecast × colour share) | two-level outputs as features | +0.004 | **merged** |
| E8 Poisson–Gamma shrinkage of early rates | model-based prior | −0.002 | no |
| E9 exposure normalisation (same-day cohort, weekday, online share) | weekday | −0.0003 | no |
| E10 product images (sibling branch) | CLIP ridge score + 8 PCA dims | +0.018, 7/7 up | **merged** |
| E11 Stockholm weather | 4 daily features | −0.0002 alone; +0.003 with E7d (2 seeds +0.004) | **merged** with E7d (C1) |
| E12 tilt toward the raw early count | b = 0.15 | +0.005 in-sample, −0.005 leave-one-window-out | no |
| E13–E16 (growth image score, mixed ensemble, smaller trees, seasonal image target) | – | −0.002 … +0.002 | no |
| E17 ensemble purchases-only + images (rank or log blend) | log 0.6 / 0.4 | +0.003 (leave-one-window-out) | no |
| E18 customer-level early signals | repeat-day + multi-unit buyers | +0.005 seed 0, +0.0053 over 4 seeds, 7/7 | **merged** |
| E19 department-specific models (3 largest departments) | 0.5 / 0.5 blend with global | −0.004 | no |

**What worked:** information the purchase log does not already contain (product images, product text, weather),
and pooling the sparse early sales across the colours of one style. **What didn't:** re-describing the same early
counts in new ways (shrinkage, cohort normalisation, analogs, tilts), customer-level signals (too few early buyers
per article), ranking losses (they drop the unit magnitudes the metric rewards), and tuning. A single extra feature
moves one window by ±0.01–0.025 at random, so only effects of roughly +0.01 show through cleanly.

## Caveats

- **Stock-outs are invisible.** A product that sold out on day 10 looks like a weak seller, so the target is censored
  demand. We tried proxies ("a strong week, then 7 days of zero sales"); they helped a little, and only as a feature
  of earlier colours. In practice this biases the scores against true winners that were under-bought.
- **No sizes and no returns.** A winner by gross units may be a returns problem.
- **Single seed, H&M only.** Intervals are per window; the model–naive gap is consistent in direction, but the
  per-window intervals overlap.

## What a real retailer would need

Views, add-to-cart and conversion per impression in the first hours, which is far richer than 1–3 purchases. Stock
and sell-through per size, to un-censor demand. Returns. Promotion and marketing exposure, and store distribution
(how many doors carry the item). With those, the early signal is much stronger than what purchases alone can show.

## Honest judgment

With purchases alone, 1–3 days of sales are worth something, but not a lot. A simple sort by early units catches
17–24% of a department's winners, against 10% at random. A model on the same data plus product attributes, sibling
history and text catches 24–31%: about **+6–7 points over the naive rule, consistently across seasons**, and roughly
equal to waiting a week. That is enough to prioritise reorders or reallocate stock within a department. It is not
enough to bet buys on. The bigger gains will come from adding the missing data above, not from more modelling of
purchases.
