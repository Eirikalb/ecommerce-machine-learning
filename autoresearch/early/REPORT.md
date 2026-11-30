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

> **Current model (E126: back to the model before E117).** E18a-lean with the E43/E49 pre-launch model and the
> ViT-B/32 photo features; `IMG_L14` and `IMG_MLP` off.
> - **7-window score over four seeds: 0.6194** (0.6210 / 0.6219 / 0.6184 / 0.6164).
> - **Pre-launch (W=0) units captured:** 0.522.
> - **Untouched August 2020 holdout, four seeds: 0.658** (0.649–0.666) vs 0.527 for the rule of thumb.
> - **Villoid replica, five samples:** 0.479 vs 0.376 (+0.103).
> - **Money:** `CASE_NUMBERS.md` §1 and `VILLOID_WORTH.md` §2f: 2.6–8.1 MNOK a year at Villoid's calibrated cost.
>
> E117 (the images loop's photo recipe) won the 7 windows by +0.0108 over four seeds (0.6302), but lost the holdout
> at all four seeds (0.621). The loss is in its photo + text network, so it is switched off (E126 below).
>
> The tables below are the record of the model as it stood at E18a, before the later merges.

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

## How far to trust it (E27–E31)

**Untouched holdout (E27).** The latest launches the data allows, after all 7 windows and never used for any choice:
launches 1–18 August 2020. The data ends 22 September, so the outcome is **weeks 2–5 (days 7–34), not 2–8**, and
departments with at least 10 launches are scored (72 departments, 1,195 launches). Scored once, no tuning
(`window_dump.py`, `score_npz.py`):

| Aug 2020 holdout, 4-week outcome | Units captured, mean day 1–3 | Winners caught day 1 / 2 / 3 |
|---|---|---|
| Naive sort | 0.527 | 0.10 / 0.20 / 0.16 |
| I1 (images) | 0.634 | 0.25 / 0.28 / 0.28 |
| E18a | 0.633 | 0.24 / 0.29 / 0.27 |
| **Lean model + E43/E49 pre-launch model (E40 / E83; the default; four seeds, E126)** | **0.658** (0.649 at seed 0) | – |
| E117 (switched off after E126; four seeds) | 0.621 (0.604 at seed 0) | 0.25 / 0.28 / 0.24 (seed 0) |

E18a − naive = **+0.106 [−0.019, +0.228]** (department bootstrap). The same models on Jun–Jul 2020 under the same
4-week outcome: +0.117 [+0.031, +0.205]. The edge carries over to unseen launches at the same size as in-sample,
but 18 days of launches are too few to pin it down; I1 and E18a are indistinguishable there.

**A much smaller retailer (E28).** Customers were kept at random (all their purchases) at 2%, 5% and 20% of H&M's
volume; the model was retrained and scored on each sample, 7 windows, harness rule (`make_subsample.py`,
`scale_curve.py`, chart `scale_curve.svg`):

![Edge over the naive sort at smaller volumes](scale_curve.svg)

| Customers kept | Transactions | Median units, days 1–3 / weeks 2–8 | Naive | Model | Edge | Windows up |
|---|---|---|---|---|---|---|
| 2% | 0.6M | 1 / 3 | 0.400 | 0.505 | +0.104 | 7/7 |
| 5% | 1.6M | 1 / 5 | 0.451 | 0.547 | +0.096 | 7/7 |
| 20% | 6.4M | 1 / 12 | 0.492 | 0.593 | +0.101 | 6/7 |
| 100% | 31.8M | 3 / 47 | 0.532 | 0.618 | +0.086 | 6/7 |

Both rules get worse as volume falls, but **the model's edge over the naive sort does not shrink**. At a retailer
the size of a 2–5% H&M sample, early sales are 1–2 units, so the photo, text and history carry the ranking. The
caveat: the sample keeps H&M's full assortment, photos and history, which a small multi-brand retailer would have
only for its own brands (next point).

**A brand the retailer has never sold (E29).** One index group at a time was treated as a new brand: its train
launches, transactions and launch history were removed, and only its own departments were scored (`brand_eval.py`):

| Held-out group | Naive | Model, group never seen | Model, group seen in training |
|---|---|---|---|
| Ladieswear | 0.543 | 0.562 (+0.019, 4/7 windows) | 0.644 |
| Divided | 0.493 | 0.484 (−0.009) | 0.548 |
| Menswear | 0.544 | 0.489 (−0.055) | 0.655 |

**The model does not transfer to a new brand.** Without the brand's own history it is no better than the naive
sort. Before launch it is close to random (0.33–0.39). Its edge is learned per brand: department priors, what the
brand's winning photos and descriptions look like, earlier colours. For a new brand, use the naive sort until it
has a season of sales of its own.

**Forecast ranges for stock decisions (E30).** LightGBM quantile models give P10/P50/P90 of weeks 2–8 units on the
E18a features (`quantile_dump.py`, `quantile_eval.py`, `quantiles.md`). Raw, the ranges are too narrow: 71% of
outcomes fall inside P10–P90 (target 80%), because launches in a test window sell less than the training history
suggests. A fixed widening in log space (P10 × e^−0.38, P90 × e^+0.07, chosen on 6 windows and tested on the 7th)
brings coverage to **80.0% at day 1 and 80.2% at day 2**. The calibrated range is a factor of about 11 from P10 to
P90, against 25 for a no-model range (the department's spread of past outcomes), with 9–12% lower pinball loss. For
a buyer: on day 1, an article forecast at P50 = 100 units will, 8 times in 10, sell between about P10 and P90.
Budget the initial buy near P50 and keep reorder capacity for the gap to P90.

**Lean model (E31).** E18a with one feature group removed at a time (7 windows, seed 0, vs 0.6182):

| Removed | Score | Change | Windows down |
|---|---|---|---|
| Product images (CLIP) | 0.5996 | −0.019 | 6/7 |
| Launch waves (E7) | 0.6131 | −0.005 | 6/7 |
| Weather | 0.6134 | −0.005 | 6/7 |
| Customer signals (E18) = I1 | 0.6126 | −0.005 (4 seeds) | 7/7 seed-averaged |
| TF-IDF text score | 0.6210 | +0.003 (2 seeds: +0.002) | 3/7 and 4/7 |

The minimal model within 0.003 of the best is **E18a without the text score**: once the photo is in, the
description adds nothing on average (it still helps in the COVID windows, so E18a keeps it). Every other group
costs at least 0.005. Without the launch waves the model runs twice as fast for 0.005 less.

**Lean model merged (E36).** Dropping the text score held at three seeds (+0.0029, +0.0011, +0.0040; 3-seed
mean 0.6204 vs 0.6178), so the default `early_train.py` is now E18a without it (efdb70f). The tables in this
report were computed on E18a; the two differ by less than seed noise, except that the lean model is 0.02–0.04
weaker in the Feb–Apr 2020 lockdown window.

**A new brand's onboarding (E32).** E29 removed a brand's whole history. Here the brand joins k weeks before the
test period: the model sees its last k weeks of launches and sales (`onboard_eval.py`, chart `onboarding.svg`;
windows 1, 3, 5, 6). With an 8-week outcome, a launch only becomes a labelled example after 8 weeks, so 4 weeks
means sales history only, and 12 / 26 weeks mean about 4 / 18 weeks of labelled launches.

![New-brand onboarding](onboarding.svg)

| Brand | Naive | Never sold | 4 weeks | 12 weeks | 26 weeks | Full history |
|---|---|---|---|---|---|---|
| Ladieswear | 0.523 | 0.569 | 0.576 | 0.608 | 0.619 | 0.658 |
| Divided | 0.464 | 0.506 | 0.508 | 0.537 | 0.532 | 0.557 |
| Menswear | 0.552 | 0.500 | 0.522 | 0.544 | 0.591 | 0.682 |

The model passes the naive sort once it has about **12 weeks of the brand's history** (26 for Menswear). By 26
weeks it has closed **half the gap** to a brand it knows fully. Brand-relative features (E33: image and text scores
z-scored within the brand, price percentile within the brand) did not speed this up (±0.01, mixed), and cost
0.002 on the 7-window score.

**Newsvendor value (E34).** Set the whole weeks 2–8 stock after 2 days of sales, ordering each product's
calibrated quantile at the critical ratio. Each unsold unit costs (1 − CR)/CR of a sold unit's margin. Compare
with spreading the same total by sales so far (`newsvendor.py`):

| Critical ratio (assumed margin vs leftover cost) | Model ranges (newsvendor) | Model point forecast, same volume | Naive, same volume |
|---|---|---|---|
| 0.5 (leftover costs a full margin) | 41.1% | 41.9% | 21.3% |
| 0.6 | 49.1% | 49.6% | 30.3% |
| 0.7 | 57.4% | 57.8% | 39.6% |

Profit as % of the best possible gross margin, pooled over 7 windows; the model is ahead in 7/7 windows at every
ratio. This is a much larger gain than E26's (+1.5%), because there 70% of the stock was already committed evenly
before launch. Here none is, so the allocation carries the whole decision. The ranges and the point forecast
allocate equally well; the value is in having the forecast.

## Operating decisions (E37–E41; `ops_sim.md`, `colour_split.md`, `shap_appendix.md`)

- **Losers (E37).** Flagging the bottom 20% of each department at day 2: precision 0.40 vs 0.31 naive (bottom 10%:
  0.28 vs 0.17). But at the notebook's event-study elasticity (−1.06; a 33% cut lifts demand ×1.53), a markdown
  keeps revenue about flat and uses stock that would fetch the 0.20 outlet price. So an early markdown costs margin
  (55.6% → 53.3% of the maximum with model flags), and even a perfectly targeted week-4 markdown costs 0.3 points.
  Assumptions: price 1, cost 0.40, demand even over weeks 2–8 and not capped by stock. The early-loser signal is
  worth more for cancelling reorders than for cutting prices.
- **Colours within a style (E38, 4,035 multi-colour waves).** Splitting a correctly sized style quantity after 2
  days: model 77.2% of the maximum profit at CR 0.6, even split 73.2%, split by each colour's early sales 67.3%
  (worse than even; 7/7 windows model > naive). With 70% already split evenly before launch, model ≈ naive.
- **Operating P&L (E39).** Product by product over each window: model rules (newsvendor stock + early model
  markdown) earn 57.6% of the maximum gross margin vs 46.3% for naive rules (naive stock + perfect week-4
  markdown): **+11.3 points, 7/7 windows**. Model stock with no early markdown: 59.4%.
- **Lockdown launches in training (E40).** Removing Mar–Jun 2020 launches: Jun–Jul 2020 window 0.614 → 0.609,
  Aug holdout 0.649 → 0.667, both within noise. The pre-launch (W=0) model improves without them in both
  (0.43 → 0.48, 0.44 → 0.48). Shock periods mislead the priors, not the early-sales signal.
- **Explanations (E41).** SHAP values relative to the department (a model without the launch-wave summaries, which
  bundle the other signals): photo 22% (with its PCA dims), share bought online 12%, sales vs similar launches 7%,
  price vs department 7%, colour 6%. Of the 20 most confident day-1 winners 9 won (chance: 2); of the 20 most
  confident losers 10 ended in the bottom fifth (chance: 4).

## Training weights, pre-launch planning, sensitivity, lead time (E42–E45)

- **E42 time-decay weights hurt.** Half-life 52 weeks: windows 0–3 −0.008 vs the lean model's 3-seed means; 26 weeks:
  −0.003 (window 6: 0.587 vs 0.614). Old launches still teach the model. Down-weighting lockdown launches (×0.25)
  costs W=1–3 a little (window 6: 0.609 vs 0.614) but lifts the pre-launch model (W=0 0.434 → 0.473).
- **E43 pre-launch planning model (merged; W=1–3 unchanged).** The W=0 model now uses all pre-launch information
  (attributes, season, TF-IDF text score, image score + PCA, earlier colours of the style, department × month prior),
  with lockdown launches ×0.25. W=0 units captured **0.436 → 0.494** (6/7 windows up); top-10% winner rate
  **0.160 → 0.213** (random 0.092).
- **E44 sensitivity of the +11.3-point P&L gap** (`ops_sens.md`): critical ratio 0.5 / 0.8 → +8.4 / +12.8; outlet
  salvage 0.1 / 0.4 → +12.6 / +8.5; markdown depth 20% / 50% → +12.1 / +10.1; elasticity −0.6 / −1.6 → +11.3 /
  +11.2. The smallest of 16 corner combinations is +1.8 (CR 0.5, salvage 0.4, depth 50%, elasticity −1.6; 5/7).
- **E45 supplier lead time.** Reorder decided after 2 days, arriving L weeks later (demand before arrival served
  from pre-launch stock only). With 70% bought before launch: model − naive reorder +3.7 / +3.2 / +2.2 / +0.8 points
  at L = 0 / 2 / 4 / 6 weeks (7/7 each). With nothing pre-bought: +15.2 / +10.9 / +6.5 / +2.2.

## Pre-buy, pre-launch model and open-to-buy (E47–E51; `plan_sim.md`)

*Money figures from here to E104 are as run: mostly one sample and an even spread of demand over weeks 2–8. The
reconciled set (five samples, real weekly sales) is `CASE_NUMBERS.md`; see also E108 / E109 below.*

Set-up: each department buys exactly its weeks 2–8 demand; a share f before launch, the rest after 2 days arriving
L weeks later; price 1, cost 0.40, outlet 0.20, no markdowns. Inputs: `plan_dump.py` (current model; also fits
the W=0 and W=2 quantile ranges and the E49 W=0 variants).

| Lead time | Rules | f = 30% | 50% | 70% | 90% | 100% | Best |
|---|---|---|---|---|---|---|---|
| 2 weeks | naive | 52.2% | 56.7% | 58.2% | 57.3% | 55.8% | 70% → 58.2% |
| 2 weeks | model | 61.4% | 61.9% | 61.8% | 60.5% | 58.0% | 50% → 61.9% |
| 4 weeks | naive | 42.1% | 52.3% | 57.1% | 57.3% | 55.8% | 90% → 57.3% |
| 4 weeks | model | 49.0% | 56.7% | 60.1% | 60.3% | 58.0% | 90% → 60.3% |

- **E47:** at each rule's best pre-buy share, the model gains **+3.7 points (2-week lead time) and +3.0 (4 weeks)**.
  A good early forecast makes a smaller pre-buy pay when replenishment is fast.
- **E48:** splitting the pre-buy by the W=0 newsvendor quantile (CR 0.6, calibrated) ≥ by the W=0 forecast >
  equally: e.g. 90% pre-buy, 4 weeks: 60.5% / 60.3% / 58.2%.
- **E49 (merged):** the W=0 model also gets the launch price (set before launch; proxied by the first day's paid
  price, as markdowns in days 1–3 are rare, E21) and doubles the weight of training launches from the same calendar
  months. W=0 units captured **0.494 → 0.522** (6/7 windows), top-10% winner rate 0.215 → 0.221. Season weights
  alone: −0.001. W=1–3 unchanged.
- **E50:** open-to-buy across departments (windows 2–6, all bought before launch): by the W=0 forecast 55.2% of the
  maximum margin vs 52.4% by last year's department shares (+2.8, 5/5), perfect 58.0%, equal per launch 28.5%.
- **E51:** BRIEF.md now leads with this realistic scenario; the earlier +11 to +19 points (all stock placed after
  2 days, no lead time) are the ceiling.

## Supplier terms and practical limits (E52–E56; `plan_sim2.md`)

- **E52 drop-ship / consignment mix** (drop-ship departments: no pre-buy, delivery for week 2, returns at 0.8 of
  cost; others 90% pre-buy, 4-week lead time; W=0 = E49): model − naive **+4.1 / +6.1 / +9.0 / +10.3 / +14.0 points**
  at 0 / 20 / 40 / 60 / 100% of departments on drop-ship terms, 7/7 windows each. Naive margins fall slightly
  (57.3% → 54.7%) because naive rules cannot use a late order; the model's rise (61.3% → 68.7%).
- **E53:** with the E49 W=0 model, E47 at 90% pre-buy / 4 weeks is +4.1 (was +3.0 with E43). A W=0 bag of 3:
  0.5226 vs 0.5222, falls 4/7, discarded. The images loop has not yet written `W0_RECIPE.md`, so that port is pending.
- **E54 buy-depth cap** at 2× / 1.5× the department's average buy per product: no measurable cost (±0.1). The
  forecast-proportional pre-buy rarely exceeds 1.5× the average.
- **E55 reorder sizing:** gating the reorder by "calibrated P10 > pre-buy left at arrival" costs 1–7 points against
  the E47 rule. Letting the model size the reorder (ungated newsvendor shortfall) gains at a high pre-buy:
  90% / 2 weeks 63.5% vs 61.5%, 90% / 4 weeks 62.4% vs 61.3%. At low pre-buy it loses (50% / 2 weeks 60.6% vs 62.1%).
- **E56:** BRIEF.md has the supplier-terms table and the practical-limit findings.

## Signals from the other loops, and final robustness (E62–E65)

- **E62, audience reach from the sequence model: not feasible without leakage.** Every SASRec snapshot in
  `~/.cache/hm/seq_snapshots` was trained on data up to 2020-08-05, after all 7 windows, so its item and customer
  embeddings carry future information. A time-respecting version needs one SASRec per window (hours on MPS each).
- **E63, quality of early buyers (point-in-time).** For each day-1–3 buyer: purchases and spend in the 240–61 days
  before the launch (the 61-day gap keeps test launches' history inside the pre-test data). Features: mean log
  spend, share of high-value buyers (top 20% of spend), share of new customers, count of high-value buyers. On
  windows 0–3 it is −0.004 to −0.018 against the lean model's 3-seed means, falling in 4/4. Discarded. As with E3,
  who the early buyers are is noise; only the simple counts (repeat-day and multi-unit buyers, E18) carry signal.
- **E64, co-purchase pull: not feasible under the harness.** A test launch's day-1–3 baskets with *existing*
  products are not visible (the harness hands out only the new launches' own rows), so the feature could be built
  for training launches but not for test ones.
- **E62b / E64b / E67, built point-in-time after all (none merged).** Audience reach: 22 monthly customer × item
  SVD snapshots, each from the 180 days before the month start (`seq_pit.py`). Each launch is mapped to the mean
  factor of its 20 CLIP-nearest existing same-department items (`reach_build.py`). Reach counts the active customers
  whose score for it beats their 50th-best item, plus the score margin. It gives −0.003 / −0.030 / −0.008 / +0.002
  on windows 0–3 (reach is 0 for 96% of launches). Co-purchase pull from raw baskets (share of day 1–W baskets with
  a department top-20 seller of the prior 4 weeks, mean 4-week units of co-purchased items): −0.004 / −0.006 /
  −0.004 on windows 0–2. Price ladder within product type (8-week percentile, log ratio to the median): 0.6194 at
  seed 0, equal to the 4-seed mean, falling in 4/7 windows. All three are switched off in `early_train.py`.
- **E65, final robustness of the default model** (`early_train.py`: E18a without the text score, plus the E43/E49
  pre-launch model). Seeds 0–3: 0.6210 / 0.6219 / 0.6184 / 0.6164, **mean 0.6194** (E18a: 0.6184; I1: 0.6132).
  Pre-launch W=0 0.522 (seed 0) / 0.539 (seed 3). Untouched August 2020 holdout (4-week outcome, departments with
  10+ launches): 0.649 vs naive 0.527 (E40). The lean model's 3-seed edge over E18a (+0.0027) is +0.001 over 4
  seeds: a simplification at no cost, not a gain.

## A Villoid-like replica (E69, E72)

*The E69 money figures below use the log-normal reorder rule, which E77 replaced, and the original sample only.
Current figures: `CASE_NUMBERS.md`.*

`make_villoid_replica.py`: online purchases only, 2% of customers: 445,417 transactions (1.4% of H&M); a median
of 1 unit in days 1–3 and 1.7 in weeks 2–8; departments with 15+ launches scored (75 per window, about 2,600
launches). `plan_dump.py --data ~/.cache/hm_villoid --min-group 15`, then `villoid_eval.py`, `plan_sim.py` and
`plan_sim2.py` on those dumps (`villoid_plan_sim.md`, `villoid_plan_sim2.md`).

- **Ranking:** model 0.469 vs naive 0.362, **+0.108, 7/7 windows** (full H&M: +0.086). Pre-launch W=0: 0.449. Day-1
  winners caught 0.176 vs 0.120.
- **P&L:** E47 best pre-buy is 90% for both rules; the model gains **+2.5 (2-week lead time) / +2.4 (4 weeks)**
  (H&M: +3.7 / +4.1). E52 drop-ship mix +2.3 / +3.1 / +3.6 / +4.1 / +5.3 at 0 / 20 / 40 / 60 / 100%. E50 open-to-buy
  by the W=0 forecast +3.2 vs last year's shares (5/5). E49's season weights do not help here (W=0 0.445 vs 0.449).
- **E72 ablations** (`batch_dump.py --data ... --flags USE_X=0 --min-group 15`): no images 0.458 (−0.011; W=0 0.434),
  no launch waves 0.471 (+0.002), no customer signals 0.468 (−0.001). At Villoid scale the edge is pre-launch
  information (photo, attributes, price, style history, department × season); the early-sales refinements add nothing.

## Why the gain shrinks at small scale, and how it grows (E73, E75; `plan_sim4.py`)

E47 set-up at 90% pre-buy (gain over naive, points of max gross margin, 2-week / 4-week lead time):

| Data | Base (log-normal newsvendor) | Poisson newsvendor | Integer stock, min 1 | Share of the oracle gain reached |
|---|---|---|---|---|
| Online 2% (replica) | +2.5 / +2.4 | +3.0 / +3.0 | +2.5 / +2.3 | 5% |
| Online 5% | +3.2 / +2.9 | +3.5 / +3.5 | +3.3 / +3.0 | 6–7% |
| Online 10% | +3.3 / +3.1 | +3.9 / +3.9 | +3.3 / +3.2 | 7% |
| Full H&M (E43 W=0 dumps) | +3.2 / +3.0 | +3.5 / +3.5 | +3.2 / +3.0 | 7% |

Ranking edge at 2 / 5 / 10%: +0.108 / +0.117 / +0.104 (full: +0.086); W=0 0.449 / 0.501 / 0.525. Integer
stock costs nothing; a Poisson newsvendor around the point forecast beats the log-normal range by 0.3–0.6 at every
scale. The oracle row (allocation by true demand) reaches 100% by construction. The model captures only 5–7% of
that gap, so the limit at every scale is forecast information, slightly more so at 2%.

## Poisson default and the value of views data (E77, E78; `views_curve.md`)

- **E77:** the Poisson newsvendor beats the log-normal range in 7/7 windows on the replica (+0.48 at 2 weeks,
  +0.63 at 4 weeks), so it is now the default reorder rule in `plan_sim.py` / `plan_sim2.py` (`--lognormal` for the
  old rule). Replica: E47 +3.3 (2 weeks; model best at 70% pre-buy) / +3.0 (4 weeks); E52 +3.0 / +3.5 / +4.0 / +4.5 /
  +5.5 at 0 / 20 / 40 / 60 / 100% drop-ship.
- **E78 (simulation):** a synthetic day-1 views signal, log1p(true weeks 2–8 units) plus noise with correlation r
  (`EARLY_VIEWS_CORR`, `plan_dump.py --views r`), in the W≥1 models on the replica. Ranking edge +0.108 / +0.165 /
  +0.234 / +0.342 for none / 0.3 / 0.5 / 0.7. Margin gain (each rule at its best pre-buy) +3.3 / +4.7 / +7.7 / +13.0
  at 2 weeks and +3.0 / +4.0 / +6.0 / +9.4 at 4 weeks; the model's best pre-buy falls from 70% to 50%.

## Reproducibility check (E83)

From a clean `git worktree add --detach ~/.cache/hm/repro/e83 c2232b7` (empty eval cache), using only the
commands in the table below, every headline reproduces exactly (deterministic, seed 0):
- 7-window score 0.621046, per-window values identical;
- August holdout 0.6487 vs naive 0.5267 (+0.122 [−0.004, +0.240]; W=0 0.536);
- replica ranking 0.469 vs 0.361;
- replica E47 +3.3 / +3.0 and E52 +3.0 / +3.5 / +4.0 / +4.5 / +5.5;
- E78 at r = 0.5: +7.7 / +6.0.

The only discrepancy was documentation: the holdout headline still quoted E18a (0.633, +0.106). `BRIEF.md` now
gives the current default's 0.649 vs 0.527. The E27 table in this report keeps the E18a and I1 rows as they were run.

## Retrain cadence and failure slices (E84, E85)

- **E84** (`STALE_MONTHS` switch: the model's training launches end k months earlier, features current):

| | 2 months old (windows 1–6) | 6 months old (windows 3–6) | 12 months old (windows 4–6) |
|---|---|---|---|
| Full H&M (retrained → stale) | 0.619 → 0.616 (−0.003) | 0.611 → 0.598 (−0.013) | 0.598 → 0.534 (−0.063)* |
| Villoid replica | 0.467 → 0.467 (+0.001) | 0.480 → 0.466 (−0.013) | – |

  \*Confounded: the data starts in late 2018, so a 12-month-old model has only 2.9k–17.7k training launches.
  **Recommendation: retrain monthly, at least every 2 months.**
- **E85** failure slices (`fail_slices.md`): the model is worse than naive for the most expensive fifth of a
  department (day 3: 0.134 vs 0.289) and level for single-colour launches (0.311 vs 0.324). It is far ahead for
  the cheapest fifth (0.473 vs 0.272) and for styles launched in 4+ colours (0.500 vs 0.346). Model card:
  `MODEL_CARD.md`; daily pipeline: `villoid_pipeline.md`.

## Whose signal is it? H&M's own rollout vs the product (E87–E91; `channel_eval.md`)

The outcome is sales under H&M's own merchandising. Best sellers are rolled out to stores and probably pushed on
site, so part of what the model predicts could be H&M's decisions rather than demand. What can be separated with
purchases alone (full H&M, current default, seed 0, 7 windows):

| Test | Model | Naive | Edge |
|---|---|---|---|
| All scored launches (all channels) | 0.621 | 0.532 | +0.089 (6/7) |
| **E87: outcome = online units only** (store rollout removed from the target; model retrained on it) | 0.597 | 0.511 | **+0.085 (7/7)** |
| E88: launches already in stores in days 1–3 (28% of launches, 35% of units), ranked among themselves | 0.632 | 0.604 | +0.029 (6/7) |
| E88: launches online-only in days 1–3, ranked among themselves | 0.616 | 0.518 | **+0.098 (7/7)** |
| E89: excluding launches rolled out to stores later (online-only in days 1–3, first store sale days 7–20) | 0.633 | 0.525 | +0.108 (6/7) |
| E89: rolled-out launches' store units removed from the outcome | 0.618 | 0.508 | +0.110 (6/7) |
| **E90: without the features that encode H&M decisions** (launch waves, online share, earlier colours, launch count) | 0.607 | 0.532 | **+0.075 (7/7)** |

- **Rollout is real and partly predictable.** 15% of launches are rolled out to stores in weeks 2–3, and 28% of
  department winners are. A classifier on day 1–3 features predicts it with AUC 0.745. So the features do carry
  some of H&M's own decision signal.
- **But the edge is not the rollout.** Removing store sales from the target leaves the edge almost unchanged
  (+0.085 vs +0.089). Excluding rolled-out launches, or stripping their store units, makes it larger (+0.108 /
  +0.110), because rollout mostly lifts products the naive rule already ranks high. The edge is smallest where
  distribution is already set (in stores from day 1: +0.029) and largest where it is not (online-only: +0.098).
- **About 84% of the edge survives without H&M-decision features** (+0.075 of +0.089), using only the product
  (photo, text, attributes, price), the season and consumers' early purchases.
- **What cannot be separated without placement and stock data:** on-site promotion (homepage, newsletter, search
  rank) in the online outcome; stock-outs and allocation within stores; and whether early sales themselves
  reflect H&M's launch-day placement. The online-only outcome removes store rollout, not on-site merchandising.
- **The money without H&M's signal (E92, E94).** On the Villoid replica, the product-and-customer-only model (E90
  switches: no launch waves, online share, earlier colours or launch count) keeps most of the margin gain:

| Season margin gain (points of max gross margin; Poisson reorders, best pre-buy) | 2-week reorders | 4-week reorders | E52, 0 / 40 / 100% drop-ship |
|---|---|---|---|
| Replica, full model | +3.3 | +3.0 | +3.0 / +4.0 / +5.5 |
| Replica, product and customer features only | **+2.8** | **+2.7** | **+2.6 / +3.7 / +5.0** |
| Full H&M, all channels | +5.0 | +4.3 | – |
| Full H&M, online-only outcome | +4.7 | +4.4 | – |

  Conservative range for Villoid: **+2.6 to +3.3 points** at 2–4-week lead times.
- **The premium fifth (E93, `premium_fix.md`).** Its products win less often (5.7% vs 12.4% in the cheapest
  fifth), sell less (median 29 vs 46 units) and sell more online (84%). The model learns that and under-ranks the
  ones that do win. Using the naive rank for that fifth lifts the slice (0.144 → 0.233 winner units captured) but
  costs overall accuracy (5/7 windows worse). A 50/50 blend is neutral (0.342 vs 0.343) and barely helps the slice
  (0.153). Not merged. The model card advises showing both ranks for premium lines.
- **Model vs the merchandisers (E96, `model_vs_buyers.md`).** H&M's rollout (online-only in days 1–3, first
  store sale in days 7–20) stands in for a buyer's call made with up to 20 days of sales. The E90 model (product
  and customer features only) uses 2 days. All scored launches, best sellers = department top 10%:
  - rollout: precision 0.165, recall 0.276, winner units 0.355;
  - model top 15%: precision 0.231, recall 0.379, winner units 0.455;
  - both: precision 0.299;
  - either: recall 0.543, winner units 0.636.
  Like for like (online-only launches, same count per department, online outcome so rollout-made store sales do
  not count): model 0.177 / 0.422 / 0.674 vs rollout 0.129 / 0.327 / 0.502. Overlap 22% (44% like for like). This
  is the nearest available test of the G2 gate ("model beats buyers"), with the caveat that the human call is
  proxied by a distribution decision, not a buy.
- **Intervals across replica samples (E97; churn loop's `~/.cache/hm_villoid_s1..s4` plus the original):**
  - ranking edge +0.103 (0.088–0.112);
  - E47 +3.1 (2.9–3.4) at 2 weeks and +2.9 (2.8–3.1) at 4 weeks;
  - E52 at 0 / 40 / 100% drop-ship +2.8 (2.7–3.0) / +4.0 (3.9–4.1) / +5.3 (5.1–5.5);
  - 7/7 windows in every sample.
  The E92 conservative figure was run on the original sample only (+2.8 / +2.7, about 85% of the full model's).
- **Conservative figure over 5 samples (E101):** E90 model, E47 +2.8 (2.5–3.0) at 2 weeks, +2.7 (2.5–2.9) at 4
  weeks; ranking edge +0.089 (0.077–0.100).
- **Value per unit (E100, `value_sim.py`, churn loop C111 lookup):** each unit worth margin × (1 + new-customer
  share) by product group × price band, stock decisions unchanged. Replica gain +2.8 (2 weeks) / +2.4 (4 weeks)
  against +3.3 / +2.8 flat (same 70% pre-buy), 7/7. The model moves stock toward Garment Upper body (+0.9 points of
  stock share) and away from Garment Full body (−1.0), consistent with its dress weakness. E102 (pooling small
  departments) follows below.
- **E102, pooled reorders for small departments** (`pool_sim.py`). Departments with 3–14 launches are pooled by
  product group when the pool has ≥ 30 launches. The pool's reorder budget is split by Poisson shortfall across
  department lines; pre-buy and budgets stay per department. Small-department margin 40.7% → 41.2% (2 weeks,
  +0.49) and 40.4% → 40.8% (4 weeks, +0.41), against naive 38.7%; overall +0.04.
- **E103, price-weighted training** (training launches weighted by first-3-day price vs the department median,
  0.5–3): overall 0.618 vs 0.621, top price fifth 0.147 vs 0.144 winner units. Discarded (`PRICE_W` off); the
  premium weakness is a base-rate effect that weighting does not fix.
- **E104, conservative and value-weighted** (E90 model + E100 lookup, 70% pre-buy, 5 samples): +2.6 (2.4–2.9) at 2
  weeks, +2.2 (2.0–2.5) at 4 weeks, 7/7 in every sample. With flat valuation the same model gives +2.9 (2.7–3.1) /
  +2.4 (2.3–2.6).
- **Department size (E98, `dept_size.md`, replica, 2-week reorders):** 3–14 launches per window +2.0 points (80
  departments, 7% of demand), 15–29 +2.5 (18%), 30+ +3.5 (75%).
- **For Villoid:** the replica (and all its money figures) is online-only, so store rollout is already out. On-site
  placement is still in it, which is why `BRIEF.md` asks for placement to be logged with views (E80).

## Early markdowns and the weekly demand shape (E105, E108; `markdown_sim.md`, `markdown_sim_weekly.md`, `shape_sim.md`, `shape_sim_nohm.md`)

**Setup (E105).** Villoid replica, five samples × 7 windows. In each department, the 30% of launches with the lowest
day-2 forecast (model) or day-2 units (counting, random tie-break) are cut by 25% from life week 3 (day 14) until
week 8. The response comes from churn C80: elasticity −1.55, from 8,195 first markdowns on this replica (pooled
difference in differences, median depth 25%), so the cut lifts demand ×1.56. The notebook's −1.06 is a
sensitivity. Other assumptions:
- Weeks 2–8 units are full-price demand, capped by stock.
- The extra demand is new; it does not cannibalise other launches.
- Stock follows the E47 rules with 2-week reorders and does not react to the cut.
- Price 1, cost 0.40, outlet 0.20, or the C111 lookup valuation.

The dumps hold forecasts up to day 3, so "day 7" is not tested.

**Results, model stock rule, flat valuation, versus no early markdown (points of margin, % of max):**

| who is cut | e −1.55 | e −1.06 | 33% cut | cut from week 5 |
|---|---|---|---|---|
| model bottom 30%, day 2 | −2.19 (−2.23 to −2.15) | −2.50 | −3.08 | −0.74 |
| counting bottom 30%, day 2 | −3.32 (−3.46 to −3.22) | −3.93 | −4.75 | −1.17 |
| model minus counting | +1.13 (+1.03 to +1.31), 35/35 | +1.44 | +1.67 | +0.43 |
| true bottom 30% | +0.21 | −0.33 | +0.21 | +0.16 |
| cut exactly where it pays (bound) | +1.14 | 0.00 | +1.10 | +0.92 |

- **No rank-based early cut pays.** None beat "no early markdown" in any of 35 windows, under either stock rule
  or either valuation (lookup: model −1.88 vs counting −2.68), and with each launch's own weekly sales (E105b:
  −2.14 vs −3.16).
- **Why.** A 25% cut at e −1.55 lifts weekly revenue per unit of demand by 17% (0.75 × 1.56) and draws 56% more
  stock. When stock is spare, that converts 0.20-outlet units into 0.75 sales, for a net +0.06 per unit of
  demand. Every unit that would have sold at full price loses 0.25.
- **Who gets cut.** The model's bottom 30% still holds 19% of full-price margin; counting's holds 27%.
- **The gain is in overstock, not rank.** The bound (+1.1) sits in overstocked launches (14% of margin). None of
  the tested rules finds them:
  - the model's stock-above-1.5×-forecast rule: −0.18;
  - a day-14 sell-through rule (stock on hand > 1.5× the weeks 3–8 demand projected from week-2 sales): −3.86;
  - the same, half sell-through and half model forecast: −2.95.
- **At e −1.06 no product gains from a cut at all.**
- **H&M's own timing.** H&M's first cut (weekly mean paid price ≤ 90% of the first-two-week median, two weeks
  running) reaches 11% of scored launches by life week 8 and 22% by week 26, median week 8. The true bottom 30% is
  cut least (3% by week 8), partly because a cut needs sales to be seen. Within weeks 2–8, "no early markdown"
  matches H&M's usual timing for about 9 in 10 launches.

The early-loser signal is worth more in reorders than in prices, as at H&M scale (E37).

**Weekly demand shape (E108).** Every margin figure from E47 to E104 spreads weeks 2–8 demand evenly. On the
replica, each week's share of the seven weeks' units is 21 / 17 / 15 / 13 / 12 / 11 / 10% (life weeks 2–8). At
one or two units per launch, it also jumps from week to week. Three shapes were tested, each with a re-searched
pre-buy share (50–100% for both rules; widening the rule of thumb's grid from 80–100% changed no replica figure):
- even;
- the department's pooled weekly profile (decay only);
- each launch's own weekly sales (decay plus noise).

Model minus counting, points:

| model | valuation | shape | 2 weeks, E47 shares | 2 weeks, best shares | 4 weeks, E47 shares | 4 weeks, best shares |
|---|---|---|---|---|---|---|
| full | flat | even | +3.3 (3.1–3.4) | +3.1 (2.9–3.3) | +2.8 (2.6–3.0) | +3.0 (2.9–3.2) |
| full | flat | dept profile | +3.2 | +3.1 | +1.7 | +2.9 (90% / 90%) |
| full | flat | own weeks | +2.0 | **+2.8 (2.7–3.0)** (90% / 90%) | −1.2 | **+2.2 (2.2–2.3)** (100% / 100%) |
| full | lookup | own weeks | +1.7 | **+2.6 (2.4–2.8)** | −1.4 | **+2.1 (1.9–2.3)** |
| conservative (E90) | flat | own weeks | +1.6 | **+2.5 (2.4–2.8)** | −1.6 | **+2.1 (2.0–2.3)** |
| conservative (E90) | lookup | own weeks | +1.4 | **+2.3 (2.2–2.6)** | −1.7 | **+1.9 (1.7–2.2)** |

- **At 2 weeks, the noise costs, not the decay.** The department profile alone leaves the 2-week gain at
  +3.1–3.2. Launch-level noise takes it to +2.8.
- **At 4 weeks, the decay costs.** Most of the demand has passed before a week-6 reorder lands. The best model
  rule then buys everything up front by the W=0 forecast (100% pre-buy), and all of its +2.2 comes from pre-launch
  allocation.
- **The E47 share is wrong under real shapes.** The 70% pre-buy recommendation is right only for even demand.
  With real weekly sales it should be 90% (2 weeks) or 100% (4 weeks). At 70% with a 4-week supplier, the model
  loses 1.2–1.7 points.
- **Re-checked from the shares above.** At 70% pre-buy under even demand, shape_sim reproduces E104 exactly:
  conservative lookup +2.6 (2.4–2.9) / +2.2 (2.0–2.5). The full model's lookup figure over five samples is
  +2.9 / +2.5; E100's +2.8 / +2.4 was the original sample alone.
- **E109, full H&M** (`shape_sim.py --arrow --w0=v_both` on the E47-era plan dumps; current W=0 and Poisson
  reorders). The weekly profile is 17 / 16 / 15 / 14 / 13 / 13 / 12%. Results at the best shares:
  - even demand: +5.2 (2 weeks) / +4.8 (4 weeks);
  - own weeks: **+4.9 / +4.4** (rule of thumb 80% / model 70% at 2 weeks, both 90% at 4 weeks);
  - own weeks, lookup valuation: +4.6 / +4.1;
  - own weeks at the old 90 / 70% shares: +5.5 / +2.4.

  The shape costs about 0.4 points at H&M scale, against 0.6–0.8 on the replica.
- **Drop-ship on weekly sales (E106, `dropship_sim.py`, five samples).** Full model, flat valuation, best shares,
  0 / 40 / 100% drop-ship: +2.2 / +3.5 / +5.3. The all-drop-ship case does not depend on the shape. All cells and
  the conservative model are in `CASE_NUMBERS.md`.
- **E111, views on weekly sales** (original sample, views dumps r = 0.3 / 0.5 / 0.7; `samples/shape_views0x.md`,
  `samples/ds_views0x.md`). For none / 0.3 / 0.5 / 0.7, at best shares, flat:

  | supply terms | none | r = 0.3 | r = 0.5 | r = 0.7 | even weeks (E78) |
  |---|---|---|---|---|---|
  | 2-week reorders, own weeks | +2.9 | +3.7 | +5.3 | +8.8 | +3.3 / +4.7 / +7.7 / +13.0 |
  | 4-week reorders, own weeks | +2.2 | +2.4 | +3.1 | +4.4 | +3.0 / +4.0 / +6.0 / +9.4 |
  | all drop-ship (shape-free) | +5.5 | +7.0 | +9.8 | +15.5 | |

  Views act only through post-launch orders. Real front-loaded demand halves their value at 2 weeks and cuts it
  by two-thirds or more at 4 weeks. Drop-ship terms keep all of it. The model's best 2-week pre-buy falls from 90%
  (no views) to 70% (r = 0.7).
- **E112, department size on weekly sales** (`dept_weekly.py`, five samples, flat). For 3–14 / 15–29 / 30+
  launches:
  - own weeks, 90 / 90% pre-buy, 2 weeks: +1.3 (0.4–1.8) / +2.3 / +2.9 (2.7–3.2);
  - own weeks, 100 / 100%, 4 weeks: +1.0 (−0.2 to +1.7) / +1.8 / +2.3;
  - even weeks, E47 shares: +1.5 / +2.8 / +3.4.

  E102 pooling has not been re-run on weekly sales; at 100% pre-buy there is no reorder to pool.
- **E110, shape-aware reorder: discarded** (`shape_sim.py --shape-aware`, `shape_sa.md`). The reorder budget is
  split by the Poisson shortfall of the forecast *post-arrival* demand below the stock expected to be left when the
  reorder lands. The pre-arrival share comes from a point-in-time weekly profile: launches whose weeks 2–8 ended
  before the window opened. On own weeks at 2 weeks it gives −0.01 (−0.04 to +0.01), ahead in 14/35 windows. At 4
  weeks it is identical, because both rules buy 100% up front. Under even or department-profile demand it is
  −0.08 to −0.15. The loss from real weekly sales is information and timing, not how the reorder is split.

**Open-to-buy on five samples (E107, `otb_sim.py`).** This is E50 on the replica: windows 2–6, everything bought
before launch, split within each department by the W=0 forecast. Because nothing is reordered, the weekly shape
does not matter. Splitting department budgets by the W=0 forecast instead of last year's shares: **46.9% vs 44.0%
of max, +2.93 (2.47–3.20), ahead in 24 of 25 windows**. Other results:
- lookup valuation: +3.06 (2.53–3.40);
- a 50/50 blend with last year: +2.27, 25/25;
- perfect department shares: +6.21;
- no department plan (launch counts): −8.0.

The forecast misplaces 14.5% of the budget, against 19.3% for last year's shares. The original sample alone (E69)
gave +3.2.

**Both levers together (E113, `combo_sim.py`, five samples, windows 2–6, own weeks, best shares).** Department
budgets come from the W=0 forecast (instead of last year's shares), with the model rule inside each department
(instead of counting). Against counting with last year's shares:

| model, valuation | 2 weeks | 4 weeks |
|---|---|---|
| full, flat | **+5.20 (4.96–5.79)** | **+4.60 (4.25–5.14)** |
| full, lookup | +5.10 | +4.58 |
| conservative, flat | +4.94 (4.61–5.51) | +4.39 (4.01–4.98) |
| conservative, lookup | +4.88 | +4.39 (4.16–4.88) |

All cells are ahead in 25/25 windows.
- **The parts (full, flat):** open-to-buy alone +2.80; the model rule alone, with last year's budgets, +2.24 / +1.67.
  The combination exceeds their sum by 0.13–0.22 points everywhere: the levers are additive, not overlapping.
- **Perfect department budgets** plus the model rule would give +8.5 / +7.9.
- **The baseline:** counting with last year's shares is 42.4% of max (flat).

**Photos at high pre-buy (E114, `photo_margin.py`).** The images loop's current model (a30e8be: ViT-L/14 photo ridge
+ PCA 8 + photo/text MLP probe, in the W=0 and W≥1 models) was run with and without every image feature. It ran on
the five replica samples through a copy of that loop's `photo_value.py dump` in this loop's scratchpad (data map
extended to `hm_villoid_s1..s4`; about 25–60 s per window on MPS). Its scope is departments with 30+ launches. On own
weeks at the best shares (90% / 100%), the gains over counting are:
- with photos +3.22 (2 weeks) / +3.20 (4 weeks);
- without +2.25 / +2.09;
- **so photos are worth +0.98 (0.77–1.14) / +1.11 (0.94–1.25)**, and +0.80 / +0.90 with lookup valuation.

Under even demand the photo value is +0.93–0.95, so it does not shrink when pre-buy dominates. This loop's default
model on the same departments (`shape_sim.py --min-group=30`) gains +2.90 / +2.30. The images loop's pre-launch
recipe would therefore add about +0.3 / +0.9 if ported.

**E116, the images model with both levers** (`combo_sim.py --min-group=30`, last-year volumes borrowed from this
loop's dumps of the same sample). Against counting with last year's shares, windows 2–6, own weeks:
- images model with photos: +4.58 (2 weeks) / +4.53 (4 weeks);
- the same without photos: +3.92 / +3.75;
- this loop's model: +4.35 / +3.67.

In ratio form (model ÷ counting − 1), the images model gives +10.2% / +10.2%, against +9.7% / +8.2% for this
loop's model (`VILLOID_WORTH.md`).

**E117, the images loop's photo recipe ported (merged, then switched off by E126).** New switches `IMG_L14` and
`IMG_MLP` in `early_train.py` (both off by default since E126). The photo embedding is now OpenCLIP ViT-L/14 instead of ViT-B/32, for the out-of-fold ridge
score and the 8 PCA dimensions. The photo + text network (`img_mlp`; a30e8be's `_probe`, MSE head only) is ported
as `_photo_text_probe()`: [L/14 photo, B/32 text] standardised + a 16-d department code → 256 → 128 → 1, random
5-fold out-of-fold, bag of 3, MPS, cached per window in `.mlp_cache`. It feeds the W≥1 and the W=0 models. Full
H&M, 7 windows:
- seed 0: **0.6243** vs 0.6210 (+0.0032, falls 3/7);
- seed 1: **0.6336** vs 0.6219 (+0.0117, falls 1/7);
- **two-seed mean 0.6289 vs 0.6215 (+0.0075, falls 1/7: window 2019-06, −0.004)**. Merged.
- W=0 units captured: 0.559 vs 0.522 (seed 0, 5/7 windows up); 0.554 at seed 1.
- Peak RSS 1.7 GB; 70–190 s per window.

On the replica (original sample) the ranking edge is +0.125 vs +0.108 and W=0 is 0.470 vs 0.449. Money over the
five samples (plan dumps with `--flags IMG_L14=1,IMG_MLP=1`; own weeks, best shares, flat):
- within departments: +2.96 (2.82–3.13) at 2 weeks / +2.47 (2.36–2.60) at 4 weeks, vs +2.81 / +2.24;
- with both levers: +5.16 / +4.66 vs +5.20 / +4.60;
- on 30+ launch departments: +3.0 / +2.5 vs +2.9 / +2.3.

The images loop's own model gets +3.2 / +3.2 there. So its 4-week money lead (E114) comes mostly from the rest
of its pre-launch recipe, not from the photo features: a Tweedie bag of 3 on raw units for W=0, the
channel-normalised launch price, the earlier colours' 28-day sales and the department × month prior. Accounts
rows with the new default: `samples/worth_table_e117.md` (A +6.2% / +5.2%, B +12.2% / +11.0%). The conservative
planning rows still use the pre-E117 photo features.

**E120, E117 over four seeds** (`seed_compare.py`, `seed_compare_e117.md`). The lean-model seeds are the logged
6e5ffb3 / 6fa6265 / efdb70f / e7d48b5 rows, which share the current W≥1 model.

| seed | 0 | 1 | 2 | 3 | mean |
|---|---|---|---|---|---|
| E117 | 0.6243 | 0.6336 | 0.6372 | 0.6258 | **0.6302** |
| lean model | 0.6210 | 0.6219 | 0.6184 | 0.6164 | 0.6194 |

- **Paired difference: +0.0108**, 95% t-interval over the 7 windows +0.0015 to +0.0201.
- E117 is ahead in 4, 6, 6 and 6 of 7 windows per seed, and in 6 of 7 on the seed mean (only 2019-06 is down,
  −0.003). The gain grows in 2020 (+0.019 to +0.027).
- W=0, like for like (seeds 0 and 3): 0.559 / 0.547 vs 0.522 / 0.539.
- Peak RSS 2.37 GB (seed 3, 2020-04 window), close to the 2.5 GB cap.

**E122, the untouched August 2020 holdout** (scored once, not tuned; launches 2020-08-01..18, 35-day horizon,
departments with 10+ launches: 72 departments, 1,195 articles):
- E117: **0.6037** vs naive 0.5267, +0.077 [−0.050, +0.206];
- the model it replaced: 0.6487 (+0.122; E40/E83); E18a: 0.6328.

E117's W=0 is better there (0.509 vs 0.444), but its day 1–3 scores are lower (0.555 / 0.603 / 0.654). One small
period with a wide interval, and a single seed; still, it is the only out-of-sample check and it points the
other way.

**E121, money with the E117 model, conservative and full** (`samples/worth_table.md`; pre-E117 in
`samples/worth_table_pre_e117.md`). Conservative model, five samples, own weeks, flat:
- within departments +2.82 / +2.37 (was +2.54 / +2.09);
- both levers +4.96 / +4.52 (was +4.94 / +4.39);
- drop-ship 40% +3.63, all +5.43 (was +3.27 / +4.87);
- ratios: plan right +5.9% / +5.0%, last year's shares +11.7% / +10.7%;
- scope-adjusted (core): 4.0–9.3 MNOK across plan baselines and lead times.

**E126, the holdout drop examined** (`holdout_compare.py`, `holdout_compare.md`, `emb_coverage.py`,
`emb_coverage.md`). Same holdout, scored at four seeds for three models; no choice was made on it before this.

| model | seed 0 / 1 / 2 / 3 | mean | W=0 mean |
|---|---|---|---|
| E117 (L/14 photos + photo/text network) | 0.604 / 0.630 / 0.613 / 0.637 | **0.621** | 0.494 |
| model before E117 | 0.649 / 0.666 / 0.659 / 0.658 | **0.658** | 0.566 |
| L/14 photos only (`IMG_L14=1, IMG_MLP=0`) | 0.671 / 0.664 / 0.674 / 0.660 | **0.667** | 0.478 |

- **E117 − before: −0.037**; 95% bootstrap over departments [−0.080, +0.012], over articles [−0.074, +0.012].
  E117 is lower at every seed.
- **E117 − photos only: −0.046** [−0.087, −0.001] over departments, [−0.064, −0.005] over articles. The photo +
  text network is what loses. The L/14 photos alone are +0.009 [−0.019, +0.038] over the model before E117.
- **Not a coverage gap:** 99.9% of August launches have an L/14 photo vector, none is a default or shared vector,
  the same as in the 7 windows. Text vectors: 100% present; 58% are shared with another colour of the same style,
  against 50–59% in the windows.
- **Not leakage:** the ridge, PCA and network are all fitted on the training rows only (launches whose outcome
  ended before the forecast date). None reaches into or past the holdout.
- **Where it loses:** Ladieswear, −0.038 of the −0.037; Garment Upper body −0.035. Five departments (Basic 1, Suit
  jacket, Knitwear, Trouser, Jersey) sum to −0.050; 24 of 72 departments are lower.
- **Likely reason:** the network is trained on all earlier launches with equal weight, including the spring 2020
  lockdown launches that the W=0 model down-weights ×0.25. August 2020's Ladieswear upper body is where that
  mismatch would show. This is a hypothesis, not tested on the holdout (it must not be tuned on).

**Verdict:** the drop is real and comes from the network. `IMG_L14` and `IMG_MLP` are off by default again; the
money uses the model before E117. The photos-only variant is a candidate for the 7 windows, but the holdout is no
longer untouched for it, so a win there would need another out-of-sample check.

**E129, photos-only on the 7 windows** (`IMG_L14=1, IMG_MLP=0`, four seeds, `seed_compare_e129.md`): 0.6206 /
0.6188 / 0.6142 / 0.6201, mean **0.6184** vs 0.6194 for the default.
- Difference −0.0010 [−0.0124, +0.0104]; per seed −0.0005 / −0.0031 / −0.0042 / +0.0038.
- Ahead in 4 of 7 windows on the seed mean: the 2019 windows are down (−0.016, −0.002, −0.019), the 2020 windows up
  (+0.007 to +0.011). The ViT-L/14 photos alone did the same in E25 (−0.010 on 4 windows).
- W=0, like for like (seeds 0 and 3): 0.5305 / 0.5264 vs 0.5221 / 0.5386.
- E117 vs photos-only: +0.0118 [+0.0048, +0.0187], ahead 7/7. **The network is all of E117's 7-window gain**, and it
  is the part that lost the holdout.

Not at least as good as the default, so not made the default (the holdout was not used to choose). E130, the money
with photos-only, is therefore not needed: the documents keep the default model and the 2.6–8.1 MNOK range.

**E131, a guard for future keeps** (`guard_check.py`, `guard_check.md`; the rule is in `program.md`, "The keep rule
for the 7-window loop"). The ten kept changes (E6b … E117) and E117's two parts were re-scored two ways. First on the
logged 7-window runs. Then on the same windows scored the holdout's way: outcome weeks 2–5, departments with 10+
launches, 2 seeds. Those dumps come from `h35_batch.py` and `window_dump.py --rev`. The holdout itself was not
rescored.

- **The two suggested rules don't catch E117.** "Gain on the last two windows" and "5 of 7 windows up over 2 seeds"
  both pass it: +0.0122 on the last two windows, 6 of 7 up. They reject C1, and on two seeds the existing bar also
  rejects E7c.
- **"Each seed clears the bar" catches E117 but also rejects I1 and E18a.** Too strict.
- **Part by part (E129 ablation):** E117's photo part fails (−0.0010). Its network part passes everything (+0.0118,
  7 of 7). That is the part that lost August.
- **The holdout's design on the windows** (2 seeds):

  | change | gain | windows down / up |
  |---|---|---|
  | E117 | +0.0051 | 4 down, 3 up |
  | E18a | +0.0008 | 4 down |
  | I1 | +0.0058 | 5 up |
  | E36 | +0.0048 | – |
  | E117 network part alone | +0.0065 | 5 up |

  This scoring agrees in direction with all three logged August comparisons (E36 +0.016, E18a −0.0016, E117
  −0.037), where the weeks 2–8 scoring missed two. Three cases picked after the fact, so it is a flag, not a test.
- **Verdict:** no rule on the 7 windows would have stopped E117's network. Its August loss is specific to the
  period, so the rule adds a fresh-period check: score every keep once on launches no decision has used before it
  reaches the money. At Villoid that is a month of shadow running.

Under the full rule, E7c, C1 and E117's photo part would have been rejected, and E18a and E117 sent to the
fresh-period check, which on the logged August numbers both fail. E7c later carried −0.0035 of I1, so the stricter
bar has a cost.

**E132, the model the rule implies** (`eval_v2.py --flags USE_E7=0,USE_WX=0,USE_CUST=0`, `seed_compare_e132.md`,
`holdout_compare_e132.md`). I1 is not a clean candidate on its own: it is C1 + images, and C1 and E7c are rejected.
So the model the rule accepts is the default without launch waves (E7c/E7d), weather (E11a) and buyer signals (E18a).
- **7 windows, four seeds:** 0.6201 / 0.6169 / 0.6164 / 0.6168, mean **0.6176** vs 0.6194: −0.0019 [−0.0086,
  +0.0049], ahead in 3 of 7 windows.
- **August holdout, scored once at four seeds:** 0.643 / 0.654 / 0.653 / 0.651, mean **0.650** vs 0.658: −0.008
  [−0.021, +0.005], lower at every seed. W=0 is identical.
- **Money at the calibrated cost is unchanged.** Conservative: A +4.2% / +3.3%, B +10.3% / +9.1%. Full: A +4.5% /
  +3.5%, B +10.7% / +9.6% (`samples/econ_rule_nohm.md`, `econ_rule.md`). The range stays 2.6–8.1 MNOK.
- **The lean model is cheaper:** twice as fast, peak memory 1.0 GB against 2.2 GB, and no weather or customer-level
  order data.

**Verdict:** the three parts the rule would have dropped are together worth about +0.002 on the windows and +0.008 in
August. Removing them fails rule 6, so the default keeps them, and the lean model is the fallback. The E131 verdict
on E18a rested on a single-seed −0.0016. The rule now asks for 2+ seeds and a check of the whole implied model
(`program.md`).

**E133, `SHADOW.md`:** the plan for a month of shadow mode at Villoid. It covers the daily runs, the append-only log
next to the buyer's orders, the readouts after 4 and 8 weeks, and the go-live thresholds.

**E134, a simulated shadow month** (`shadow_sim.py`, `shadow_sim.md`). Default conservative model, cost 0.365, outlet
0.20, plan right, department bootstrap within the month:
- **August 2020 on one replica sample** (launches 1–18 August, weeks 2–5): edge +0.032 [−0.094, +0.179], margin +1.2
  points [−2.8, +5.5] with 2-week suppliers and +1.0 [−3.2, +5.3] with 4-week ones. The readout would say "keep
  shadowing".
- **A full calendar month** (5 samples × 14 months, about 1,230 launches) at the 8-week readout:
  - 2-week suppliers: **+2.4 points** (sd 1.4, standard error 0.95); 96% of months are above zero, 79% with the 90%
    lower bound above zero;
  - 4-week suppliers: +2.0 (sd 1.5, standard error 1.06), 57% with the lower bound above zero;
  - edge +0.091 (sd 0.056).
- **About 3 months** of shadow mode give 90% power at 2-week suppliers, and about 5 at 4-week ones. One full month
  tells +2.4 from zero about 4 times in 5. A partial month like August cannot.

**E127, the money with the default model at Villoid's calibrated cost** (cost 0.365, outlet 0.20; five samples,
windows 2–6, `econ_sim.py`, `samples/econ_pre_nohm.md`, `econ_pre.md`). Conservative model, scope-adjusted (core):
- plan right (A): **+4.2% / +3.3%**, 3.3 / 2.6 MNOK at 2 / 4 weeks (E117: +4.6% / +3.7%, 3.6 / 2.9);
- last year's shares (B): **+10.3% / +9.1%**, 8.1 / 7.2 MNOK (E117: +10.3% / +9.4%, 8.1 / 7.4);
- full model: +4.7% / +3.5% (A), +10.8% / +9.6% (B).

**Planning range 2.6–8.1 MNOK a year.** The two models differ by at most 0.3 MNOK. Side by side:
`VILLOID_WORTH.md` §2f.

**E128, are E124's top departments stable?** (`dept_stab.py`, `dept_stab.md`; `dept_gain.py` re-run on the default
conservative model, `samples/dept_gain_pre.md`). The pooled top 5 is the same as with E117: Blouse, Dress, Trouser,
Swimwear and Jersey fancy, 62% of the gain at 4 weeks. Shares are ratios of sums, because the lockdown window
(Apr–May 2020) has a total gain near zero (0.7 points, −0.3 to 1.6 by sample).

Replica, 4-week supplier (2-week in brackets):
- each window's own top 5: 89% (77%) of its gain;
- the top 5 picked on the other 6 windows: **53% (53%)**; picked on earlier windows only: **47% (50%)**;
- Oct–Nov 2019 is the weak window: the pooled top 5 carry 23%, and 0.6 of that window's top 5 are in them;
- the top 20% (21 departments, 69–72% of demand): **80% (83%)** picked on other windows, 76% (77%) on earlier
  windows only.

Aug 2020 holdout, full H&M (63 department names, weeks 2–5, 4 seeds): the gain is 2.8 points (2.4–3.2) at 4 weeks.
- The replica's top 5 carry 71% (64–78) of it.
- Full H&M's own 7-window top 5 (Blouse, Dress, Jersey fancy, Knitwear, Swimwear) carry 42% (39–45); its top 20%
  carry 72% (65–77).
- 2.2 of the holdout's own top 5 are in the full-H&M 7-window top 5.

The full-H&M windows use the E47-era plan dumps with their `v_both` W=0 column, as E109 did.

**Verdict:** the concentration is real in every season, but which departments carry it rotates (swimwear in the
winter–spring buy, blouses in summer). A fixed 5-department pilot gets about half the gain, not 60%. The top 20% is
stable at about three-quarters. A phased rollout should start there (`VILLOID_WORTH.md` §2e).

**Scope share (E118, `scope_share.py`).** Age counts from the article's first sale on full H&M; articles first
sold before 2018-11-15 count as older stock; sales value stands in for margin. Shares of calendar 2019's sales
value, replica (five samples) / full H&M:
- new launches in weeks 2–8, in the simulated departments: **32.4% (32.0–32.7)** / 24.2% (H&M's 30+ threshold);
- all new launches in weeks 1–8: 43.4% / 41.4%;
- first 26 weeks: 72.7% / 72.3%;
- carry-over (26+ weeks or older stock): 27.3% / 27.7%;
- never-out-of-stock (40+ of 52 weeks): 29.3% / 30.0%.

By index group, the core share is Ladieswear 37%, Divided 27%, Sport 25%, Baby/Children 10% and Menswear 7% of
each group's sales (replica). Over the last 52 weeks the core is 27.7%. `VILLOID_WORTH.md` now carries
scope-adjusted figures (244.4 × core × ratio, paired per sample): conservative 3.5–4.2 MNOK with the plan right,
8.2–9.2 MNOK with last year's shares.

**The counting retailer's department plan (E119, `combo_sim.py`).** The model keeps forecast budgets. The trend
plan is last year's shares × the last-8-week trend (+10 smoothing, clipped 0.5–2). Conservative model, ratio at 2 / 4
weeks:
- last year's shares: +11.7% / +10.4%;
- trend: +14.5% / +13.1%;
- 50/50 with the forecast: +6.2% / +5.0%;
- forecast shares: +4.7% / +3.5%.

The trend makes the counting plan worse (base 41.3% vs 42.4%). At 2% volume, 8 weeks of department sales are
noisy, and window 2's year-earlier period starts before the log does. A retailer with a perfect plan keeps it, and
gets row A (+5.4% / +4.4%).

**Reconciled money (E106).** `CASE_NUMBERS.md` lists every headline margin figure with its five-sample range and
source run. It also lists the BRIEF figures it changed and the REPORT figures above that are single-sample or
even-demand. Five-sample re-runs added for it, all even demand:
- **E98 department size:** 3–14 launches +1.6 (1.0–2.0), 15–29 +2.8 (2.5–3.2), 30+ +3.4 (3.1–3.7).
- **E102 pooling:** +0.44 (0.34–0.50) in small departments.
- **E52 drop-ship:** for the conservative model (`samples/`, `dropship_sim_nohm.md`).

## How to reproduce every headline number

All commands run from any folder; `PY=/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python`,
`E=autoresearch/early` (absolute paths in practice). Dump folders (`<dumps>`) are any empty directory.

| Number | Command |
|---|---|
| 7-window score of the current model (per seed) | `$PY $E/eval_v2.py full [--seed N] [--only 0,1,2,3]` (cached; re-run to resume) |
| W=0 units / winner rate of the last full run | `$PY $E/w0_stats.py 7` |
| Per-window prediction dumps (inputs to everything below) | `$PY $E/diag_dump.py <window 0..6> <dumps>` |
| Headline W=0–3 table, bootstrap, COVID split | `$PY $E/robust.py <dumps> <purchases-only dumps> $E/robustness.md E18a "label"` |
| Error analysis by department / season | `$PY $E/diag_errors.py <dumps> $E/error_analysis.md` |
| Days of waiting saved, day-1 flag, calibration | `$PY $E/buyer_tables.py <dumps> $E/buyer_tables.md` |
| Buying simulation (E26) | `$PY $E/buying_sim_dumps.py <dumps> <purchases-only dumps> $E/buying_sim.md` |
| Untouched Aug 2020 holdout (E27) | `$PY $E/window_dump.py <out.npz> 2020-08-01 2030-01-01 --horizon 35` then `$PY $E/score_npz.py 10 name=<out.npz>` |
| Smaller retailer (E28) | `$PY $E/make_subsample.py 5 ~/.cache/hm_sub05`; `$PY $E/window_dump.py <out> <lo> <hi> --data ~/.cache/hm_sub05`; `$PY $E/scale_curve.py ...` |
| New brand / onboarding (E29, E32) | `$PY $E/batch_dump.py <dir> --groups Ladieswear --weeks 0 12 --windows 1 3 5 6`; `$PY $E/brand_eval.py ...`, `$PY $E/onboard_eval.py ...` |
| Quantile ranges + calibration (E30) | `$PY $E/quantile_dump.py <window> <qdumps>`; `$PY $E/quantile_eval.py <qdumps> $E/quantiles.md` |
| Newsvendor (E34) | `$PY $E/newsvendor.py <qdumps> <dumps> $E/newsvendor.md` |
| Losers, markdowns, season P&L (E37, E39) | `$PY $E/ops_sim.py <dumps> <qdumps> $E/ops_sim.md` |
| Colour split (E38) | `$PY $E/colour_split.py <dumps> $E/colour_split.md` |
| P&L sensitivity, lead time (E44, E45) | `$PY $E/ops_sens.py <dumps> <qdumps> $E/ops_sens.md` |
| SHAP appendix (E41) | `$PY $E/shap_explain.py $E/shap_appendix.md no_e7` |
| Decision day, wrong totals, P(winner) calibration (E57, E58, E60) | `$PY $E/plan_sim3.py <dumps> <pdumps> $E/plan_sim3.md` |
| Buyer's daily sheet (E59) | `$PY $E/buyer_sheet.py 2020-06-20 $E/sheets/buyer_sheet_2020-06-20.csv --calib <dumps>` |
| Drop-ship mix, buy-depth cap, reorder gate (E52–E55) | `$PY $E/plan_sim2.py <pdumps> $E/plan_sim2.md` |
| Pre-buy share, pre-buy rule, W=0 variants, open-to-buy (E47–E50) | `$PY $E/plan_dump.py 0,1,2,3,4,5,6 <pdumps>` (repeat to resume); `$PY $E/plan_sim.py <pdumps> $E/plan_sim.md` |
| Early markdown of predicted losers (E105, E105b) | `$PY $E/markdown_sim.py $E/markdown_sim.md [--weekly] <pdumps>:<replica dir> ...` (five replica samples) |
| Weekly demand shape and pre-buy share (E108) | `$PY $E/shape_sim.py $E/shape_sim.md <pdumps>:<replica dir> ...` (`_nohm` dumps for the E90 model) |
| Same at full H&M (E109) | `$PY $E/shape_sim.py $E/shape_sim_hm.md --arrow --w0=v_both <H&M pdumps>:~/.cache/hm` |
| Open-to-buy on the replica samples (E107) | `$PY $E/otb_sim.py $E/otb_sim.md <pdumps>:<replica dir> ...` |
| Drop-ship mix, even and weekly demand, five samples (E106) | `$PY $E/dropship_sim.py $E/dropship_sim.md <pdumps>:<replica dir> ...` |
| Department size and pooling per sample (E106) | `$PY $E/dept_size.py <pdumps> <out>`; `$PY $E/pool_sim.py <pdumps> <replica dir> <out>` (`samples/`) |
| Reconciled money table (E106) | `CASE_NUMBERS.md` (collects the outputs above) |
| Open-to-buy + reorder rule combined (E113) | `$PY $E/combo_sim.py $E/combo_sim.md --csv $E/samples/combo_levels.csv <pdumps>:<replica dir> ...` |

The buyer tables, P&L and ranges in this report were computed on E18a's seed-0 dumps (with the text score). The
current default (`early_train.py`: E18a without the text score, plus the E43 pre-launch model) gives the same W=1–3
numbers within seed noise.

## For a buyer: what day-1 to day-3 sales buy you (final model E18a, seed 0, 7 windows)

**Days of waiting saved** (`buyer_tables.md`, `buyer_tables.py`). After 1 day of sales the model captures 0.595 of
winner units. A plain "sort by units sold so far" only gets there after about 5 days (0.590 at day 5, 0.597 at day
6). Median over windows: **4.5 days saved at day 1**, 5.2 at day 2, 4.6 at day 3. It varies from 8.4 days (Jun–Aug
2020) to 0.1 (Feb–Apr 2020, the lockdown launches, where the model has no edge).

**A day-1 "likely winner" flag** (top of each department by the day-1 forecast; a winner is the department's top 10%
by weeks 2–8 units, so 10% is the base rate):

| Flag | Precision (flagged that win) | Recall (winners flagged) | Naive sort, same flag size |
|---|---|---|---|
| Top 5% of the department | 0.29 | 0.13 | 0.21 / 0.09 |
| Top 10% of the department | 0.27 | 0.27 | 0.18 / 0.18 |

Calibration at day 1, by decile of the forecast within the department: the top decile wins 25% of the time and sells
1.7× the department average (median 1.4×); deciles 8 / 7 win 15% / 11%; the bottom decile wins 2% and sells 0.5×.
Read it as a **ranking you can lean on, not a verdict**: about one in four top-10% flags becomes a winner, 2.5× the
base rate, and most winners are not flagged on day 1.

**Buying simulation** (`buying_sim.md`, `buying_sim_dumps.py`; the logic of `buying_sim.py` on the images branch).
For each department, stock equal to its total demand is bought: 70% before launch, split equally, and a 30% reorder
after 2 days of sales. Units sold = min(demand, stock), pooled over 3.6M units of demand.

| Reorder policy | Sold, % of demand | Unmet demand on winners | Overstock on losers |
|---|---|---|---|
| Equal split | 66.7% | 67.2% | 31.4% |
| In proportion to units sold in 2 days (naive) | 68.6% | 60.0% | 27.0% |
| **In proportion to the model's day-2 forecast** | **69.6%** | 61.8% | 28.0% |
| All on the naive top 10% | 62.1% | 57.6% | 24.0% |
| All on the model's top 10% | 63.9% | 51.6% | 21.7% |

- The forecast-proportional reorder sells **+36,000 units (+1.5%) more than the naive proportional reorder** (more in
  5/7 windows) and +104,000 more than an equal split (+2.9 points of demand).
- Putting the whole reorder on the predicted top 10% cuts lost sales on winners the most (51.6% unmet vs 57.6% for
  the naive top 10%; more sold in 6/7 windows), but starves the other 90%. It sells less overall than spreading the
  reorder.
- Limits: demand is observed sales, which H&M's own stock already capped; no sizes, lead times or markdowns.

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
| E20 seed bag of 6 in the final model | – | −0.004 vs 4-seed mean | no |
| E21 early markdowns (price drop, discounted share in days 1–W) | – | −0.010 (4 windows) | no |
| E22 competition at launch (peer count, strength vs peers) | – | −0.008 (4 windows) | no |
| E25 ViT-L/14 image encoder instead of ViT-B/32 | – | −0.010 (4 windows) | no |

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
