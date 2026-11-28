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
`rolling_eval.tsv`, and are typically ±0.04–0.06. Model = `early_train.py` at c6493d5, seed 0.

| Signal available | Winners caught | Future units captured |
|---|---|---|
| Random | 0.10 | ≈0.32 |
| Before launch (attributes, season, text) | 0.16 (0.13–0.19) | 0.44 (0.38–0.48) |
| **Naive:** sort by units sold, day 1 / 2 / 3 | 0.17 / 0.22 / 0.24 | 0.49 / 0.54 / 0.56 |
| **Model:** day 1 / 2 / 3 | **0.24 / 0.29 / 0.31** | **0.55 / 0.60 / 0.63** |

- **Model vs naive.** The model beats the naive sort in all 7 windows on winners caught, at every W, by about +0.07
  on average. On units captured it wins 6/7 at every W. The loss is the Feb–Apr 2020 window, whose launches ran
  straight into the lockdown.
- **Stability.** Pre-COVID windows (Jun 2019–Jan 2020) average 0.25 / 0.30 / 0.33 winners caught; the COVID windows
  (Feb–Jul 2020) average 0.24 / 0.28 / 0.28. In spring 2020, 86% of early sales were online while stores were shut,
  and early sales then predicted later sales less well. Correlation within department fell from 0.35 to 0.25.
- **Ceiling.** Sampling noise is not the limit: a model that knew true demand would capture about 99.7% of units.
  The limit is information. The day-3 model is worth about a week of waiting for the naive sort (naive after 7 days:
  0.54). Training the same features inside the test window, with no time shift, reaches only about 0.61–0.64.

## Images (E10): the first new information that helps

The Kaggle set has one product photo per article (105,100 of 105,542). We embedded each with an off-the-shelf
OpenCLIP ViT-B-32 model and turned the embedding into features: an out-of-fold ridge from the image to the article's
department-relative 7-week outcome, plus 8 principal components. Images exist before launch, so this is pre-launch
information. Same 7 windows, seed 0, model `early_train.py` at d53a95a vs c6493d5.

| Signal available | Winners caught, no images | with images | Units captured, no images | with images |
|---|---|---|---|---|
| Before launch: attributes | 0.158 | 0.191 (up 7/7) | 0.436 | 0.498 (up 7/7) |
| Before launch: attributes + text | 0.194 | 0.211 (up 5/7) | 0.477 | 0.493 |
| Day 1 | 0.243 | **0.263** (up 6/7) | 0.551 | **0.582** (up 7/7) |
| Day 2 | 0.291 | **0.301** (up 5/7) | 0.602 | **0.620** (up 6/7) |
| Day 3 | 0.307 | **0.317** (up 6/7) | 0.631 | **0.638** (up 4/7) |

- **The 7-window score rises from 0.5949 to 0.6133 (+0.018), better in all 7 windows.** It is the only bet of ten
  (E1–E10) that clears the +0.004 bar. A note on the table above: the earlier "before launch 0.16" model never used the
  product text. With text it catches 0.194, and images add 0.017 more.
- **The image matters most when sales tell least.** On day 1 it adds +0.03 units captured; by day 3 only +0.007, as
  early sales take over. On day 1, the model with images is about as good as the model without them on day 2.
- **What works, and what doesn't:** a supervised score ("does this look like a winner in this department?") works.
  Visual analogs (outcomes of the most similar past launches), similarity to recent winners ("visual trend"), CLIP
  text, and image + text together all fail on the 7 windows.
- **New styles vs new colours.** 72% of winners are new styles with no earlier colour. For them, images add about
  +0.01 winners caught on day 1. Before launch, most of the image gain is on new colours of existing styles (+0.11),
  where the photo identifies the product whose earlier colours already sold.
- **Cost:** about 7 minutes to embed all 105k images on the Mac's GPU, and 1.6 GB of memory.

For the retailer, the photos they already have for every style are worth using: they add about as much as a day of
waiting, which is most valuable in the first days. The gain for genuinely new styles is modest with one photo and a
generic model. Several photos per style, or an image model tuned to fashion, are the next things to try.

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
- **What did not help:** buyer profiles, buyer "taste" and trendsetter scores, analog (nearest-past-launch)
  features, text embeddings beyond the supervised text score, colour trends, geographic spread, launch-drop size,
  un-censored labels, ranking objectives (LambdaRank) and most tuning. A department offset and a sold-out share of
  earlier colours looked useful in one window but not over 7, so they were removed. See `agenda.md`.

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
