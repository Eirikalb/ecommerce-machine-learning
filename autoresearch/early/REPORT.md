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
  early sales take over. The day-1 gain (+0.031) is about 60% of what a second day of sales adds without images (+0.051).
- **What works, and what doesn't:** a supervised score ("does this look like a winner in this department?") works.
  Visual analogs (outcomes of the most similar past launches), similarity to recent winners ("visual trend"), CLIP
  text, image + text together, a larger CLIP (ViT-B-16), a second image model alongside, and separate scores per
  index group all fail on the 7 windows.
- **New styles vs new colours.** 72% of winners are new styles with no earlier colour. For them, images add about
  +0.01 winners caught on day 1. Before launch, most of the image gain is on new colours of existing styles (+0.11),
  where the photo identifies the product whose earlier colours already sold.
- **Cost:** about 7 minutes to embed all 105k images on the Mac's GPU, and 1.6 GB of memory.

### How solid is the image gain?

Paired bootstrap: 200 resamples of test articles within each department (as `rolling_eval.py`). The same resample
scores both models, so the interval is on the difference. Score = units captured, mean over W=1–3
(`diag_preds.py`, `diag_e10.py`).

| Windows | Gain in score [95% CI] | Gain in winners caught [95% CI] |
|---|---|---|
| Pre-COVID, Jun 2019–Jan 2020 (4) | +0.012 [−0.001, +0.023] | +0.014 [−0.001, +0.021] |
| COVID, Feb–Jul 2020 (3) | +0.027 [+0.007, +0.045] | +0.015 [−0.001, +0.025] |
| All 7 | **+0.018 [+0.007, +0.029]** | **+0.014 [+0.003, +0.020]** |
| All 7, day 1 only | +0.031 [+0.009, +0.045] | +0.020 [+0.003, +0.028] |
| All 7, day 3 only | +0.007 [−0.007, +0.024] | +0.011 [−0.004, +0.024] |

- **Every window gains, but no single window is conclusive.** Each window has only about 25 winners per department, so
  6 of 7 per-window intervals include zero. Pooled over the 7 windows, none of the 200 resamples shows a gain ≤ 0.
- **Pre-COVID alone,** the gain is +0.012 and positive in all 4 windows. The interval just touches zero (P(gain ≤ 0)
  = 0.05). The gain is about twice as large in the COVID windows, where early sales predicted least.
- **Four seeds** (both models rerun per seed): seed 0 +0.018 (7/7 windows up), seed 1 +0.014 (5/7; the two falls are
  −0.002 and −0.000), seed 2 +0.019 (7/7; 0.596 → 0.616), seed 3 +0.019 (7/7; 0.590 → 0.609). **Mean gain +0.018,
  better in 26 of 28 window × seed pairs.** The seed-to-seed spread of the gain (about ±0.002) is far smaller than the
  gain. The COVID windows gain about +0.025 on every seed, the pre-COVID windows +0.012 to +0.015.
- **Could the image model already know the answer?** No text prompts are used anywhere: CLIP's image tower turns each
  photo into features without any wording about trends. But CLIP-laion2b was trained on web images crawled up to 2021,
  which may include H&M's own 2019–2020 photos, and bestsellers more often. As a check we used an ImageNet-1k
  ResNet-50 instead, trained on images from about 2012, years before these products existed. Same recipe: **+0.014
  (1/7 falls) against +0.018 for CLIP.** About 80% of the gain needs no knowledge of the future. Before launch the
  picture is less clear. ResNet adds almost nothing over attributes + text (0.195 vs 0.194 winners caught), while CLIP
  reaches 0.211. That difference could be CLIP's better understanding of clothing, or familiarity from pretraining; we
  can't tell them apart here.
- **The image alone is weaker than the attributes** before launch: image features only catch 0.143 of winners
  (units 0.409), against 0.160 (0.436) for attributes only. Both beat random (0.10). The image adds to the attributes
  (+0.033, better in 7/7) rather than replacing them.

### Where images help: cold start, departments, seasons

Pooled over the 7 windows: 2,139 department winners, 72% of them new styles with no earlier colour.

| Winners caught (units captured) | Day 0, base → images | Day 1, base → images | Day 3, base → images |
|---|---|---|---|
| New style (1,534 winners) | 0.158 → 0.198 (0.452 → 0.477) | 0.245 → 0.263 (0.558 → 0.577) | 0.309 → 0.319 (0.629 → 0.640) |
| New colour of an existing style (605) | 0.152 → 0.250 (0.393 → 0.534) | 0.243 → 0.268 (0.540 → 0.597) | 0.309 → 0.322 (0.631 → 0.633) |

(Day 0: the base has attributes only; the image model also has the product text.)

- **Cold start:** for brand-new styles, images add +0.02 winners caught on day 1 and +0.04 before launch (with text).
  The gains are bigger for new colours of existing styles, because the photo links the product to its earlier colours'
  sales.
- **By garment type (day 1, units captured):** the largest gains are in fashion-led garments: trousers +0.09, knitwear
  +0.08, ladies' dresses +0.05, girls' dresses/skirts +0.05, fancy jersey +0.04. There's no gain in basics and
  functional items: jersey basic −0.005, shoes −0.02, outdoor −0.02. Of 33 departments with at least 25 winners,
  23 gain on day 1 and 26 before launch. The per-department numbers rest on 25–70 winners each, so they are noisy.
- **By launch month (day 1):** gains in 10 of 12 months; the largest are in October–November and April–June. May
  and July are slightly negative.
- **Pooling a style's colours** (E10f): adding the early sales of the colours launched in the same wave (on or before
  the article) raises the style-level metric by +0.006 units captured (better in 6/7) and +0.004 winners caught
  (6/7), but the article-level score only by +0.002 (3/7 falls), so it is not part of the model. Pooling the image score
  over a wave adds nothing. Images alone lift the style-level units captured from 0.746 to 0.756 (6/7).
- **Images + the early loop's best feature** (C2): the purchase-only loop's one keep, a two-level style × colour-share
  model of the launch wave (+0.004 without images), on top of the image model: +0.002 (4/7 windows fall), style level
  +0.006. Not merged. Once the image is in, much of what the wave model added is already known: the photo identifies
  the style. If the retailer plans per style rather than per colour, wave pooling is the better choice (0.762 vs 0.756).

For the retailer, the photos they already have for every style are worth using: on day 1 they are worth more than half of a
second day of sales. The gain for genuinely new styles is modest with one photo. A larger generic
model did not raise it (ViT-B-16 = ViT-B-32). More pictures per style (on-model shots, details) are the next thing to
try; an image model tuned to fashion would need care, because public fashion models may have been trained on this very
H&M data set.

### Gallery: the picks, with photos

[GALLERY.md](GALLERY.md) shows, for the four departments with the most units sold in Oct–Nov 2019, the model's top 8
new articles before launch and after 2 days of sales, with photos and true outcomes. Over all departments in that window:

| | Winners in predicted top 10% | Predicted top 10% that sold in the top half | Units vs perfect pick |
|---|---|---|---|
| Before launch (attributes, text, photo) | 17% (random 10%) | 66% | 46% |
| After 2 days of sales | 28% | 82% | 60% |

What the photos show: the model knows what is in season (glitter, prints, satin, lace, mock necks). The winners it
catches are the *wearable* versions: plain long-sleeved high-neck tops and jumpers, a black lace two-pack. Its
confident misses are *statement* versions of the same trends: a sleeveless glitter tank, a zebra slip dress, a satin wrap
dress. Dresses are the weak spot (0 of the top 8). The first days of sales then separate the two kinds.

### What this would mean for a buyer

A simple buying simulation (`buying_sim.py`) over all 7 windows: 446 department × window pairs, 3.6 million units of
demand. Per department, the buyer buys exactly its total demand: 70% before launch and a 30% reorder after 2 days of
sales. We vary only *how* the stock is spread across the new articles.

| Policy (before launch → after 2 days) | Unmet demand on winners | Overstock on losers | Reorder landing on winners | Demand served |
|---|---|---|---|---|
| Equal → equal (no information) | 683k units (67%) | 1,142k | 9% | 66.7% |
| Equal → top 10% by day 1–2 sales (naive) | 582k (57%) | 872k | 26% | 62.2% |
| Photo model → model's top 10% | **496k (49%)** | **699k** | **33%** | 62.6% |
| Equal → in proportion to day 1–2 sales | 610k (60%) | 984k | 17% | 68.6% |
| Photo model → in proportion to the model | 557k (55%) | 878k | 14% | **70.3%** |

Winners = the department's true top 10% by week 2–8 units; losers = its bottom half. The percentage after unmet demand
is the share of winners' demand left unserved. Overstock is stock left over on losers.

- **Reordering into the predicted top 10%** puts a third of the reorder on true winners (naive rule 26%, equal 9%).
  Against the naive rule, that leaves 86k fewer units unmet on winners (−15%) and 173k fewer units overstocked on
  losers (−20%), better in 7/7 windows. Against equal allocation, overstock on losers falls by 39%.
- **But a top-10% rule is too blunt on its own.** It piles 30% of the volume onto 10% of the articles, so total demand
  served falls below equal allocation (62.6% vs 66.7%). A false positive gets a lot of stock.
- **Reordering in proportion to the prediction** is the better policy, and the model wins there too. It serves 70.3% of
  demand, against 68.6% for reordering on early sales and 66.7% for equal: 61k more units sold than the naive
  proportional rule and 130k more than equal, better in 7/7 windows against both. It also leaves 9% less unmet
  demand on winners and 11% less overstock on losers than the naive proportional rule (7/7).
- **The photo alone, before any sale,** is already worth using for the initial buy. Splitting the first 70% by the
  pre-launch prediction instead of equally serves 68.9% instead of 66.7% of demand and cuts overstock on losers by 14%
  (7/7 windows). That is as much as reordering on early sales achieves.

**Assumptions, stated plainly.** Demand = observed week 2–8 sales. Those sales were capped by H&M's real stock, so true
winners' demand is understated, which favours no policy in particular. The department total is assumed known; only
the split is decided. The reorder arrives in time for weeks 2–8. There are no sizes, lead times, minimum order
quantities or markdowns. The numbers show *direction and relative size*, not a profit forecast. Per-window results are
in `buying_sim.tsv`.

### How to run it

```bash
.venv/bin/python autoresearch/early/predict_winners.py --start 2019-10-01 --w 0 2
.venv/bin/python autoresearch/early/predict_winners.py --start 2020-04-01 --w 0 2
.venv/bin/python autoresearch/early/gallery_build.py autoresearch/early/predictions/winners_2019-10-01_2019-12-01_W0.csv autoresearch/early/predictions/winners_2019-10-01_2019-12-01_W2.csv gallery_tables.md 4 8
```

- `predict_winners.py` splits the log at the window exactly as the evaluation does (it trains on launches whose
  outcome was complete before the window opens and uses no transactions after its start, except each new article's
  own first W days), trains the final image model (`early_train.py`, d53a95a), and writes
  `predictions/winners_<window>_W<w>.csv`. That's one row per new article, ranked within its department: predicted and
  actual weeks 2–8 units, predicted and true rank, `is_winner`, and the photo path. About a minute per window.
- Needs `~/.cache/hm/` with the Kaggle parquet files and `clip_vitb32.parquet` (from `clip_embed.py`, about 7 minutes
  on the Mac GPU).
- It reproduces the logged 7-window results: Oct–Nov 2019, W=0 units captured 0.464, W=2 0.599. Apr–May 2020: 0.479 /
  0.619.
- `gallery_build.py` builds the GALLERY.md tables and copies the shown photos into `gallery/`.
- `buying_sim.py` reads every `predictions/winners_*_W0.csv` / `_W2.csv` pair (run `predict_winners.py --w 0 2` for all
  7 windows: starts 2019-06-01, -08-01, -10-01, -12-01, 2020-02-01, -04-01, -06-01) and prints the policy table.
  `--initial 0.5` changes the pre-launch share of the buy.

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
- **H&M only; mostly seed 0.** The image gain is checked on 4 seeds; the other results are seed 0. Intervals are per window; the model–naive gap is consistent in direction, but the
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
