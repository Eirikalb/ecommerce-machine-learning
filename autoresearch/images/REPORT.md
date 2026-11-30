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
`rolling_eval.tsv`, and are typically ±0.04–0.06. Seed 0. The purchases-only model is `early_train.py` at c6493d5;
the current model (a30e8be) adds the product photo and text (sections "Images" and "Second step" below).

| Signal available | Winners caught | Future units captured |
|---|---|---|
| Random | 0.10 | ≈0.32 |
| Before launch, purchases-only model (attributes, season, no text) | 0.16 (0.13–0.19) | 0.44 (0.38–0.48) |
| **Before launch, current model** (attributes, earlier colours, price, text, photo) | **0.26 (0.23–0.28)** | **0.57 (0.51–0.60)** |
| **Naive:** sort by units sold, day 1 / 2 / 3 | 0.17 / 0.22 / 0.24 | 0.49 / 0.54 / 0.56 |
| Purchases-only model: day 1 / 2 / 3 | 0.24 / 0.29 / 0.31 | 0.55 / 0.60 / 0.63 |
| **Current model: day 1 / 2 / 3** | **0.27 / 0.31 / 0.32** | **0.59 / 0.62 / 0.64** |

- **The current model, before a single sale, does about as well as sorting by two days of sales** (0.26 winners
  caught vs 0.22; 0.57 units captured vs 0.54). After the first day it stays ahead of the naive sort at every W.
- **Model vs naive** (purchases-only model). It beats the naive sort in all 7 windows on winners caught, at every W, by about +0.07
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
  text, image + text together in one linear score, a larger CLIP (ViT-B-16), a second image model alongside, and
  separate scores per index group all fail on the 7 windows. (Image + text do add up in a small network: see "Second
  step" below.)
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
model did not raise it on its own (ViT-B-16 and ViT-L-14 = ViT-B-32); a better way of reading the embeddings did (next
section). More pictures per style (on-model shots, details) are still worth trying; an image model tuned to fashion would
need care, because public fashion models may have been trained on this very H&M data set.

### Second step: a small network on photo + text (E10n, the current model)

The first image model turns the photo into one linear score plus 8 summary dimensions. The second step adds a small
neural network (two hidden layers, PyTorch on the Mac GPU) that reads the photo embedding from a larger CLIP model
(OpenCLIP ViT-L-14), the CLIP embedding of the product name and description, and a learned code for the department. It
predicts the article's department-relative 7-week outcome; as with the other scores, train articles get out-of-fold
predictions. Its output is one more feature for the same LightGBM models.

| Signal available | Winners caught, photo-only model (d53a95a) | photo + text network (E10n) | Units captured, d53a95a | E10n |
|---|---|---|---|---|
| Before launch | 0.211 | **0.238** | 0.493 | **0.536** |
| Day 1 | 0.263 | **0.274** | 0.582 | **0.595** |
| Day 2 | 0.301 | **0.306** | 0.620 | **0.621** |
| Day 3 | 0.317 | 0.316 | 0.638 | **0.642** |

- **7-window score 0.6133 → 0.6192 (+0.006),** better in 5 of 7 windows. Training on the Mac GPU is not bit-for-bit
  reproducible, so we ran the recipe five times (three on seed 0, two on seed 1): the gain was +0.0025 to +0.0108,
  mean **+0.0065**, and every run fell in the same two windows (Oct–Nov 2019 and the Feb–Mar 2020 lockdown launches).
  The feature is now cached per window, so the published numbers reproduce exactly from the cache. A fresh copy
  retrains it and lands within that spread (0.6180 vs 0.6192; `REPRO.md`).
- **The gain is largest before launch:** +0.027 winners caught and +0.043 units captured. From day 2 on, sales take
  over and the gain fades.
- **A fuller pre-launch model (E10s).** The before-launch model had never used two things a buyer knows before
  launch: how the product's earlier colours sold in their first 4 weeks, and the department's seasonal pattern. With
  both, and the same Tweedie objective and bag of 3 as the day-1–3 models, it reaches **0.244 winners caught and 0.553
  units captured** (seed 1: 0.253 / 0.555), against 0.238 / 0.536 (0.243 / 0.530). Units captured go up in 6 of 7
  windows on both seeds. The day-1–3 models are unchanged.
- **Plus the launch price (E10u), with a leak found and removed.** A buyer sets the price before launch; in this data
  it is only visible in the launch-day transactions. The plain launch-day average price looked like a big win (+0.022
  units captured and winners caught before launch), but it partly leaked: online and store prices differ, so the
  day-0 average encodes the share of launch-day sales that were online, and that share is itself a strong outcome signal
  (rank correlation −0.20). Normalised within each channel, the launch price is clean (it adds nothing beyond the
  article's own list price on days 1–13, `price0_check.txt`) and still helps: **0.255 winners caught and 0.566 units
  captured before launch** (seed 1: 0.256 / 0.563), up in 6 of 7 windows on seed 0 and 5 of 7 on seed 1.
- The gallery and the buying simulation below use this full pre-launch model; the bootstrap right below compares E10n
  without the E10s/E10u additions against d53a95a.
- **What made the difference is the head, not the encoder.** On their own, a larger CLIP (ViT-L-14: 0.6127, −0.001)
  and the network on the photo alone (+0.000, though +0.018 winners caught before launch) did not move the score.
  Photo and text together in the network did. A single linear score on photo + text had failed earlier (−0.003): the
  network with a department code is what lets the two add up.
- **Tried and not kept:** folds grouped by product (−0.006), a bag of 5 networks instead of 3 (within the run-to-run
  spread), CLIP text from the larger model, a stacked pre-launch forecast in the day-1–3 models (+0.001), and the
  novelty features below. Feeding the network the price, earlier colours' sales and product type as well came closest:
  +0.012 and +0.002 on two seeds, but it lost the same two windows (Dec–Jan, Apr–May) both times, so it fails the
  "no more than 2 of 7 windows down" rule.
- **Trend momentum doesn't help either.** Each launch got the recent sales momentum of its look (k-means clusters of the
  photos, 100 or 300 of them) or of its dominant colour (from the pixels): its share of sales over the last 4–8
  weeks against a year earlier and against the 8 weeks before. All are time-respecting, and all lowered the score
  (−0.002 to −0.004) and the pre-launch units captured (−0.007 to −0.012). Neither did nearest-neighbour analogs
  (the outcomes of the most similar past launches) at any k. What a look sold recently says less about a new launch
  than a supervised reading of the photo does.

**How solid is it?** Same paired bootstrap as for the first image step (200 resamples of test articles within each
department, E10n vs d53a95a; full output in `e10n_bootstrap.txt`):

| | Gain in units captured [95% CI] | Gain in winners caught [95% CI] |
|---|---|---|
| **Before launch, all 7 windows** | **+0.042 [+0.019, +0.066]** | **+0.026 [+0.009, +0.046]** |
| Before launch, pre-COVID (4) / COVID (3) | +0.046 [+0.018, +0.077] / +0.038 [+0.004, +0.068] | +0.023 / +0.031 |
| Day 1 | +0.013 [−0.014, +0.030] | +0.010 [−0.003, +0.029] |
| Score, days 1–3 | +0.006 [−0.014, +0.018] | +0.003 [−0.003, +0.019] |

- **Before launch the gain is real:** no resample shows a gain ≤ 0, it holds in both pre-COVID and COVID windows, and
  6 of 7 windows go up. After launch it is positive on average over runs but too small to prove on 7 windows.
- **It helps where the first image model didn't.** On day 1 all of the gain is on brand-new styles (+0.029 units
  captured; new colours of existing styles −0.025). Ladies' dresses, the weak spot so far, gain the most (day 1 winners
  caught 0.275 → 0.374; the Dresses department before launch 0.44 → 0.55 units captured), along with Divided, Menswear
  and Sport. Knitwear and swimwear lose a little (−0.05 units captured on day 1).
- **The photo + text network alone, without attributes,** is as good before launch (0.495 units captured) as the whole
  photo-only model with attributes and text (0.493).
- **Four seeds, current model vs d53a95a** (each seed reruns both, the network trained afresh per seed): day 1–3 score
  +0.006 / +0.011 / +0.007 / +0.011 (seeds 0–3), **mean +0.009, positive on every seed**; before-launch units captured
  0.566 / 0.563 / 0.575 / 0.571 against 0.494 / 0.501 / 0.503 / 0.502, **about +0.07 on every seed**.

**Is a novel look good or bad?** For every launch we measured how similar its photo is to the same department's
launches of the past year (other colours of the same product excluded). **Familiar sells, in every season.** Among
51,000 launches from Nov 2018 to Apr 2020, the most familiar fifth of each department became winners 12.0% of the time
and the most novel fifth 6.6%. On the following window's launches it was 7.0% and 2.4%. The pattern holds in winter,
spring, summer and autumn (rank correlation +0.12 to +0.16), and is strongest for November–December launches. It adds
information beyond the image score, but as extra model features it did not clear the bar (+0.0015); the network
already picks up most of it. For a buyer, a very new look is a reason for a smaller first buy and a fast read of early
sales, not a reason to skip it. The winners in this data are mostly safe versions of known looks.

**Cost:** embedding all 105k photos with ViT-L-14 takes about 55 minutes on the Mac GPU (1.4–2.5 GB of memory, run
in resumable chunks). The network adds 20–40 seconds per window.

### Gallery: the picks, with photos

[GALLERY.md](GALLERY.md) shows, for the four departments with the most units sold in Oct–Nov 2019, the current model's
top 8 new articles before launch and after 2 days of sales, with photos and true outcomes. Over all departments in that
window:

| | Winners in predicted top 10% | Predicted top 10% that sold in the top half | Units vs perfect pick |
|---|---|---|---|
| Before launch (attributes, earlier colours, price, text, photo) | 23% (random 10%; photo-only model 17%) | 68% (66%) | 51% (46%) |
| After 2 days of sales | 26% (28%) | 81% (82%) | 59% (60%) |

What the photos show: the model favours the familiar, wearable version of the season's look: neutral high-neck
jumpers, a plain black mock-neck body, a black lace two-pack. In fancy jersey it ranks the department's true top three
first before a single sale (4 of its top 8 are winners); the photo-only model had a sleeveless glitter tank (true #49)
first. It can't tell the winners apart within a family of similar jumpers, and statement pieces (a zebra body, a
frilled lace bralette) are still its confident misses. Dresses are the weak spot in this window (2 of the top 8 before
launch, both colours of one dress). The first days of sales then sort the similar items and rescue the bold piece that sells. Oct–Nov 2019 is
one of the two windows where the new model is slightly worse after 2 days.

### What this would mean for a buyer

A simple buying simulation (`buying_sim.py`) over all 7 windows: 446 department × window pairs, 3.6 million units of
demand. Per department, the buyer buys exactly its total demand: 70% before launch and a 30% reorder after 2 days of
sales. We vary only *how* the stock is spread across the new articles.

| Policy (before launch → after 2 days) | Unmet demand on winners | Overstock on losers | Reorder landing on winners | Demand served |
|---|---|---|---|---|
| Equal → equal (no information) | 683k units (67%) | 1,142k | 9% | 66.7% |
| Equal → top 10% by day 1–2 sales (naive) | 583k (57%) | 873k | 26% | 62.2% |
| Model → model's top 10% | **486k (48%)** | **640k** | **32%** | 63.0% |
| Equal → in proportion to day 1–2 sales | 610k (60%) | 984k | 17% | 68.6% |
| Model → in proportion to the model | 525k (52%) | 821k | 15% | **71.5%** |

Winners = the department's true top 10% by week 2–8 units; losers = its bottom half. The percentage after unmet demand
is the share of winners' demand left unserved. Overstock is stock left over on losers. Model = the current model
(E10n + E10s + E10u); the photo-only model's figures are given where they differ.

- **Reordering into the predicted top 10%** puts a third of the reorder on true winners (naive rule 26%, equal 9%).
  Against the naive rule, that leaves 97k fewer units unmet on winners (−17%) and 233k fewer units overstocked on
  losers (−27%); unmet is lower in 6/7 windows, overstock in 7/7. Against equal allocation, overstock on losers falls by 44%.
- **But a top-10% rule is too blunt on its own.** It piles 30% of the volume onto 10% of the articles, so total demand
  served falls below equal allocation (63.0% vs 66.7%). A false positive gets a lot of stock.
- **Reordering in proportion to the prediction** is the better policy, and the model wins there too. It serves 71.5% of
  demand (photo-only model 70.3%), against 68.6% for reordering on early sales and 66.7% for equal: about 105k more
  units sold than the naive proportional rule and 175k more than equal, better in 7/7 windows against both. It also
  leaves 14% less unmet demand on winners and 17% less overstock on losers than the naive proportional rule (7/7).
- **The prediction alone, before any sale,** is already worth using for the initial buy. Splitting the first 70% by the
  pre-launch prediction instead of equally serves 70.3% instead of 66.7% of demand (photo-only model 68.9%) and cuts
  overstock on losers by 18% (7/7 windows). That is more than reordering on early sales achieves (68.6%).
- **The more is bought before launch, the more the pre-launch forecast matters** (`buying_sim.py --initial`; demand
  served):

  | Share bought before launch | Equal | Reorder on early sales | Pre-launch forecast only (equal reorder) | Model before launch + model reorder |
  |---|---|---|---|---|
  | 50% | 66.7% | 67.7% | 69.8% | **72.0%** |
  | 70% | 66.7% | 68.6% | 70.3% | **71.5%** |
  | 90% | 66.7% | 67.8% | 70.4% | **70.7%** |

  At 90% pre-bought, the pre-launch forecast alone delivers almost all of the gain (70.4% vs 70.7%). With a large
  reorder budget (50%), reordering on the model is worth most (72.0%), and the early-sales rule barely beats equal.
- **The forecast's size is calibrated, and there is a dial.** Allocating in proportion to forecast^α
  (`buying_sim.py --alpha`): α = 0.5 / 0.8 / 1 / 1.2 / 1.5 / 2 serves 70.6 / 71.4 / **71.5** / 71.1 / 69.7 / 66.0% of
  demand. Plain proportional allocation is best for total sales (the early-sales rule peaks lower, 68.8% at α = 0.8). A
  buyer who cares most about not running out of the bestsellers can tilt further: α = 1.5 cuts unmet demand on winners
  from 52% to 46% for 1.8 points less total sales.
- **The model lets the buyer act a day sooner.** With the reorder placed after 1 day of sales instead of 2
  (`buying_sim.py --reorder-w 1`, `buying_sim_w1.tsv`), the model's proportional policy still serves 70.9% of demand
  (71.5% after 2 days), while reordering on early sales drops to 67.4%, barely above equal buying (66.7%). The model
  after one day beats early sales after two (70.9% vs 68.6%), in 7/7 windows against the same-day rule.

**Assumptions, stated plainly.** Demand = observed week 2–8 sales. Those sales were capped by H&M's real stock, so true
winners' demand is understated, which favours no policy in particular. The department total is assumed known; only
the split is decided. The reorder arrives in time for weeks 2–8. There are no sizes, lead times, minimum order
quantities or markdowns. The numbers show *direction and relative size*, not a profit forecast. Per-window results are
in `buying_sim.tsv`.

### Where it works

Pooled over the 7 windows (23,335 launches, 2,139 winners; `where_it_works.py`, full table in `where_it_works.txt`).
Winners caught = share of the department's true top 10% that is in the model's top 10%; random = 0.10.

| | Winners | Before launch | After 2 days | Naive sort, 2 days | Pre-launch shortlist sold in top half |
|---|---|---|---|---|---|
| **All departments** | 2,139 | **0.25** | **0.30** | 0.22 | 74% |
| Ladieswear | 918 | 0.26 | 0.32 | 0.27 | 77% |
| Baby/Children | 754 | 0.22 | 0.27 | 0.16 | 71% |
| Divided | 298 | 0.28 | 0.31 | 0.20 | 75% |
| Menswear | 121 | 0.35 | 0.39 | 0.33 | 74% |
| Ladies' dresses | 131 | 0.29 | 0.34 | 0.24 | 82% |
| Fancy jersey | 632 | 0.27 | 0.31 | 0.20 | 76% |
| Trousers | 67 | 0.25 | 0.39 | 0.21 | 72% |
| Knitwear | 136 | 0.21 | 0.27 | 0.26 | 72% |
| Swimwear | 65 | 0.29 | 0.34 | 0.34 | 75% |

- **Before a single sale, the model's shortlist beats the naive sort after 2 days of sales** (0.25 vs 0.22 winners
  caught), and three in four of its picks sell in the top half of their department.
- **The model adds most where early sales say least:** kids' wear (0.27 vs 0.16 for the naive sort after 2 days),
  Divided, fancy jersey and trousers. Ladies' dresses, the photo-driven category, have the best pre-launch shortlist
  (82% in the top half).
- **Where it adds little:** knitwear and swimwear, where two days of sales alone do about as well (0.26–0.34), and
  girls' dresses and skirts (0.16 before launch). For these a buyer should lean on early sales.

### Cold start: a brand the model has never seen

To mimic onboarding a new brand, each of three H&M index groups was held out in turn: the model is trained only on
the other groups' launches and scores the held-out group's launches, before launch and after 1 day, on the same 7
windows (`transfer_eval.py`, full table in `transfer_results.txt`). Units captured, mean over the windows:

| Held-out group | Random | Own history (normal model) | Full model, other groups only | Photo + text + price + catalogue attributes, other groups only | Photo + text + price only |
|---|---|---|---|---|---|
| **Before launch** | | | | | |
| Ladieswear | 0.335 | 0.574 | 0.456 | 0.455 | 0.437 |
| Divided | 0.317 | 0.559 | 0.489 | 0.451 | 0.439 |
| Menswear | 0.320 | 0.665 | 0.411 | 0.388 | 0.376 |
| **After 1 day of sales** (naive sort by day-1 units in brackets) | | | | | |
| Ladieswear | | 0.604 | 0.528 | 0.532 (0.502) | 0.497 |
| Divided | | 0.563 | 0.486 | 0.504 (0.481) | 0.485 |
| Menswear | | 0.681 | 0.457 | 0.424 (0.444) | 0.426 |

"Price" is the launch price relative to the product type; "catalogue attributes" are product type, pattern, colour and
garment group, which any brand can map onto a shared taxonomy. Neither variant uses departments or brand history,
and the network has no department code.

**For a multi-brand retailer onboarding new brands:**
- **The first buy of a brand with no history can already be ranked.** A model trained on other brands' launches, fed only the new
  brand's photos, names and descriptions, prices and basic product type and colour, captures 0.45 of the winners'
  units in Ladieswear and Divided before launch, against 0.32–0.34 at random and 0.56–0.57 once the brand's own
  history is in the model. In ranking terms that is about half of the eventual value from day zero (50–55%); in
  stock terms about a third (see the buying table below). In Menswear, whose
  customers and departments differ most from the rest, it is only a fifth.
- **The photos and text do most of that work** (0.44 of the 0.45), but they do not transfer better than a full model
  trained on other brands does. They are simply the part of the signal that exists before the brand has sold anything.
- **After launch, use the brand's own early sales.** From the first day of sales the cross-brand model is no better
  than sorting by the brand's own day-1 sales (0.50–0.53 vs 0.48–0.50; Menswear 0.42 vs 0.44). The model trained with
  the brand's own history is clearly better (0.56–0.68), so the history a brand builds up in its first months is what
  makes the forecast valuable.
- **How much history does a new brand need?** Letting the model also see the held-out group's most recent 3 or 6
  months of finished launches (`transfer_eval.py --modes full_h3 full_h6`), before-launch units captured go:

  | Own history in training | Ladieswear | Divided |
  |---|---|---|
  | none | 0.456 | 0.489 |
  | last 3 months | 0.520 | 0.478 |
  | last 6 months | 0.554 | 0.528 |
  | all (about 1.5 years) | 0.574 | 0.559 |

  After 6 months of its own launches, a brand's pre-launch forecast recovers about 90% of the full-history gain over
  random (Ladieswear 92%, Divided 87%); 3 months gets Ladieswear to 77%. Day-1 numbers follow the same curve
  (Ladieswear 0.528 → 0.557 → 0.586 → 0.604).
- **In the buying simulation the cross-brand forecast is worth less than its ranking suggests, and needs hedging.**
  (`transfer_eval.py buy`, `transfer_buying.txt`; 70% bought before launch, reorder after 2 days; demand served.)

  | Held-out group | Equal | Initial buy split by the forecast | Forecast + model reorder | Reorder on early sales |
  |---|---|---|---|---|
  | Ladieswear, cross-brand model, proportional | 66.7% | 67.3% | 68.1% | 68.9% |
  | Ladieswear, cross-brand model, square root of the forecast | 66.7% | 67.8% | 68.9% | 68.7% |
  | Ladieswear, own-history model, proportional | 66.7% | **70.6%** | **71.9%** | 68.9% |
  | Divided, cross-brand model, proportional | 66.7% | 66.8% | 66.2% | 67.4% |
  | Divided, cross-brand model, square root of the forecast | 66.7% | 67.9% | 68.6% | 68.0% |
  | Divided, own-history model, proportional | 66.7% | **69.5%** | **69.9%** | 67.4% |

  A model that has never seen the brand gets the order roughly right but the gaps between articles wrong, so plain
  proportional allocation over-commits. Allocating by the square root of its forecast earns about +1 point of demand
  served on the initial buy, about a third of what the brand's own history earns (+2.8 to +3.9 points). For a new brand, the
  first buy should lean on the forecast only gently, and lean on it more as the brand's own launches accumulate.
- **Caveat:** H&M's index groups share one design team, one customer base and one photo style. A genuinely different
  brand, photographed differently and sold to different customers, will transfer less than this.

### Will the photo model survive another brand's photography? (E15)

A multi-brand retailer mixes brands that shoot differently. E15 re-photographed two windows' launches synthetically
(Oct–Nov 2019, 4,586 launches; Apr–May 2020, 5,579). Each photo was mirrored, cropped tighter, given a looser frame,
and had its light-grey background replaced with white, beige or dark grey. It was then re-scored with image probes
trained on H&M's own photos (`style_robust.py`, `style_robust*.txt`). Re-embedding the unchanged photo reproduces the
stored embedding (cosine 1.000).

- **Framing is safe.** The production-style probe (MLP with a department embedding) barely moves on a mirrored, cropped
  or zoomed-out photo: shift ≤0.3 SD, and it still wins roughly its fair share (43–56%) of the predicted top 25% when
  half the assortment is reframed. A plain ridge is not safe here: it loses 0.4–1.1 SD.
- **Background is not.** A white, beige or dark background lowers the score by 1.9–4.8 SD. A random half of the
  assortment shot that way wins only 0.5–13% of the department's predicted top 25% instead of 50%. Even within that
  half, the ranking gets worse (Spearman with units 0.01–0.18, against 0.26–0.28 for the original photos).
- **Cause: old stock in training.** The penalty is learned from about 1,500 old-stock launches with H&M's pre-2018
  pure-white photos (3–5% of training, median 0 units; see E14). They are the only non-grey backgrounds the model
  sees, so it learns "different background = dead stock". Dropped from training, the shifts become −0.8 to +1.3 SD
  (two windows, two seeds). Accuracy on the original photos stays within seed noise (0.259–0.273 vs 0.262–0.279).
  In the full model the same change (`PROBE_DROP_WHITE` in `early_train.py`, off by default) is neutral on H&M:
  0.6186 vs 0.6192 on the 7-window score, pre-launch winners caught 0.255 either way. It costs nothing to switch on
  for multi-brand scoring.
- **Fixes, in order.** (1) Remove photo conventions that are confounded with the outcome from training. (2) Train
  with random background colours (Oct–Nov 2019; test colours unseen in training): together with (1), every style
  stays within ±0.2 SD, its top-25% share is 48–54%, and accuracy is 0.23–0.26 in every style. The cost is about
  −0.015 on the original photos, near seed noise. (3) Rank within each brand or photo style (z-score per department):
  this restores a fair share but not the lost accuracy.
- **For Villoid:** an image model trained on one retailer's photos must be checked like this before it ranks
  products across brands. Run the same check on every new brand's photo style.

**E22, in the full model.** The window is Oct–Nov 2019. A random half of the launches with a photo (2,306 of 4,586)
is re-photographed, as if from a new brand. Training launches keep their own photos. Measured: the "new brand's"
share of each department's predicted top 10%, where the fair value is its share of the true top 10% (46.5%), and how
well the model ranks inside the brand. Code `style_robust.py mixed|mixed_report`, output `style_mixed.txt`, log
`results_newbrand.tsv`.

| Photo change (half the launches) | Share of picks: before launch / day 1 / day 2 (fair 46.5%) | Same, with the fix |
|---|---|---|
| None (control) | 50% / 50% / 46% | 51% / 50% / 47% |
| White, beige or dark background | **1–4% / 1–4% / 2–10%** | 40–54% / 40–51% / 39–50% |
| Colour temperature ±12% (warmer / cooler) | 22–25% / 24–26% / 23–25% | 37–39% / 40% / 36–37% |
| Low resolution (56 px) | 39% / 34% / 36% | 43% / 43% / 41% |
| Tighter or looser crop, mirror | 50–53% / 47–52% / 43–48% | – |

- **As shipped, a brand that shoots on another background is shut out**, even after two days of sales. The photo
  network moves 2.1–3.4 SD and the ridge score 3.9–5.5 SD. Before launch the ranking inside the brand also drops,
  from 0.54 to 0.39–0.45 units captured. A colour-temperature shift costs half the brand's fair share, and a
  low-resolution upload a quarter. Crops and mirroring are harmless.
- **The fix needs two switches.** `PROBE_DROP_WHITE = True` alone (E15c) only brings the brand back to 10–27% of the
  picks, because the trees also learn the 8 PCA dimensions of the old-stock photos. Adding `E10` / `E10_W0` `pca=0`
  keeps the re-photographed brand at 37–54% of picks in every variant, close to the control's 51%. On H&M this
  brand-robust setting is near-neutral: 0.6180 vs 0.6192 on the 7-window score, 5/7 windows down. Pre-launch units
  captured are 0.559 vs 0.566 and winners caught 0.253 vs 0.255. Recommended for any multi-brand catalogue.
- Whole-window units captured moves ±0.03 between these runs. That is mostly the photo network's realisation noise
  (each run retrains it), so the picks share and the inside-brand ranking are the measures to read.

**E24, a cheaper fix: align each new brand to the house.** Same test, three candidate fixes. The bar: every
transformation recovers at least 35% of picks, and H&M's 7-window score stays within noise. Logs in
`style_mixed.txt` and `results_newbrand.tsv`.

| Fix | Share of picks before launch, across all six transformations (fair 46.5%) | H&M 7-window score |
|---|---|---|
| None (as shipped) | 1–39% | 0.6192 |
| **Brand alignment:** shift the brand's photo embeddings so their mean equals the house's launches of the same window | **45–50%** | **unchanged** (house photos aren't touched) |
| Same, brand offset estimated from only 100 of its photos | 42–51% | unchanged |
| Same, from 200 photos all from one index group (Ladieswear), naive / department-matched | 44–50% / 44–48% | unchanged |
| Project out 8 or 16 photo-style directions (learned from training photos on palette backgrounds, warm, cool, low-res) | 44–57%, but **white 9%** | 0.6245 seed 0 (3/7 down), 0.6239 seed 1 (−0.0001): neutral |
| Two switches from E22 (drop old-stock photos + PCA) | 37–54% | 0.6180 (−0.0012) |

- **Brand alignment passes both bars at no cost to H&M.** A multi-brand retailer knows which photos belong to which
  brand, so it can subtract each new brand's mean embedding and add the house mean before scoring. No outcome data
  is needed. Even a skewed sample of 200 photos from one index group is enough, because the style offset is far
  larger than the product-mix difference. It does not undo every distortion inside the brand. Ranking within the
  brand before launch is 0.46–0.55 units captured, against 0.54 for unchanged photos; dark backgrounds and cool tones
  lose most.
- **E25, the brand's descriptions.** The same half keeps its photos but gets rewritten names and descriptions
  (`brand_text.py`, `brand_text.txt`). Short descriptions (6 words) and descriptions without H&M's product-type
  vocabulary are harmless: 50–55% of picks. Colour-and-material-only text, a marketing template ("Meet your new
  favourite in black. Soft cotton…") or no text at all cut the brand to 21–28% before launch and 25–31% after day 1.
  The text score's mean barely moves (−0.0 to +0.3 SD). What the brand loses is spread: with uninformative text,
  few of its launches score high enough to reach the top 10%. **The same fix works:** align the brand's CLIP text
  embeddings to the house mean and match its TF-IDF score to the house's mean and spread (`BRAND_TXT_ALIGN`). The
  brand is back at 38–44% under every rewrite, and the house is untouched. Ranking inside the brand before launch
  improves from 0.46–0.47 to 0.49–0.52 units captured (control 0.56).
- **Projection fails on white.** White is the colour H&M's old-stock photos taught the model to penalise, and that
  is not a photo-style direction. Augmentation was not run in the full model: it would need every training photo
  re-embedded, and alignment already passes.

### What photos are worth in margin, at Villoid's size (E16a–c)

The test runs the current model and the same model with every image feature removed. Removing images means no
photo ridge score, no PCA dimensions and no photo + text network in either the pre-launch or the day 1–3 models;
text, earlier colours, price and season stay. Both run through the E47 season simulation on two data sets: the
Villoid replica (`~/.cache/hm_villoid`: online sales only, 2% of customers, 12,318 scored launches over the 7
windows) and full H&M (23,335). The rules are as on `claude/early-v3-ca58e3` (E47 with E77 Poisson reorders):

- price 1, cost 0.40, outlet 0.20 after week 8;
- each department buys exactly its weeks 2–8 demand: a share f before launch, the rest after 2 days of sales,
  arriving 2 or 4 weeks later;
- **counting rule:** pre-buy split equally, reorder by units sold in 2 days;
- **model rule:** pre-buy by the pre-launch forecast, reorder by a Poisson newsvendor around the day-2 forecast;
- each rule at its own best f. Margins are % of the best possible gross margin, averaged over the 7 windows.

Code `photo_value.py`, logs `photo_value_sim.txt` and `photo_value_groups.txt`.

| Data | Lead time | Counting rule | Model, with photos | Model, no photos | **Photos are worth** | Windows |
|---|---|---|---|---|---|---|
| Villoid replica | 2 weeks | 48.6% (f 90%) | 52.3% (+3.7) | 51.3% (+2.7) | **+0.96 points** | 7/7 |
| Villoid replica | 4 weeks | 48.6% (f 90%) | 52.3% (+3.7) | 51.3% (+2.7) | **+0.94 points** | 7/7 |
| Full H&M | 2 weeks | 58.2% (f 70%) | 63.5% (+5.3) | 62.3% (+4.1) | **+1.23 points** | 7/7 |
| Full H&M | 4 weeks | 57.3% (f 90%) | 63.0% (+5.7) | 61.5% (+4.2) | **+1.48 points** | 7/7 |

- In the ranking, photos add +0.027 units captured before launch on the replica (0.491 vs 0.464) and +0.033 after
  day 1 (0.493 vs 0.460). On full H&M they add +0.062 (0.566 vs 0.504) and +0.044.
- **Where photos help (E16b).** Upper-body garments (tops, knitwear, blouses) carry about half of the photo value on
  both data sets: 54% on the replica and 53% on H&M. They gain +1.3 / +1.6 points of their margin, and after day 1
  their units captured rise +0.054 / +0.059, in 7/7 windows on both. Accessories gain most per unit (+1.4 / +2.3 points) but are
  a small share of volume at Villoid's size. Dresses and other full-body garments gain +0.4 / +1.2 points, swimwear
  +1.3 / +0.5, lower body +0.7 / +1.1. Shoes gain nothing (0.0 on both). Socks and tights lose, but that group has
  only 2 / 18 winners.
- **Where to start, over five seeds (E28,** `photo_value.py places`, `photo_places.txt`, department table in
  `photo_places_departments.csv`). Mean [min, max] over seeds 0–4, retraining LightGBM and the photo network each
  time. The range is model randomness, not sampling error.

  | Product group | Margin value at Villoid's size (points) | Share of the value | Units-captured gain on H&M, before launch / day 1 |
  |---|---|---|---|
  | Upper body (tops, knitwear, blouses) | **+1.35 [+1.26, +1.52]** | **50%** | +0.069 / +0.043 |
  | Swimwear | +1.48 [+1.18, +2.14] | 18% | +0.044 / +0.020 |
  | Full body (dresses, jumpsuits) | +0.60 [+0.37, +0.85] | 11% | +0.081 / +0.058 |
  | Lower body | +0.74 [+0.64, +0.98] | 10% | +0.041 / +0.049 |
  | Underwear | +1.24 [+0.86, +1.51] | 10% | −0.012 / +0.014 |
  | Accessories | +1.04 [+0.76, +1.43] | 1% | +0.106 / +0.099 |
  | Shoes | +0.37 [+0.02, +0.68] | 1% | +0.032 / −0.014 |
  | Nightwear | +0.46 [−0.09, +1.15] | 1% | +0.017 / −0.023 |
  | Socks & tights | −3.20 (22 launches) | – | −0.274 / −0.317 |

  On full H&M, photos help on all five seeds, both before launch and after day 1, in 13 of 53 departments with 150+
  scored launches. The biggest gains are Ladies' dresses (+0.10 to +0.17 units captured before launch), Jersey and
  Light Basic Jersey (+0.16), sport bras (+0.12), jewellery (+0.11) and trousers (+0.10). Four departments don't
  gain on average at either point: Newborn, Jersey Fancy, Young Girl Jersey Fancy and Kids Girl Knitwear.
  **Embed photos first for tops, dresses, swimwear and lingerie. Skip socks, tights and nightwear, and expect
  little from shoes and kids' basics.**
- **New brands at Villoid's size (E16c).** The E13a test was re-run on the replica: hold out an index group and train
  on the others (`transfer_eval.py --data villoid`, `transfer_results_villoid.txt`). Before launch, the model with
  photo + text + price + catalogue attributes and no brand history captures 0.392 of winner units for Ladieswear
  (random 0.295, own history 0.498) and 0.352 for Divided (random 0.270, own history 0.457). That is about 45–50% of
  what the brand's own history earns over random. The transferred full model reaches 0.409 / 0.378, about 55–60%.
  At this scale even the cold-start forecast beats counting day-1 sales (0.344 / 0.311), unlike on full H&M. Menswear
  is too small to measure on the replica: 0–3 departments with 30+ launches per window. At a 15-launch threshold even
  its own history barely beats random (0.262 vs 0.211), and the transferred models do not.

- **Where photos help: launches tied at one sale (E20, `photo_value.py buckets`, `photo_value_buckets.txt`).** On
  the replica after day 1, 81% of launches have sold exactly one unit, and they hold 74% of the winners' units.
  Counting sales cannot separate them. Inside department × early-sales cells, photos lift the top-10% units
  captured from 0.443 to 0.476 (+0.033, 7/7 windows), and within-cell Spearman from 0.246 to 0.281. Among launches
  that sold 2+ the gain is +0.012 (5/7), with Spearman flat. After 2 days: +0.028 for the one-sale launches (72% of
  them), and nothing consistent above that. Full H&M shows the same pattern, stronger: +0.096 (day 1) and +0.130
  (day 2) among one-sale launches, 7/7 each, fading to +0.011 for 3+ sales. No launch has zero early sales here,
  because a launch is first seen through its first sale. A retailer's catalogue will have zero-sale launches, where
  the photo is likely to matter at least as much.

**What photos are worth, in business terms.** At Villoid's size, the photos a retailer already has for every product
raise the season's gross margin by about **1 point of the achievable margin**. With a 60% intake margin that is about
**0.6% of sales**, roughly €55–60k a year per €10M of sales, at no extra cost beyond running the model. That is about a
quarter of everything the forecast earns over buying by counting (+3.7 points). The gain held in every one of the 7
windows and does not shrink with a 4-week reorder lead time. At H&M's full size photos are worth more (+1.2 to +1.5
points, 0.7–0.9% of sales), because larger samples let the model learn which looks sell. Upper-body garments come
first: they hold half of the value. Accessories earn the most per item. Shoes show no gain from photos. These figures
measure the value of the existing photos as forecast inputs. They do not say whether better photos would add more.
Background consistency matters: see E15. They also assume a perfect department-level plan, as in E47, and come from
seed 0 with one realisation of the photo network.

**The inner check, applied after the fact (E33, `inner_check.py`, `inner_check.txt`).** The rule: design pick on
windows 0–3 with a bar that rises with the number of variants tried, 0.004 + 0.001·log₂(n), two seeds both
positive; confirm once on windows 4–6. Applied to a ladder of components on the current code:

| Component | Design gain (bar) | Confirmed gain, windows 4–6 | Kept |
|---|---|---|---|
| Photos as ViT-L/14 ridge + PCA 8 (vs none) | +0.011 (0.008) | **+0.021** (before launch +0.031) | yes |
| Ridge score alone | +0.007 (0.008) | +0.017 (before launch +0.027) | on pre-launch units only |
| PCA 8 on top of the ridge | +0.004 (0.008) | +0.004 | no |
| Photo + text network | +0.010 (0.0075) | **+0.008** (before launch +0.020) | yes |
| Brand-robust switches | −0.005 | −0.006 | no (a robustness setting, not a gain) |

The confirmed sizes are the honest effects: the ridge photo score carries most of the value, PCA adds little, and
the network adds about +0.008. The confirmation windows had been seen when these were first kept, so this is still
optimistic. The network passes here but was not confirmed on the true holdout (below). The rule now stands in
`program.md` for future bets.

**Out of sample (E30–E31, `HOLDOUT.md`).** On the untouched August 2020 holdout (1,195 launches, 4 seeds) nothing
fails and nothing is proven. All photo features vs none: +0.006 on days 1–3 and +0.043 before launch (3/4 seeds).
The photo + text network vs ridge + PCA only: −0.004 [−0.029, +0.024] on days 1–3 and +0.026 before launch. Every
interval includes zero. The pre-launch gain carries over in size; the network's day 1–3 gain does not show.
Unlike the early-winner loop's port of the same network (−0.037 there), it doesn't fail here, so the figures above
stand. Five replica samples with real weekly sales give +0.98 (0.77–1.14) / +1.11 (0.94–1.25) (that loop's E114 on
this model). **The conservative floor:** without the network, photos are still worth **+0.73 points** at Villoid's
size (76% of the full figure) and +0.81 / +0.98 on full H&M. Quote **+0.7 to +1.0 points of the achievable margin,
about 0.45–0.6% of sales.**

### What a best-selling product looks like, in words (E21)

Each launch's stored ViT-L/14 photo embedding was scored against 13 pairs of text prompts, zero-shot. A trait is the
cosine to "a black or dark garment" minus the cosine to "a white or light garment", and so on. The test is the
best-seller rate (department top 10%) across quintiles of each trait within window × department. It covers 23,320
scored launches in the 7 windows, with a base rate of 9.2%. Intervals are a cluster bootstrap over products. The
labels were audited by eye on contact sheets (not published); aggregates only. Code `photo_traits.py`, output
`photo_traits.txt`, log `results_photo_traits.tsv`.

| Trait (within department) | Best-seller rate, lowest → highest fifth | Q5 − Q1 [95% CI] | Windows |
|---|---|---|---|
| **Dark garment** (vs light) | 7.3% → 12.2% | **+5.0 pts [+3.8, +6.2]** | 7/7 |
| **Neutral colour** (black, white, grey, beige vs colourful) | 6.9% → 10.9% | **+3.9 [+2.8, +5.1]** | 6/7 |
| Loose fit (vs fitted) | 7.9% → 9.5% | +1.6 [+0.3, +2.8] | 6/7 |
| **Pale garment** (the "light background" prompt; backgrounds don't vary, so it picks pastels and white) | 11.4% → 6.6% | **−4.8 [−5.9, −3.6]** | 0/7 up |
| **Embellished**: lace, ruffles, sequins (vs minimal) | 11.3% → 7.3% | **−4.0 [−5.4, −2.7]** | 0/7 up |
| **Statement piece / bold print** (the "trendy" prompt) vs classic basic | 9.9% → 7.4% | **−2.5 [−3.7, −1.3]** | 0/7 up |
| Styled outfit (in practice sets and multipacks), sporty, party, bright colour | about 9.5% → 8% | −1.4 to −1.6, top fifth only | 0–2/7 up |
| Printed vs plain; "worn by a model"; "whole garment vs close-up" | flat | −0.6 to −0.8, intervals include 0 | 2–4/7 |

- **What a best-seller looks like at H&M:** a dark or neutral, simple, slightly loose classic. Pale, embellished
  and statement pieces sell less often, within the same department. This agrees with E10o (familiar looks sell)
  and E14 (light garments sell less).
- **What the photo score loads on.** The same traits, in the same direction: embellished −0.20, statement −0.22,
  neutral +0.18, pale −0.16, dark +0.13 (within-department Spearman with the image-only ridge score). Together the 13
  traits explain 16% of the photo score's within-department variance, 9% of the pre-launch forecast's and 3% of the
  outcome's. The photo score reads these traits, but most of what it uses has no simple name.
- "Worn by a model" and "styled outfit" can't be tested here: H&M has no model or lifestyle shots (E14 audit).
- **E27: pixel colour statistics, no CLIP.** These are 16 cheap statistics of the garment pixels, background
  excluded: brightness, contrast, saturation, garment area, dominant colour, colourfulness, and the shares of
  neutral, dark and light pixels, plus the circular hue (`photo_stats.py pixels`, about 4 minutes for 105k photos
  on the CPU). Added to the current model they don't help: −0.0035 on the 7-window score (5/7 windows down). In the
  pre-launch model only, units captured rise +0.007 and +0.002 on two seeds, but winners caught move +0.001 and
  −0.005, so it's not kept. **As a substitute for CLIP** (`photo_value.py pixels`, `photo_pixels.txt`) they recover
  16% of the photos' margin value at Villoid size (+0.16 points vs +0.96) and 12–14% on full H&M. They recover
  44–55% of the replica's units-captured gain and are above no photos in 5–6 of 7 windows. For a small retailer
  without a GPU that's something, but the CLIP features are worth about six times as much.
- **E29: a second encoder, only from what is already on disk.** Two encoders were available without a download:
  OpenCLIP ViT-B/16 (LAION-2B) and an ImageNet ResNet-50. Both catalogues were embedded earlier for E10h/E10i.
  As a second ridge score next to ViT-L/14 they hurt: B/16 −0.0027 (4/7 windows down), ResNet-50 −0.0064 (6/7).
  The photo network was cached, so these comparisons are clean. **Replacing ViT-L/14 with ViT-B/16 throughout**
  scores +0.0043 on seed 0 and −0.0015 on seed 1, against the same seeds of the current model. Pre-launch units
  captured are −0.008 and +0.001. So B/16 is as good within noise, and it is the smaller, cheaper encoder. ViT-L/14
  stays as the default. A retailer short on compute loses little with B/16.
- **E26: the traits are a description, not a forecast.** One ridge score on the 13 traits replaced all photo
  features in the pre-launch and day 1–3 models (`TRAIT_SCORE`, `photo_value.py traits`, `photo_checklist.txt`). It
  recovers almost none of the photos' value: about 0% of the margin gain on the replica and on H&M (−4% to +3%),
  and 0–17% of pre-launch units captured. The one exception is day-1 units on the replica, at 37%. Within
  department the traits explain 4% of the variation in sales. A buyer's checklist ("dark, neutral: +x; embellished:
  −y") would describe what sells, but it can't replace reading the photo.

### Visual neighbours as an explanation (E23)

For each test launch, the 5–50 most similar earlier launches by photo. Same department, other products only, and only
launches whose weeks 2–8 had ended before the window. The neighbour score is their mean department-relative log sales,
plain or weighted by similarity. Compared standalone with the two photo probes trained on the same earlier launches:
7 windows, 23,335 scored launches (`visual_neighbours.py eval`, `visual_neighbours.txt`, `results_neighbours.tsv`).

| Photo score, on its own | Within-department Spearman | Units captured | Windows ahead of the network |
|---|---|---|---|
| Neighbours, k = 20, similarity-weighted | 0.241 | 0.470 | 2/7 |
| Ridge probe | 0.234 | 0.462 | 2/7 |
| Photo network (image only, department code) | **0.296** | **0.504** | – |
| Network + neighbours (rank average) | **0.310** | **0.530** | 5/7 |

- Neighbours rank about as well as the ridge and below the network, but they add to the network when blended
  (+0.026 units captured, 5/7). Inside the full model, which also has the earlier colours, the text and the price,
  the same neighbours as features added nothing (E11a: pre-launch units −0.002 to −0.006, day 1–3 +0.0007).
- **Use them to explain, not to forecast.** `neighbours_example.md` shows the buyer-facing format: "looks like these
  five past launches, which sold a median of 892 units (department median 342)", with the five past products, their
  launch month, units and photo similarity, one colour per product. A spread of hits and misses among the neighbours
  flags an uncertain look.

### Shipping it: one frozen command for Villoid (E34, `SHIP.md`, `ship.py`)

`ship.py score` freezes the simplest configuration that held up. It is the a30e8be models with photos as the
ViT-L/14 ridge score + 8 PCA dimensions and no photo + text network (`--network` turns it on). Every brand other than
the house is aligned to the house's photo mean (E24) and text-score spread (E25). It takes the sales history, a table
of new launches with descriptions, planned prices and optional brands, and a folder of photos. It returns pre-launch
and day 1–3 scores and writes the weekly checks next to them.

- **It is the harness, exactly.** `ship.py` builds its own leak-proof split from the launch table. On H&M window 6 its
  forecasts score what the harness scores for the same configuration to the last digit (0.598534; pre-launch 0.511213).
- **End to end on held-out launches.** The Villoid-size replica's 885 launches of 1–18 August 2020 (the untouched
  holdout) ran from the JPEGs:
  - **Embedding:** the photos re-embed to cosine ≥ 0.9991 with the stored rows.
  - **Pre-launch path:** the pre-launch scores computed before any sale, from planned prices, equal the ones computed
    with the sales visible.
  - **Cost:** the weekly command takes 40 s (78 s with 885 new photos), and no step uses more than 2.3 GB.
  - **Scores:** with 480 scored launches, the photo gain on this one window is noise-level (+0.021 on days 1–3,
    −0.011 before launch).
- **The weekly checks catch a shut-out brand.** A test brand shot on white gets its fair 3.8% of the picks when
  aligned. Unaligned it gets 0.0% before launch, and the checks raise three flags: photo-score drift −1.62 SD and two
  shut-outs.
- **What the shipped default is worth.** Over five independent Villoid-size replica samples, photos without the
  network are worth **+0.80 points of the achievable margin [+0.63, +0.93]** with a 2-week reorder lead, and +0.84
  [+0.72, +0.95] with a 4-week lead. They lead in 5–7 of the 7 windows per sample. That is about 0.4–0.55% of sales.
  The network would add about +0.15 points in-sample (sample 0: +0.96).
- **Brand alignment holds without the network.** A synthetically re-photographed half of a window keeps 42.6–53.0% of
  the department picks (fair 46.5%) under every photo change tested. Unaligned, white, beige or dark backgrounds get
  0.4–12.6% and warmer or cooler light 10–21%. This is the full-size version of the 50-launch brand test.
- **Where the default's photos pay (E35, `photo_value.py deptselect`, `photo_value_depts.txt`).**
  - **Product groups:** upper-body garments hold 59% of the margin value (+1.16 points [+0.89, +1.51]), swimwear
    13% (+0.81) and full body 13% (+0.53). Shoes (+0.29), underwear (+0.38) and lower body (+0.40) gain less.
  - **Embedding only some departments:** ranked by their photo gain on the design windows 0–3, then confirmed on
    windows 4–6. The top 10 departments (19% of launches) keep 40% of the margin value; the top 20 (43%) keep 53%; the
    top 40 (64%) keep 65%. All photos give +0.61 points on those windows. The value is spread across departments, so
    ranking them barely beats embedding in proportion.
  - **For a small retailer:** start with upper-body garments if photos are scarce, about 44% of launches for about
    60% of the value. Embedding costs under a minute a week at this size, so there's no compute reason to stop there.

### How to run it

```bash
.venv/bin/python autoresearch/early/predict_winners.py --start 2019-10-01 --w 0 2
.venv/bin/python autoresearch/early/predict_winners.py --start 2020-04-01 --w 0 2
.venv/bin/python autoresearch/early/gallery_build.py autoresearch/early/predictions/winners_2019-10-01_2019-12-01_W0.csv autoresearch/early/predictions/winners_2019-10-01_2019-12-01_W2.csv gallery_tables.md 4 8
```

**The headline 7-window numbers** (score = units captured averaged over W = 1–3; pre-launch units captured / winners
caught) come from `eval_v2.py`, which runs `early_train.py` once per rolling window in a subprocess, resumably:

```bash
.venv/bin/python autoresearch/early/eval_v2.py full --no-log
```

That gives the current model: 0.6192, pre-launch 0.566 / 0.255, with the cached photo network. The E10 gain compares
two older commits. Run the same command inside a detached worktree of each (`git worktree add --detach <dir>
c6493d5`, likewise `d53a95a`) with the main checkout's `.venv` python: 0.5949 (pre-launch 0.436) and 0.6133 (0.4935),
exactly. `--log img --vs a30e8be --desc "..." --status keep|discard` logs a variant to `results_img.tsv` instead and
prints the per-window change. `REPRO.md` has the full reproduction from a fresh copy (E17).

- `predict_winners.py` splits the log at the window exactly as the evaluation does (it trains on launches whose
  outcome was complete before the window opens and uses no transactions after its start, except each new article's
  own first W days), trains the current model (`early_train.py` at a30e8be: E10n + the E10s/E10u pre-launch model), and writes
  `predictions/winners_<window>_W<w>.csv`. That's one row per new article, ranked within its department: predicted and
  actual weeks 2–8 units, predicted and true rank, `is_winner`, and the photo path. About a minute per window.
- Needs `~/.cache/hm/` with the Kaggle parquet files, `clip_vitl14.parquet` (`clip_embed.py image --model clip_l14`,
  run until it reports all chunks done, then `clip_embed.py finish --model clip_l14`; about 55 minutes on the Mac GPU)
  and `clip_text_vitb32.parquet` (`clip_embed.py text`, about 3 minutes).
- New or re-shot photos and new descriptions: `clip_embed.py new --model clip_l14` and `clip_embed.py newtext`
  (incremental, atomic, with a drift check; `--ids` to refresh given articles). See `HANDOFF.md`.
- The photo + text network's output is cached per window in `autoresearch/early/.mlp_cache/`. Delete that folder to
  retrain it; GPU training gives slightly different numbers each time (see the E10n section).
- With the cache it reproduces the logged 7-window results: Oct–Nov 2019, W=0 units captured 0.513, W=2 0.586.
  Apr–May 2020: 0.601 / 0.627.
- `gallery_build.py` builds the GALLERY.md tables and copies the shown photos into `gallery/`.
- `buying_sim.py` reads every `predictions/winners_*_W0.csv` / `_W2.csv` pair (run `predict_winners.py --w 0 2` for all
  7 windows: starts 2019-06-01, -08-01, -10-01, -12-01, 2020-02-01, -04-01, -06-01) and prints the policy table.
  `--initial 0.5` changes the pre-launch share of the buy.
- `where_it_works.py` reads the same CSV pairs and prints winners caught by index group and garment group.
- `transfer_eval.py run --group Ladieswear [--modes full imgtext imgattr full_h3 full_h6] [--save-preds]` holds out an
  index group (one subprocess per window and model, cached and resumable), `report` prints the cold-start table and
  `buy` the held-out buying simulation.
- `content_analysis.py build` (one pass over the transactions, about a minute), then `photo`, `desc`, `misses` and
  `sheet --col <label> --out <file.jpg>` for the E14 content analysis below. Needs `photo_stats.py prompts|pixels|finish`
  first (zero-shot photo labels and pixel stats in `~/.cache/hm/`).
- `photo_value.py dump --data villoid` and `dump --data hm` (current model and the no-image variant on the 7
  windows, one subprocess each, about 20 s to 1 min per run, resumable), then `sim` (E16a) and `groups` (E16b).
  The replica folder `~/.cache/hm_villoid` is built by `make_villoid_replica.py ~/.cache/hm_villoid 2` on
  `claude/early-v3-ca58e3` (online sales only, 2% of customers by a fixed hash of the customer id).
  `transfer_eval.py run --data villoid --group Ladieswear` (and Divided, Menswear), then `report --data villoid` and
  `small --data villoid --min-dept 15` (E16c; the in-brand reference comes from the photo_value dumps).
- `style_robust.py embed --window 2019-10-01` (7 restyled versions of the window's photos, about 20 minutes on the
  GPU, resumable), `embed_aug --window 2019-10-01` (training photos on palette backgrounds, about 20 minutes), then
  `report --window 2019-10-01` for the E15 table. Needs `content_analysis.py build` first.

## What a content team can act on (E14)

The pre-launch model has plateaued, so E14 asked a different question: which photo and description choices go with
better sales? The data is 48,179 launches from Mar 2019 to Jul 2020 and units sold in weeks 2–8. Comparisons are
within product type × price band × launch quarter, plus department and product-code age, and also between colours
of the same product. Everything is correlational. The one-page hand-off is `PHOTO_GUIDE.md`.

- **Photo style cannot be tested on H&M data.** Every product is one packshot on light grey with no model and no
  scene. Text-prompted ViT-L-14 labels for on-model, hanger, close-up, styled, back view and packaging were audited
  on contact sheets (`sheets/`): they pick up product category (accessories, strappy lingerie, outfit sets, graphic
  prints), not photo style. Raw, they would have shown "hanger shots −8%" and "full-body model shots −15%". This fits
  the E11b result, where the same labels added nothing to the model.
- **Old photo conventions flag stale stock.** Pure-white backgrounds are H&M's pre-2018 convention. Articles with
  them that "launch" in the data are old stock first seen late (median 0 units vs 34). They are dropped from E14.
  They remain in the model's training and test data; removing them there has not been tried.
- **Light colours sell less: −16% [−18, −14]** within type × price × season, and −8% [−14, −1] against darker colours
  of the same product. They are also over-represented among the pre-launch model's top-ranked flops (risk ratio 1.15).
  But the model ranks light garments as accurately as dark ones (within-department Spearman 0.355 vs 0.339), so this
  is colour demand, not photos that are hard to read.
- **Framing** (garment size in the frame): no association between colours of the same product (+4% [−1, +10]).
- **Descriptions** (median 23 words of spec text): −2.8% per +10 words [−4.3, −1.2], probably because complex designs
  get longer texts. Material and fit words show no association. Sustainability wording: −3.5% [−8.9, +1.8], no lift.
  2+ fit words are slightly under-represented among the model's flops (risk ratio 0.91 [0.85, 0.97]). A screen of 286
  words finds 80 linked to sales, but they name design features (lapels, belts, ties up; layered, decorated, beads
  down): that is merchandising, not copy.
- **For Villoid:** a content team learns little from a single-convention catalogue. The useful steps are to log the
  photo style of every article, compare like with like, audit automatic labels by eye, and run split tests for
  on-model vs flat lay, measuring conversion per product view.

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
- **The product photo, read by a supervised model:** first a ridge score + 8 summary dimensions (+0.018 on the 7-window
  score, 4 seeds), then a small network on photo + text with a department code (+0.009 more over 4 seeds, and about
  +0.07 units captured before launch). Unsupervised uses of the same pictures (nearest analogs, trend centroids,
  novelty) never helped.
- **A pre-launch model that uses everything a buyer knows before launch:** earlier colours' sales, the seasonal
  pattern and the launch price (normalised per sales channel, because the raw launch-day price leaked the online
  share of launch-day sales).
- **What did not help:** buyer profiles, buyer "taste" and trendsetter scores, analog (nearest-past-launch)
  features, text embeddings beyond the supervised text score, colour trends, geographic spread, launch-drop size,
  un-censored labels, ranking objectives (LambdaRank) and most tuning. A department offset and a sold-out share of
  earlier colours looked useful in one window but not over 7, so they were removed. See `agenda.md`.

## Caveats

- **Stock-outs are invisible.** A product that sold out on day 10 looks like a weak seller, so the target is censored
  demand. We tried proxies ("a strong week, then 7 days of zero sales"); they helped a little, and only as a feature
  of earlier colours. In practice this biases the scores against true winners that were under-bought.
- **No sizes and no returns.** A winner by gross units may be a returns problem.
- **H&M only; mostly seed 0.** The first image gain is checked on 4 seeds and the photo + text network on 5 runs; the
  other results are seed 0. Intervals are per window; the model–naive gap is consistent in direction, but the
  per-window intervals overlap.
- **GPU training is not bit-reproducible.** The photo + text network gives slightly different outputs run to run, and
  the trees amplify that (±0.003 on the 7-window score). Its gain is therefore reported as a mean over runs, and the
  published predictions use one cached run.

## What a real retailer would need

Views, add-to-cart and conversion per impression in the first hours, which is far richer than 1–3 purchases. Stock
and sell-through per size, to un-censor demand. Returns. Promotion and marketing exposure, and store distribution
(how many doors carry the item). With those, the early signal is much stronger than what purchases alone can show.

## Honest judgment

With purchases alone, 1–3 days of sales are worth something, but not a lot. A simple sort by early units catches
17–24% of a department's winners, against 10% at random. A model on the same data plus product attributes, sibling
history and text catches 24–31%: about **+6–7 points over the naive rule, consistently across seasons**, and roughly
equal to waiting a week. That is enough to prioritise reorders or reallocate stock within a department.

The product photo and description change the before-launch picture most. With them, plus the earlier colours' sales
and the launch price, the model catches 26% of winners before a single sale, as many as two days of sales catch with
the naive sort, and 27–32% after 1–3 days. In the buying simulation that is worth about 3–5 points of demand served
over equal or early-sales allocation. Still not enough to bet buys on blindly: it favours safe, familiar looks and
is weakest on bold, novel ones. The bigger gains will come from adding the missing data above (views, stock, sizes) and
more photos per style, not from more modelling of purchases.

In money, the photos a retailer already has are worth about 1 point of the achievable gross margin at Villoid's
size (0.6% of sales; 7/7 windows), a quarter of the forecast's whole gain. Half of that value is in upper-body
garments. The shipped default, without the photo + text network, is worth +0.80 points [+0.63, +0.93] over five
replica samples (E34). That is the figure to plan with.

For a content team, H&M's data has little to say. Its photos all follow one convention, so photo style cannot be
tested, and no description choice goes with clearly higher sales. Learning that needs deliberate variation (split
tests) and conversion data.
