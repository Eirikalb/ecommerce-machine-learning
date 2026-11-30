# Early-winner agenda (v2): larger bets, 7-window metric

Score = mean department-level units_captured over W=1..3, averaged over the 7 rolling windows (eval_v2.py full).
Baseline a92fe56: **0.592320** (screen 0.572592). Merge rule: full score +0.004 and no fall in more than 2 of 7 windows.

## E1. Analog forecasting (branch bet/E1): not merged
- The 20 nearest finished launches in the same department, on the early curve, price and product type: 0.5901
  (-0.0022, worse in 4/7). Helped Apr-Aug 2020, hurt Feb-Apr 2020.
- v2, with outcomes relative to the department mean and k=50: 0.5833 (-0.009).
- Lesson: analogs in the same feature space the trees already use add noise, not information. kNN only pays if the
  neighbour space carries something new, so E2 tries a text space instead.

## E2. Text embeddings (branch bet/E2): not merged
- TF-IDF -> truncated SVD of prod_name + detail_desc, as features next to the existing text-ridge score:
  16 dims 0.5964 (+0.0041, but falls in 3/7 windows), 8 dims 0.5940 (+0.0017), 32 dims 0.5902 (-0.002).
- E2b: text analogs (30 nearest same-department descriptions in SVD space, point-in-time): 0.5852 (-0.007).
- Lesson: the supervised text ridge (already in a92fe56) captures most of the text signal; the raw embedding adds
  noise-level gains that are not stable across windows. Analog/kNN target features hurt again: early training rows
  have few finished analogs, so the feature means something different in train and test.

## E3. Trendsetter customers (branch bet/E3): not merged
- A point-in-time customer hit rate (the share of their first-3-day purchases that became department winners, using
  only finished outcomes). Trendsetter count, share and mean shrunk rate among an article's early buyers: 0.5892
  (-0.003). Scored per customer x department: 0.5865 (-0.006).
- Lesson: customer-level signals have now failed 4 ways (buyer quality, taste, trendsetters, per-department taste).
  With a median of 1-3 early buyers per article, a buyer profile is mostly noise; customer purchases are not
  repeatable enough to show taste.

## E4. Censoring and sell-out (branch bet/E4): not merged
- The base already holds the useful part: the earlier colours' sold-out share, kept under the borderline rule.
- E4a, un-censoring the training label of 340 stock-out-like train articles (0.5 x 49 x best 7-day rate):
  0.5917 (-0.0006).
- E4b, channel split (online/store units, online share vs department), per-day early units, and a stopped-selling
  flag: 0.5908 (-0.0015).
- Lesson: the data barely shows stock-outs (0.8% of train articles look sold out under our proxy), and the test
  target is censored the same way, so un-censoring train labels doesn't help a censored score. Real stock data is
  needed.

## E5. Within-department ranking (branch bet/E5): not merged
- LambdaRank grouped by department x 91-day launch bucket, graded labels (top 10% / 25% / 50%): alone 0.5731
  (-0.019); rank-average blend 0.3 ranker + 0.7 Tweedie regression: 0.5847 (-0.008).
- Lesson: the metric is units-weighted (missing a 3,000-unit winner costs far more than a 400-unit one), so the
  magnitude a regression on raw units keeps matters more than getting the order exactly right. A ranking loss over
  graded bins throws that magnitude away.

## E6. Near-misses on the 7-window metric (branch bet/E6): merged as simplifications
- Price premium x earlier-colour sales, plus price vs earlier colours: 0.5905 (-0.0018), not kept.
- Ablations (both near-misses were already in the base): removing the department offset 0.5938 (+0.0014); also
  removing the earlier-colour sold-out share 0.5949 (+0.0025 total). Both are merged as simplifications (c6493d5).
  Removing the product-group standing feature costs -0.0034, so it stays.
- Lesson: the single-window "borderline keeps" were noise; over 7 windows they are slightly negative. The 7-window
  score is the first metric here that can tell features apart reliably.

## Summary
Best full score **0.594853** (c6493d5), vs 0.592320 at the start of the agenda, with less code. None of the 6 bets
cleared +0.004. Updated rolling numbers (seed 0, 7 windows): winners caught W=1/2/3 0.24/0.29/0.31 vs naive
0.17/0.22/0.24; units captured 0.55/0.60/0.63 vs naive 0.49/0.54/0.56.

## E10. Product images (branch claude/images-nov27-a4fde0, results_img.tsv)
First genuinely new information source: the Kaggle product photos (one per article), embedded once with OpenCLIP
ViT-B-32 / laion2b (`clip_embed.py`; padded to a white square so the whole garment is kept; ~/.cache/hm/clip_vitb32.parquet
and clip_text_vitb32.parquet). All image features are pre-launch information. Pools for analogs and trends are
point-in-time: train articles of the same department whose 7-week outcome finished before the query's cutoff (own
launch day for train, test start for test), other colours of the same product_code excluded by default (the sibling
features already cover them). Base 91b2714 = c6493d5 model re-run, 0.594853, W=0 winners caught 0.158.
Plan:
- E10a pre-launch value: PCA 8/16/32 dims and a supervised OOF image ridge score (like text_score) in the W=0 model,
  against the attributes-only W=0 (0.158) and the attributes + TF-IDF text W=0.
- E10b visual analogs: the k nearest finished same-department launches in image space: mean / q90 / similarity-weighted
  outcome relative to the point-in-time pool mean, mean similarity (novelty), pool size.
- E10c visual trend: similarity to the centroid of the department's recent winners (top 10% of launches that finished in
  the last 91 days) minus similarity to its recent losers (bottom 50%), weekly point-in-time cutoffs.
- E10d best of a-c in the W=1-3 model; CLIP text, and image + text.
Results:
- E10d0 control, TF-IDF text_score added to the W=0 model: W=0 winners caught 0.158 -> 0.194, units 0.436 -> 0.477.
  The "pre-launch 0.16" in REPORT.md never had text; the fair pre-launch reference is 0.194.
- E10d1 CLIP text ridge score in W>=1 and W=0: 0.5951 (+0.0003, falls 3/7); W=0 0.192 (vs 0.194). Not kept: like E2,
  the TF-IDF ridge already holds the text signal.
- E10a1 OOF image ridge score (512-d CLIP -> log target minus department mean, alpha 10, 5 random folds, as text_score):
  **0.6061 (+0.0112, falls 1/7). KEEP** (a045482). First bet of the agenda over the +0.004 bar.
  Variants: product_code-grouped folds 0.6075 (+0.0014 vs a045482, 3/7 falls, style -0.006), alpha 3 0.6052, alpha 30
  0.6047: noise, kept alpha 10 and random folds.
- E10a5 PCA image dims on top of the score: 16 dims 0.6108 (+0.0047, 2/7), **8 dims 0.6133 (+0.0072, 1/7) KEEP**
  (fe95341), 32 dims 0.6129 (+0.0068, 1/7). At W=0, PCA instead of the score: 0.204 / 0.204 / 0.203 (score: 0.207).
- E10b visual analogs on fe95341: k=20 0.6129 (-0.0004, 4/7 falls), k=50 0.6121 (-0.0012, 4/7). Not kept.
- E10c visual trend on fe95341: 91-day pool 0.6090 (-0.0043, 5/7), 182-day pool 0.6095 (-0.0038, 4/7). Not kept. At W=0
  it adds +0.006 / +0.008 winners caught, but per window it falls in 2/7: unproven.
- E10d image + CLIP text: separate ridges 0.6090 (-0.0043, 5/7); one ridge on [image, text] 0.6107 (-0.0026, 4/7).
- Final d53a95a (= fe95341 W>=1 model; W=0 = attrs + TF-IDF text + image score + PCA 8): **0.613276**, vs 0.594853 for
  c6493d5: **+0.0184, better in 7/7 windows** (+0.005..+0.039), style_uc 0.7462 -> 0.7555 (6/7).
- W=0 (pre-launch) winners caught, 7-window mean: attrs 0.158; attrs + images 0.191 (up 7/7); attrs + text 0.194;
  attrs + text + images 0.211 (up 5/7 over attrs + text). Units captured 0.436 / 0.498 / 0.477 / 0.493.
- Where the gain comes from (7 windows, base vs final, `diag_newstyle.py HERE <train file> LO HI`, run on copies of early_train.py with E10 off and on): 72% of winners are
  new styles (no earlier colour launched). W=1 winners caught: new styles 0.262 -> 0.275 (+0.014, 5/7), repeat colours
  0.257 -> 0.283 (+0.026). W=0: new styles 0.179 -> 0.212 (+0.033, 4/7; includes the text), repeat colours 0.165 ->
  0.278 (+0.113, 7/7): the image recognises an earlier colour's look and its outcome, which the W=0 model otherwise lacks.
Lessons:
- Images are the first source to break the purchases-only plateau: +0.018 on the 7-window score, better in every window,
  and the gain is largest at W=1 (+0.031 units captured), where purchase information is thinnest. It shrinks as sales
  accumulate (W=3 +0.007 units), so the image mostly substitutes for early sales, not adds to them.
- The supervised form wins again (as with text in E2): one ridge from the embedding to the department-relative outcome,
  plus a few PCA dims for the trees to split on. Unsupervised analogs and trend centroids in the same space fail, as
  analogs did in E1, E2b and E3. The ridge learns "what a winning look is" from all of train; kNN outcome means are
  noisier and mean something different early in train than in test.
- CLIP text adds nothing over TF-IDF, alone or with the image. What the photo carries (cut, print, styling) is what the
  description and attributes do not.
- For brand-new styles the gain is real but modest (+0.01 winners caught at W=1). A real retailer with several photos
  per style, and a stronger or fashion-tuned image model, could test whether that grows.

### E10 follow-on (2026-11-28)
- Robustness (`diag_preds.py` + `diag_e10.py`, paired within-department bootstrap, 200 resamples): score gain +0.0184
  [+0.0070, +0.0288] over 7 windows, 0/200 resamples <= 0; per window 6/7 intervals include 0. Pre-COVID +0.012
  [-0.001, +0.023], COVID +0.027 [+0.007, +0.045]. Seed 1: +0.0139 (2 tiny falls); the seed-0 base was a little low.
- Image-only W=0 (image score + PCA 8, no attributes) 0.143 winners caught vs attributes-only 0.160: weaker alone,
  additive together (+0.033, 7/7).
- E10e (prompted 2020-trend features) was never run, so there is nothing to remove. Instead, the E10h leakage check:
  ImageNet-1k ResNet-50 (`clip_embed.py --model resnet50`, 2048 -> PCA 512, ~/.cache/hm/resnet50_in1k.parquet) in the
  same recipe: 0.6093 (+0.0144 vs base, 1/7 falls) vs CLIP 0.6133. ~80% of the gain survives without post-2018
  pretraining data. W=0: ResNet 0.195 vs CLIP 0.211 (attrs + text 0.194): the pre-launch CLIP edge is unproven.
- E10f style-wave pooling (colours of the same product_code launched within 7 days, those launched on or before the
  article): wave units / colours / own share / units per colour 0.6150 (+0.0017 vs d53a95a, 3/7 falls) but style_uc
  +0.0060 (1/7 falls), style_wc +0.0041 (1/7). + wave mean/max image score: 0.6134 (+0.0001), style -0.0007. Not
  merged under the article-level rule; the better choice if the decision is per style.
- E10g error analysis (day 1, units captured): gains in fashion-led garment groups (trousers +0.09, knitwear +0.08,
  ladies' dresses +0.05, fancy jersey +0.04), none in basics/shoes/outdoor. New styles (72% of winners) +0.019 units
  / +0.018 winners caught; repeat colours +0.057 / +0.025. Before launch, repeat colours +0.141 units.
- Lesson: images are worth most where the look sells the garment and the purchase signal is thinnest (day 1, COVID
  months, fashion items). They are least useful for basics, where demand is about price and size, not appearance.
- Bug found and fixed (7deb9c6): a comment swallowed the `if img_on` guard on the image load. It only loaded the file
  needlessly; no logged result changed.

- E10h2 CLIP score + a second ridge score on ResNet-50 features: 0.6087 (-0.0046 vs d53a95a, 5/7 falls). Redundant.
- E10i stronger CLIP, ViT-B-16 laion2b (`--model clip_b16`, ~125 img/s, 14 min; ~/.cache/hm/clip_vitb16.parquet):
  0.6129 (-0.0004, 3/7 falls); W=0 0.2125 / units 0.510 (vs 0.2113 / 0.494). A bigger generic model does not help.
- E10j one image ridge per index group: 0.6107 (-0.0026, 5/7 falls).
- Lesson: the image signal is saturated at "one ridge score + 8 PCA dims from one photo". Model size, a second model,
  per-group fits and every unsupervised form fail. More information per style (several photos, on-model shots, video),
  not a better encoder, is what could move it next.

- Seeds 2 and 3 (`eval_v2.py full --seed N --no-log`, base = E10 dicts emptied, rows in results_img.tsv with status
  `seed`): seed 2 0.5965 -> 0.6159 (+0.0194, 7/7), seed 3 0.5895 -> 0.6087 (+0.0191, 7/7). Over seeds 0-3 the gain is
  +0.018 on average, up in 26/28 window x seed pairs; COVID windows +0.025, pre-COVID +0.012..0.015 on each seed.
  With that, the E10 follow-on list (robustness, E10f, E10g, CLIP text tower) is complete.
- C2, best image model + best early-loop feature. The early-v3 loop (claude/early-v3-ca58e3) kept only E7c (32857a7,
  launch-wave two-level features, +0.0042 there); its Poisson-Gamma shrinkage (E8) was rejected (-0.002/-0.004), and
  the C1 combo (E7d + weather) was a near-miss. E7c ported onto d53a95a (`E7` switch; the style model also sees the
  image features): 0.6153 (+0.0020, falls 4/7), style_uc 0.7619 (+0.0064). Not merged. Same pattern as E10f: wave
  pooling helps the style-level metric (+0.006 both times) but not the article-level score once images are in; half
  of E7c's gain without images is already covered by the image score (it recognises the style).
- E10k, a second image ridge on what day-1 sales leave unexplained (log outcome - log1p(day-1 units), dept-relative),
  W>=1 models only: 0.6109 (-0.0024, falls 4/7). Not kept: the trees already combine img_score with early units.
- Closing note for the image bet: 11 variants since d53a95a (encoders, second models, per-group, analogs, trends, CLIP
  text, wave pooling x2, E7c, residual score) and none clears the merge rule. d53a95a stays the image model:
  +0.018 over 4 seeds, 26/28 window x seed pairs up.

### E10 round 3 (2026-11-28 afternoon): stronger encoder, trained probe, fusion, novelty
- E10l ViT-L-14 laion2b_s32b_b82k (`clip_embed.py image --model clip_l14`, vision tower only in fp16, built from the
  config and filled from the memory-mapped .bin, peak RSS 1.4-2.5 GB + 1.7 GB MPS, ~30 img/s, 9 resumable runs ~55 min;
  `~/.cache/hm/clip_vitl14.parquet`, e0..e767) in the d53a95a recipe: 0.6127 (-0.0006, 3/7 falls). Discard. Probe
  (`probe_embed.py`: fit on a window's train, score the feature alone on its test): L-14 ridge correlates better with
  the dept-relative outcome (0.277 vs 0.244, 7/7) but its own top-10% pick is not better (uc 0.462 vs 0.472).
- E10m trained probe: MLP (PyTorch, MPS; embedding standardised + 16-d learned department embedding -> 256 -> 128 -> 1,
  GELU, dropout 0.3, AdamW 1e-3 / wd 1e-4, early stopping on 10% of the fit set, bag of 3) on the dept-relative log
  outcome, OOF on the 5 random folds like img_score, as feature img_mlp (W>=1 and W=0). Probe alone (uc / wc): B-32
  ridge .472/.179, B-32 MLP .507/.212, L-14 MLP .515/.214. In the model (L-14, on top of ridge + PCA 8): 0.6133 (+0.0000,
  falls 4/7) but W=0 winners caught 0.229 vs 0.211. Discard on the score.
- E10n image + text fusion in the MLP ([L-14 image, CLIP B-32 text], 1280 inputs): probe .540/.241, the best probe. In
  the model **0.6178 (+0.0045 vs d53a95a, falls 2/7), style +0.0148, W=0 wc 0.238 / uc 0.536 (vs 0.211 / 0.494). KEEP
  (709f76a).** Earlier the linear forms of fusion failed (E10d: one ridge on [image, text] -0.0026); the MLP with the
  department embedding is what makes text and image add up.
- Reproducibility: MPS training leaves low-bit differences between runs that LightGBM amplifies (same window, W=1 units
  0.572 vs 0.560). Torch on CPU segfaults next to LightGBM (two OpenMP runtimes) and is too slow anyway. So the probe is
  now cached on disk per (window, config) in `.mlp_cache/`, and variants on top of it compare cleanly. Realisations of
  E10n vs d53a95a: seed 0 +0.0045 / +0.0025 / +0.0059 (5a1a460, the cached reference, 0.619224), seed 1 +0.0087 /
  +0.0108 (vs d53a95a seed 1 = 0.6131). Mean **+0.0065**, always 2/7 falls, the same two windows (Oct-Nov 2019 and
  Feb-Mar 2020, the lockdown launches).
- Memory: the embedding loader now reads arrow straight into float16 (no pandas copies); the first novelty run hit
  the 3 GB watchdog (3.17 GB), after the fix peaks are 1.1-2.3 GB.
- E10o visual novelty (`diag_novelty.py`, window 2020-06; output in novelty_w6.txt): nov_max = highest cosine
  similarity of the L-14 photo to the same department's launches of the past 365 days (other colours of the product
  excluded). **Novelty is bad, in every season.** Spearman of similarity with the dept-relative outcome: train +0.14,
  test +0.16; by season +0.12..+0.16, by month +0.08 (Oct) .. +0.24 (Dec), never negative. Winner rate by within-
  department novelty quintile, most familiar -> most novel: train 12.0% / 11.3 / 9.9 / 8.8 / 6.6%, test 7.0% .. 2.4%.
  Beyond the image score it is still +0.03 (train) / +0.10 (test). As features (max / top-5 / 28-day / last-year
  similarity, pool size) on 5a1a460: 0.6207 (+0.0015, falls 2/7), style +0.009. Discard. In the W=0 model only:
  W=0 wc seed 0 0.247 vs 0.238, seed 1 0.242 vs 0.243 on the same cached probe. Not robust; discard.
- Lesson: the encoder was never the bottleneck (B-16, L-14 no better); the head was. A small nonlinear probe with a
  department embedding turns the same embeddings into a better feature than one global ridge, and only that head
  lets image and text add up. Its gain is mostly before launch and on day 1, as with the first image result.
- E10p MLP OOF folds grouped by product_code: 0.6133 (-0.0059 vs 5a1a460, falls 5/7), W0 wc 0.221. Discard; random
  folds stay (a test article's earlier colours are in train, so recognising siblings is legitimate signal).
- E10q bag of 5 MLPs: 0.6154 (-0.0039 vs 5a1a460, +0.0021 vs d53a95a). Within the realisation spread; discard.
- E10n robustness (`diag_preds.py` with a scratchpad copy of early_train.py set to the d53a95a config as base,
  `diag_e10.py --log-file e10n_bootstrap.txt`): before launch +0.042 units [+0.019, +0.066], +0.026 winners caught
  [+0.009, +0.046], 0/200 resamples <= 0, 6/7 windows; days 1-3 +0.006 [-0.014, +0.018]. Day 1: new styles +0.029 units,
  repeat colours -0.025; ladies' dresses wc 0.275 -> 0.374; knitwear and swimwear -0.05.
- Showables refreshed on E10n (predict_winners for 7 windows, buying_sim, GALLERY.md rewritten, REPORT "Second step").
  predict_winners now ranks on the raw prediction (rounding to 0.1 made ties; Jun-Jul 2020 W=2 0.624 vs logged 0.621).
- **E10s2 KEEP (pre-launch model, 52c8949)**: the W=0 model gets SIB (earlier colours' first-28-day units, point in
  time) + SEAS (seasonal department prior), Tweedie 1.3 + bag of 3 like the W>=1 models. W0 uc 0.5527 vs 0.5359 (6/7
  up), wc 0.2444 vs 0.2382; seed 1 (same cached probe) uc 0.5547 vs 0.5303 (6/7), wc 0.2533 vs 0.2431. Score unchanged.
  SIB + SEAS alone, L2: uc 0.5471 (5/7), wc 0.2397 (E10s1, superseded). Buying sim: proportional policy serves 71.1%
  (vs 70.8% on E10n, 70.3% on d53a95a), 7/7 windows over the naive proportional rule.
- E10u launch price in the W=0 model. Raw day-0 mean price vs dept (34b539f): W0 uc 0.5747 / wc 0.2664 (+0.022 /
  +0.022) but it LEAKS (`diag_price0.py`, price0_check.txt): online and store prices differ, so the day-0 mean price
  encodes the day-0 online share (Spearman +0.14), which predicts the outcome (-0.20); beyond the article's own list
  price on days 1-13 it still correlates -0.028 with the outcome. Discard.
  **E10u2 KEEP (a30e8be)**: channel-normalised launch price (per-channel day-0 mean / dept x channel median over train
  launches, averaged over channels): +0.006 beyond the list price, -0.03 with the online share, i.e. clean. W0 uc
  0.5659 vs 0.5527 (6/7), wc 0.2554 vs 0.2444 (6/7); seed 1 uc 0.5628 vs 0.5547 (5/7), wc 0.2560 vs 0.2533. Buying
  sim: proportional policy 71.5% served, the pre-launch split alone 70.3%. Lesson: any "pre-launch" fact read from
  launch-day transactions must be checked for traces of launch-day demand.
- Current best: a30e8be = W>=1 E10n (5a1a460 config, score 0.619224) + pre-launch E10s2 + E10u2 (W0 uc 0.566, wc 0.255).
- E10t CLIP text from the same ViT-L-14 model (`clip_embed.py text --model clip_l14`, 6.5 min, 0.7 GB;
  `~/.cache/hm/clip_text_vitl14.parquet`, t0..t767) in the fusion probe, bag 5: corr 0.345 / uc 0.538 / wc 0.242 vs
  0.348 / 0.542 / 0.240 with the B-32 text. No gain; not run in the full model. The file stays for the recommender.
- REPORT headline table now shows the current model (before launch 0.26 / 0.57, as good as the naive sort on 2 days of
  sales; day 1/2/3 0.27/0.31/0.32 wc, 0.59/0.62/0.64 uc).
- `where_it_works.py` (pooled over the 7 windows' CSVs): pre-launch 0.25 wc vs naive day-2 0.22; the model adds most
  over early sales in kids' wear (W2 0.27 vs naive 0.16), Divided, fancy jersey, trousers; ladies' dresses have the
  best pre-launch shortlist (82% in the top half); knitwear and swimwear gain little over early sales.
- `buying_sim.py --reorder-w 1` (W=1 CSVs): model proportional 70.9% served vs early sales 67.4% (equal 66.7%); the
  model after one day beats early sales after two (68.6%).
- E10w channel-normalised early price in the W>=1 models: -0.0023, falls 4/7. Discard.
- E10x pre-launch trees: (15 leaves, min_child 50) W0 uc 0.547 vs 0.566; (63, 20) 0.568 / wc 0.255 (noise). Keep (31, 20).
- E10y stacked pre-launch prior (OOF W=0 forecast + early surprise) in the W>=1 models: 0.6203 (+0.0011, falls 3/7).
  Discard. The W=0 model now runs before the W loop; with STACK_W0 off the code reproduces 5a1a460 exactly.
  (Logging slip fixed by hand: the --status run must happen before reverting a switch.)
- Seeds 2 and 3 for the current model (a30e8be config): 0.6229 (+0.0070 vs d53a95a seed 2) and 0.6195 (+0.0108 vs
  seed 3). Seeds 0-3: +0.0059 / +0.0108 / +0.0070 / +0.0108, mean +0.0086, all positive; W0 uc about +0.07 on every
  seed. Seed 3 first hit the 3 GB watchdog while training the probe; the train-row standardisation now uses
  `mean(where=)` instead of a copy.
- E10z the probe also reads pre-launch tabular inputs (channel-normalised price, SIB, SEAS, text score, month sin/cos,
  product type / colour / pattern one-hot; `_mlp_tab()`), replacing img_mlp: seed 0 0.6314 (+0.0121, falls 3/7),
  seed 1 0.6263 (+0.0024, falls 3/7); it wins big in the two windows E10n loses (Oct-Nov 2019 +0.060, Feb-Mar 2020
  +0.042) and loses Dec-Jan and Apr-May on both seeds. W0 neutral. Near-miss under the falls rule; not merged.
  Inputs on the device in fp16 when the tabular block is on (the largest window hit 3.08 GB otherwise).
  E10z2 both probes as features: +0.0032 (3/7 falls). E10z3 tab probe in W=0 only: uc +0.008 but 4/7 falls. Discard.
  E10z4 average of a bag with each probe: +0.0039 (3/7 falls, the same Dec-Jan / Apr-May / Jun-Jul windows).
  E10z5 tab probe without the price input (were sale-season price shifts the cause?): +0.0006, 3/7 falls. No.
  Closing note: the tabular probe is a different but not better model; its window profile is the mirror of E10n's,
  and no combination clears the falls rule. The current model stays a30e8be; the code with all switches off
  reproduces it exactly (0.619224, W0 0.5659 / 0.2554, checked after E10z4).
- E10o3 novelty retested in the current pre-launch model (W=0 only): winners caught +0.009 on both seeds (6/7, 5/7)
  but units captured +0.002 / -0.003. It catches more top-10% articles but not the biggest ones. Discard (units rule).
- E10aa detail crops: top and bottom half of each photo, padded square, ViT-B-32 (~1.5x the effective resolution of
  the full shot; `clip_embed.py image|finish --model clip_top|clip_bot`, 6 min each; `~/.cache/hm/clip_vitb32_top.parquet`
  and `clip_vitb32_bot.parquet`, e0..e511). Probe [L-14, text, top, bottom] bag 5: corr 0.332 / uc 0.544 / wc 0.241
  vs 0.348 / 0.542 / 0.240 without the crops. No gain; not run in the full model. Finer detail from the same single
  photo is not where the missing signal is.

### E11 (2026-11-28 evening): W=0 focus (in-season reorders add only ~3.7 points; the pre-launch forecast is the value)
- E11a image analogs (existing E10b code on L-14: k nearest same-dept launches whose 8-week outcome finished >= 56 days
  before the cutoff, other colours excluded; dept-relative outcome mean / q90 / similarity-weighted, mean sim, pool n).
  W=0: k=5 uc 0.5600, k=20 0.5635, k=50 0.5617 (wc 0.2605) vs 0.5659. W>=1 k=20: +0.0007, falls 3/7. Discard.
- E11b `photo_stats.py`: zero-shot photo type from L-14 (93% flat lay, 3.2% model shot, 2.8% hanger, 1% close-up;
  `~/.cache/hm/photo_type.parquet`) and pixel stats from a 64 px thumbnail with the background estimated from the
  border (it is light grey, not white): brightness, contrast, saturation, background share, dominant garment colour by
  k-means (`~/.cache/hm/photo_pix.parquet`). W=0: seed 0 uc 0.5738 (4/7 up) wc 0.2591; seed 1 uc 0.5607 vs 0.5628. Discard.
- E11c ranking-loss probe (pairwise logistic within department, gap-weighted, dept-stratified batches; `_probe(tab,
  loss)` refactor; `probe_embed.py --loss rank`). Probe alone: corr 0.475 (MSE probe 0.348), uc 0.543 (0.542), wc
  0.249 (0.240); ridge 0.472 / 0.179. In the W=0 model, added (within-dept z-score): uc 0.5661 (flat), wc 0.2610 (5/7);
  instead of the MSE probe: uc 0.5569. Discard. After the refactor, all-off code reproduces a30e8be exactly.
- E11d `W0_RECIPE.md`: the best pre-launch config, files, features, model, gotchas and what not to port.
- Pattern across E10o3, E11c: features that sharpen the within-department order catch more winners (wc +0.006..0.009)
  without capturing more units; the units metric rewards the biggest sellers, which these signals don't find.
- E12a launch-plan features in W=0 (same-product colours and same-dept launches within +-3 days, same-day colours):
  uc 0.5609, wc 0.2581. Discard. E12b pre-launch bag of 10: uc 0.5655 / wc 0.2584 (no gain; bag noise is small).
  E12c outcome-weighted MSE for the probe (weight = (units / dept mean) ** p): probe p=0.5 uc 0.539 / wc 0.251,
  p=1 0.541 / 0.245, vs 0.542 / 0.240 unweighted. Same pattern, no units gain. Discard at the probe.
- Buying analyses (`buying_sim.py --alpha`, `--initial`): allocating in proportion to forecast^alpha, alpha = 1 is best
  for total sales (71.5%; 0.5: 70.6, 1.5: 69.7, 2: 66.0); alpha 1.5 cuts unmet winners' demand 52% -> 46% for -1.8
  points of sales. Pre-buy share 50 / 70 / 90%: full model 72.0 / 71.5 / 70.7%, pre-launch forecast only 69.8 / 70.3 /
  70.4%, early-sales rule 67.7 / 68.6 / 67.8%, equal 66.7%. At 90% pre-bought the pre-launch forecast is nearly all of it.
- E12d recency-weighted pre-launch model (weight exp(-age / tau)): tau 180 uc 0.5713 (+0.005, 4/7 up), tau 365 0.5685
  (+0.003, 4/7). Not robust; off.
### E13 (multi-brand questions)
- E13a transfer to an unseen index group (`transfer_eval.py`, transfer_results.txt; early_train FEATURE_MODE
  "imgtext" / "imgattr": image + text + launch price vs product type (+ product type, pattern, colour, garment group),
  no department or brand history, probe without the department embedding). Units captured before launch / day 1:
  Ladieswear random 0.335, own history 0.574 / 0.604, full transferred 0.456 / 0.528, img+attr 0.455 / 0.532,
  img+text+price 0.437 / 0.497, naive day 1 0.502. Divided: 0.317; 0.559 / 0.563; 0.489 / 0.486; 0.451 / 0.504;
  0.439 / 0.485; naive 0.481. Menswear (1-10 scored depts, noisy): 0.320; 0.665 / 0.681; 0.411 / 0.457; 0.388 / 0.424;
  0.376 / 0.426; naive 0.444. Before launch the cross-brand photo + text + price + attributes model recovers ~50-55% of
  the own-history gain over random (Menswear 20%); images don't transfer better than the full model; from day 1 the
  transferred models are level with the naive day-1 sort.
- E13b visual trend momentum (MiniBatchKMeans on L-14, fitted on launches before the cutoff; cluster share of sales
  last 4 / 8 weeks vs a year earlier and vs the previous 8 weeks; own cluster and top-3 similarity-weighted; W=0 and
  W>=1): k=100 -0.0044 (5/7 falls), W0 uc 0.5582; k=300 -0.0023 (4/7), W0 0.5539. Discard.
- E13c colour trend (28 dominant-colour bins from photo_pix, same momentum): -0.0024 (4/7), W0 0.5586. Discard.
- E13e how much own history a new brand needs (`--modes full_h3 full_h6`: full model + the held-out group's last 3 / 6
  months of finished launches). W=0 units: Ladieswear none 0.456, 3 mo 0.520, 6 mo 0.554, all 0.574; Divided 0.489,
  0.478, 0.528, 0.559. Day 1 Ladieswear 0.528 / 0.557 / 0.586 / 0.604. ~90% of the full-history gain after 6 months.
- E13f buying simulation on the held-out groups (`transfer_eval.py buy`, transfer_buying.txt; cross-brand = imgattr).
  Initial buy split by the forecast, demand served: Ladieswear cross-brand 67.3% (alpha 1) / 67.8% (alpha 0.5) vs own
  history 70.6% (equal 66.7%); Divided 66.8% / 67.9% vs 69.5%. With model reorder: Ladieswear 68.1 / 68.9 vs 71.9;
  Divided 66.2 / 68.6 vs 69.9 (early-sales reorder 68.9 / 67.4). The transferred forecast ranks OK but its spread is
  miscalibrated: only hedged (sqrt) allocation earns ~+1 point, a third of the own-history value.
- After E13 the all-off code reproduces a30e8be exactly (checked). REPORT: "Cold start: a brand the model has never
  seen" + trend bullet.
- State: the pre-launch model is at a plateau (0.566 units / 0.255 winners caught). Since E10u2, eleven W=0 variants
  (analogs x3, photo stats, ranking probe x2, launch plan, bag 10, recency x2, tabular probe in W=0) moved units by
  -0.009..+0.008 with no robust gain. The code with all switches off reproduces a30e8be exactly.

## E14: from prediction to what a content team can act on (2026-11-28 night)
Code `content_analysis.py` (build / photo / desc / misses / profile / sheet); logs content_photo.txt,
content_desc.txt, content_misses.txt, content_words.csv; contact sheets in sheets/; hand-off PHOTO_GUIDE.md; REPORT
section "What a content team can act on". No model change; nothing logged to results_img.tsv.
- Sample: launches from 2019-03-01 (earlier "launches" are mostly old-stock stragglers), photo available, pure-white
  background dropped (pre-2018 photo convention = stale stock: median 0 units vs 34, median product code 542k vs
  780k; before the filter "white background" showed -95%). Outcome log1p(units age 7..55). Controls: two-way FE
  (product type x price band x launch quarter; department; product-code age decile x quarter) by alternating
  demeaning; matched design: product + colour group + late-colour FE. Poisson cluster bootstrap over product codes
  (1000 draws). Price band = tercile within product type of the launch-week price over the product type x channel
  median (no online-share leak).
- E14a photo_stats.py got prompt groups frame / bg / body / fold / pack / view / multi / styled (pt_<group>_<label>
  in photo_type.parquet) and background colour px_bg_r/g/b (photo_pix.parquet; old parts in trash/photo_parts_v2).
  AUDIT by contact sheets: every zero-shot style label is a category proxy (on-model top 0.5% = flat lays; close-up =
  sunglasses/earrings; hanger = strappy lingerie; styled = jewellery sets and kids' outfit sets; back view =
  scrunchies/shoes/bags; packaging = graphic prints). bg 'scene' prob > 0.5: none. So on-model / close-up / styled
  background are untestable on H&M. Measurable: framing (fill) matched +4.3% [-1.0, +9.8]; light vs dark garment
  -15.8% [-17.8, -13.6], matched -7.7% [-14.0, -1.3]; coloured bg (67) -33% [-55, -5], matched -15% n.s.
- E14b descriptions: median 23 words; -2.8% per +10 words [-4.3, -1.2]; long vs short third -5.1% [-8.5, -1.8];
  material/fit words ~0; sustainability -3.5% [-8.9, +1.8]; organic +7.0% [-1.7, +17.7]; recycled -4.4% n.s.;
  occasion (3%, mostly 'sports') -15% [-25, -4]. Word screen 286 words, 80 with BH q < 0.05 (39 positive): design
  features (jumper, silhouette, lapels, notch, buttoned, belt, tie, sewn-in up; earrings, UV-protective, layer, double,
  decorated, embroidery, beads down).
- E14c misses on the 7 W=0 prediction files (23,335 launches): full model top-25% scored = 30% busts / 44% hits;
  light garments over-represented among busts RR 1.15 [1.06, 1.25] (image-only ridge 1.26 [1.13, 1.38]); 2+ fit words
  under-represented RR 0.91 [0.85, 0.97]; nothing else. Ranking accuracy is the same for light and dark garments
  (full 0.355 vs 0.339, image-only 0.181 vs 0.192, gaps n.s.), so the light-garment gap is colour demand, not a
  photo-readability problem.
- Possible follow-up (not done): drop the white-background stragglers from the model's training/test data.

## E15: does the image score survive another brand's photography? (own idea, 2026-11-29)
`style_robust.py` (embed / embed_aug / report; caches in .style_cache/, logs style_robust.txt (Oct-Nov 2019) and
style_robust_2020-04.txt, csv per window). Test launches re-embedded with L-14 as orig / flip / white_bg / beige_bg /
dark_bg (border-colour mask, distance < 0.08) / zoom_in (centre 75%) / zoom_out (1.4x canvas of own background).
Scorers trained on launches complete before the window (old stock included, like production): ridge a10 on L-14,
MLP probe (E10n settings, one bag) image-only and image + CLIP text, plus remedies.
- Sanity: re-embedded orig vs stored cosine median 1.0000, min 0.9990.
- Ridge: fragile to everything (flip -0.9..-1.1 SD, zoom -0.4..-0.6, background -4.8..-7.2; an alpha sweep
  10..10000 loses accuracy without fixing the shifts).
- MLP: framing-robust (flip/zoom shifts within 0.32 SD, top-25% share of a restyled half 43-56%). Background:
  -1.9..-4.8 SD, restyled half wins 0.5-13% of the top 25%, within-style accuracy 0.01-0.18 vs 0.26-0.28.
- Cause: the ~1,450-1,550 old-stock white-background training launches. Without them: shifts -0.8..+1.3 SD (2
  windows x 2 seeds + image+text), orig accuracy 0.259-0.273 vs 0.262-0.279 with them.
- Background augmentation (training photos once more on one of 6 palette colours unlike the test colours; Oct-Nov 2019
  only): alone shifts -0.36..+0.20, orig acc 0.254; with the old stock dropped as well: every style within +-0.18 SD,
  top-25% share 48-54%, accuracy 0.23-0.26 in every style, orig 0.249 (vs 0.262-0.267).
- z-scoring within style x dept restores the fair share but mixed accuracy stays 0.14-0.24 vs 0.26-0.28.
- clip_embed.load_l14 now copies the .bin tensors straight into the fp16 model (peak 3.16 GB -> ~2.2 GB); the
  re-embedded orig (new loader, Apr 2020) still matches the stored embeddings (cosine 1.000).
- REPORT: "Will the photo model survive another brand's photography? (E15)"; PHOTO_GUIDE checklist item 6.
- E15c in the full model: `PROBE_DROP_WHITE` (ridge img_score + MLP probe fitted without the white-background train
  launches; they still get OOF scores; MLP cache key gets "dropwhite"): 0.618637 (-0.0006, falls 3/7, per-window
  -0.031..+0.018 = fresh MPS probe realisation), W0 uc 0.5595 / wc 0.2554 vs 0.5659 / 0.2554. Neutral; logged as
  discard, switch off. The all-off code reproduces a30e8be exactly (0.619224, checked).

## E16 (main session's E15a-c, 2026-11-29): what photos are worth in margin
`photo_value.py` dumps the current model and a no-image variant (_OVERRIDE E10 / E10_W0 pca 0 score off, MLP off) per
window on ~/.cache/hm_villoid (replica: online only, 2% customers) and ~/.cache/hm, into .photo_value/<data>_<variant>/
(full H&M W0 uc 0.5659 = a30e8be, so the dumps reproduce the model). Season sim ported from plan_sim.py (E47 + E77
Poisson reorders); results also in results_photo_value.tsv (append_row.py).
- E16a margin (% of max, each rule at its best f): replica counting 48.6 / with photos 52.3 / without 51.3 -> photos
  +0.96 (2-week lead) and +0.94 (4-week), 7/7 windows both; full H&M 58.2 / 63.5 / 62.3 -> +1.23 (2-week), 57.3 / 63.0 /
  61.5 -> +1.48 (4-week), 7/7. Units captured W0 / W1: replica 0.491 / 0.493 with vs 0.464 / 0.460 without; H&M
  0.566 / 0.595 vs 0.504 / 0.551.
- E16b by product group (margin points, share of photo value): upper body +1.3 / +1.6 (54% / 53%), lower +0.7 / +1.1,
  full body +0.4 / +1.2, accessories +1.4 / +2.3 (2% / 6% of value), shoes 0.0 / 0.0, underwear +0.9 / +1.0, swimwear
  +1.3 / +0.5, socks & tights negative (2 / 18 winners). Upper body W1 uc +0.054 / +0.059, 7/7 both.
- E16c cold start on the replica (`transfer_eval.py --data villoid`, cache .transfer_cache_villoid/; in-brand from the
  photo_value dumps): W0 uc Ladieswear random 0.295, own 0.498, full transferred 0.409, imgattr 0.392, imgtext 0.378,
  naive day 1 0.344; Divided 0.270 / 0.457 / 0.378 / 0.352 / 0.335, naive 0.311. Menswear unmeasurable (0-3 depts
  >= 30 per window); at >= 15 (`small`): own 0.262 vs random 0.211, transferred 0.172-0.238.

## E17-E20 (close-out, 2026-11-29)
- E17 reproducibility (REPRO.md, results_repro.tsv): fresh detached worktrees in ~/.cache/hm/repro_images/{head,
  c6493d5,d53a95a}. Base 0.594853 and d53a95a 0.613276 exact (E10 gain +0.0184 exact); current model 0.6180 vs 0.6192
  (retrained photo network; pre-launch 0.5675 / 0.2577 vs 0.5659 / 0.2554); E16 photo value +0.98 / +0.95 (replica)
  and +1.24 / +1.48 (H&M) vs +0.96 / +0.94 and +1.23 / +1.48; E13a imgtext / imgattr exact, transferred full within
  0.006; E16c transferred exact, in-brand within 0.008. Fixes: REPORT now documents eval_v2.py and the old-commit
  worktrees, the replica builder; photo_value labels E16.
- E18 MODEL_CARD.md. E19 HANDOFF.md + `clip_embed.py new|newtext [--ids] [--out] [--dry-run]` (incremental, atomic,
  cosine drift check: 3 refreshed photos 0.9997..1.0004, 10.9 s incl. model load).
- E20 (`photo_value.py buckets`): no zero-sale launches exist (launch = first sale). Replica W=1: 81% of launches sold 1
  unit (74% of winner units); within dept x bucket cells photos +0.033 units captured (7/7), Spearman 0.246 -> 0.281;
  2+ sold +0.012 (5/7). W=2: 1 sold +0.028 (5/7), 2 sold -0.026 (2/7). H&M: 1 sold +0.096 (W1, 7/7), +0.130 (W2, 7/7);
  3+ sold +0.011.

## E21-E23 (main session's free bets, 2026-11-29)
- E21 readable traits (`photo_traits.py score|analyse`, ~/.cache/hm/photo_traits.parquet, photo_traits.txt,
  results_photo_traits.tsv): 13 zero-shot prompt pairs on stored L-14 embeddings; best-seller rate by within
  window x dept quintile on 23,320 scored test launches. Dark garment +5.0 pts (7/7), neutral +3.9 (6/7), loose +1.6
  (6/7); pale garment ('light background' prompt) -4.8 (0/7), embellished -4.0 (0/7), statement/bold print ('trendy')
  -2.5 (0/7); styled/sporty/party/bright -1.4..-1.6; model / whole garment / printed null. Audited on internal contact
  sheets (~/.cache/hm/e21_sheets, not committed). Traits explain 15.7% of image ridge, 8.9% of pre-launch forecast,
  3.1% of log units (within dept). content_analysis.load_frame now merges photo_traits when present.
- E22 new-brand photography in the full model (`style_robust.py embed` + `mixed [--drop-white] [--no-pca]` +
  `mixed_report`, style_mixed.txt, results_newbrand.tsv). New styles warm / cool (+-12% red/blue) and lowres (56 px)
  embedded for 2019-10-01. A random half (2,306 of 4,586) of the window's test launches gets restyled embeddings via
  an IMG_FILE override (~/.cache/hm/e22/l14_<window>_<style>.parquet, rows for every launch before the window end).
  The restyled half's share of dept picks (fair 46.5%; control 50%): backgrounds 1-4% (W0), 1-10% (W1-2); warm / cool
  22-26%; lowres 34-39%; crops / mirror 43-53%. With PROBE_DROP_WHITE only: 10-27%. With PROBE_DROP_WHITE + E10 /
  E10_W0 pca=0: 37-54%. That setting on H&M 7 windows: 0.617985 (-0.0012 vs a30e8be, falls 5/7; -0.0007 vs E15c, same
  probe realisation), W0 0.5592 / 0.2534, logged as E22b discard (row annotated). Switches reverted; the first E22
  run outputs (no saved predictions) are in trash/e22_v1.
- E23 visual neighbours (`visual_neighbours.py eval|example`, visual_neighbours.txt / .csv, results_neighbours.tsv,
  neighbours_example.md): same dept, other products, pool = launches complete before the window. Standalone within-dept
  Spearman / units captured: knnw20 0.241 / 0.470, ridge 0.234 / 0.462, image-only photo network 0.296 / 0.504,
  network + knnw20 rank blend 0.310 / 0.530 (5/7 ahead of the network). In the full model the same idea was E11a
  (discarded). Buyer format dedupes neighbours to one colour per past product.

## E24-E26 (main session's free bets, 2026-11-29 evening)
- E24 cheaper new-brand fix (`style_robust.py mixed --fix align|align100|alignskew|aligndept|proj8|proj16`,
  `style_dirs`, `projfile`; style_mixed.txt; results_newbrand.tsv rows E24a-c). Brand mean alignment (brand photos
  shifted to the house mean of the window, renormalised): restyled half 45-50% of W0 picks under white / beige / dark
  / warm / cool / lowres (fair 46.5%); from 100 photos 42-51%; from 200 Ladieswear-only photos 44-50% (naive) / 44-48%
  (dept-matched). H&M untouched by construction. Projection off 8 / 16 style directions (SVD of 34,993 training pairs:
  palette bg + warm / cool / lowres on 2,000 training photos; top 8 = 68% of the energy) fixes all but white (8.7%);
  7-window score 0.624547 seed 0 (+0.0053, falls 3/7) and 0.623875 seed 1 (vs 0.623927): neutral. Augmentation not run
  in the full model (cost; alignment passes). IMG_FILE reverted to clip_vitl14.parquet.
- E25 brand descriptions (`brand_text.py prepare|run [--align]|report`, brand_text.txt; ~/.cache/hm/e25/; early_train
  `BRAND_TXT_ALIGN` read from _OVERRIDE right after the text score). E22 half gets rewritten name + description
  (TF-IDF via a wrapped load_split, CLIP text via a TXT_FILE override). Picks W0 (fair 46.5%): short 55.2, notype
  50.4, colmat 27.8, tone 23.9, empty 21.3 (control 50.0). With text alignment: 50.0 / 50.4 / 39.6 / 44.3 / 43.0.
  Text-score mean shift small (<= 0.33 SD); the loss is spread.
- E26 photo checklist (`TRAIT_SCORE` switch in early_train.py, off by default: OOF ridge alpha 10 on the 13 standardised
  E21 traits -> trait_score in W0 and W>=1; `photo_value.py dump --variants traits` + `traits`, photo_checklist.txt).
  Replica: W0 uc 0.4638 (photos 0.4913, none 0.4642) = -2% of the photo value; W1 37%; margin 2-week +2.74 vs +3.67 /
  +2.71 = 3%. H&M: W0 17%, W1 8%, margin -4% / -2%. Multivariate within-dept ridge R^2 0.042 (styled +16%, dark +12%,
  printed +10% ... embellished -15% per SD). Not meaningful: no checklist document written.

## E27-E29 (main session's free bets, 2026-11-29 night)
- E27 pixel colour statistics (photo_stats.py PIX_COLS + colourfulness, neutral / dark / light shares, circular hue;
  old parts in trash/photo_parts_v3; early_train PHOTO src="pix" drops bg colour + linear hue = 16 cols; PHOTO now
  honours _OVERRIDE). Added to a30e8be (network cached): W0+W>=1 0.615685 (-0.0035, 5/7 falls), W0 uc 0.5729; W0 only:
  score unchanged, W0 uc 0.5729 (+0.0070, 6/7) / wc 0.2568 seed 0, seed 1 uc 0.5652 (+0.0024) / wc 0.2506 (-0.0054):
  not kept. Pixels-only substitute (photo_value.py dump --variants pixels; pixels): replica W0 uc 0.4761 (44%), W1
  55%, margin +2.87 vs +3.67 / +2.71 = 16%; H&M W0 19%, W1 30%, margin 12% / 14%.
- E28 where photos matter (`photo_value.py dump --seeds 1,2,3,4` -> .photo_value/<data>_<variant>_s<seed>/, 112 runs;
  `places`, photo_places.txt, photo_places_departments.csv). Replica margin by product group mean [min, max] over 5
  seeds: upper +1.35 [+1.26, +1.52] (50% of value), swimwear +1.48, underwear +1.24, accessories +1.04, lower +0.74,
  full +0.60, nightwear +0.46, shoes +0.37, socks -3.20. H&M W0 units gain: accessories +0.106, full +0.081, upper
  +0.069 ... underwear -0.012, socks -0.274. Departments (>= 150 scored launches, 53): 13 positive on all seeds at W0
  and W1; none on average at either: Newborn, Jersey Fancy, Young Girl Jersey Fancy, Kids Girl Knitwear.
- E29 second encoder, local only (HF cache has laion ViT-B-16 / B-32 / L-14 and a Depth-Anything-V2-Small depth model,
  not used; clip_vitb16.parquet and resnet50_in1k.parquet already embedded). IMG_FILE2 extra ridge score (network
  cached): B/16 0.616497 (-0.0027, falls 4/7, W0 0.5569); ResNet-50 0.612862 (-0.0064, 6/7, W0 0.5546). IMG_FILE = B/16
  for everything: 0.623562 seed 0 (+0.0043, 4/7, W0 0.5575), 0.622435 seed 1 (-0.0015 vs 0.623927, W0 0.5636): equal
  within noise. Switches reverted (IMG_FILE2 "", IMG_FILE clip_vitl14).

## E30-E32 (holdout check, 2026-11-29 night)
- E30 (`holdout.py dump|compare`, .holdout/, holdout_e30.txt, results_holdout.tsv): Aug 2020 holdout as the early loop's
  E27/E122/E126 (2020-08-01..2030-01-01 split, HORIZON 35, MIN_GROUP_TEST 10, depts >= 10: 1,195 articles, 72 depts;
  58,717 train launches). Seeds 0-3, W1-3 mean / W0: full 0.6104 / 0.5378; nomlp 0.6144 / 0.5114; noimg 0.6047 /
  0.4946; robust (PROBE_DROP_WHITE + pca 0) 0.6142 / 0.5395. Paired (dept bootstrap): full - nomlp -0.0039 [-0.0287,
  +0.0237] (2/4), W0 +0.0264 [-0.030, +0.101]; full - noimg +0.0057 [-0.042, +0.059], W0 +0.043; nomlp - noimg +0.0097
  [-0.024, +0.049]; robust - full +0.0038 [-0.012, +0.018] (4/4). Not a failure (early loop's port: -0.037).
- E31 (MLP not failed, figures kept) + conservative floor: nomlp photo value on the replica +0.73 / +0.73 (76-77% of
  +0.96 / +0.94), H&M +0.81 / +0.98 (66-67%); W0 uc recovery 38% / 52%. Quote +0.7 to +1.0 points.
- E33 inner check (`inner_check.py run|report`, .inner_check/, inner_check.txt, results_inner.tsv; program.md section
  "Design / confirmation keep rule"). Ladder on the current code, seeds 0 / 1, 7-window score: noimg 0.5949 / 0.5992,
  ridge 0.6082 / 0.6083, nomlp 0.6127 / 0.6117, full 0.6192 / 0.6239, robust 0.6180 / 0.6145. Design (w0-3) / confirmed
  (w4-6) gains: photos ridge+PCA +0.0106 / +0.0214 (bar 0.008, kept); ridge alone +0.0067 / +0.0174 (fails bar on the
  score, kept on W0 +0.0227 / +0.0272); PCA +0.0039 / +0.0040 (not kept); network +0.0102 / +0.0082 (bar 0.0075, kept;
  W0 +0.0331 / +0.0196); robust -0.0045 / -0.0064 (not kept). Runner retries once on a watchdog kill (a busy machine
  pushed one window past 360 s).
- E32 HOLDOUT.md: what held up, the keep-rule lesson (winner's curse on reused windows; probe noise ~ bar), inner check
  proposal (nested per-window selection on an inner time slice; design / confirmation windows; count tries).

## E34-E35 (shippable default, 2026-11-30)
- E34 `ship.py score` (SHIP.md, results_ship.tsv, ship_selftest_*.txt, .ship/): frozen default SHIP_OVR = MLP off
  (ridge + PCA 8 on L/14), brand alignment of photo embeddings (E24, per non-house brand, house reference = house
  launches of the last 182 days + the table) and text scores (E25, per brand with 20+ launches); --network, --no-photos,
  --no-align (diagnostic). Own split builder (launch table = test set; actual first sale or planned day; tx before the
  earliest launch; test rows age < 3 before as-of), embed / text / model steps in subprocesses, shop photo store in
  --work. early_train.py hooks (default off): PRICE0_PLAN (planned launch price for test launches without day-0 rows),
  BRAND_TXT_ALIGN may be a list (one id file per brand).
  - selftest equiv: H&M window 6 via ship's split = harness exactly (W0 0.511213, score 0.598534; diff 0), 50 s, 1.76 GB.
  - selftest holdout (replica Aug 1-18 2020, 885 launches, 480 scored in 33 depts, days 7-34): 884 photos re-embedded
    from JPEG in 43 s (cos to store min 0.9991); pre-launch run (as of Aug 1, planned prices) p0 = as-of-Aug-21 p0
    exactly; default W0 0.3816 / score 0.4438, nophoto 0.3928 / 0.4225, network 0.4345 / 0.4085 (noise-level window).
    Weekly command 40 s (78 s with 885 new photos), every step < 2.3 GB.
  - selftest brand (replica design window Oct 1-14 2019, 795 launches, 51 'newbrand' with white_bg embeddings): aligned
    3.8% of picks = 3.8% of true winners, 0 flags; --no-align 0.0% / 0.5% of picks, drift -1.62 SD, 3 flags.
  - selftest newart: launches removed from articles.parquet, master columns only in the launch table -> identical.
  - five-sample value (photo_value.py shipvalue, ship_value.txt; dumps villoid_s1..s4 nomlp + noimg, DATA entries
    villoid_s1..s4): +0.73 / +0.93 / +0.63 / +0.78 / +0.93 -> +0.80 [+0.63, +0.93] (2-week), +0.84 [+0.72, +0.95]
    (4-week); sample 0 with the network +0.96.
  - robustness without the network (style_robust.py mixed --no-mlp [--fix align], ship_robust.txt, window
    2019-10-01): aligned 42.6-53.0% of picks for every style (fair 46.5%); unaligned white / beige / dark 0.4-12.6%,
    warm / cool 10-21%, lowres 26%.
- E35 (photo_value.py deptselect, photo_value_depts.txt): nomlp vs noimg by product group (replica margin, 5 samples):
  upper +1.16 [+0.89, +1.51] (59%), swimwear +0.81 (13%), full body +0.53 (13%), lower +0.40 (7%), underwear +0.38,
  shoes +0.29, accessories +0.53 (wide). Department selection ranked by H&M W0 extra units per launch on windows 0-3,
  confirmed on 4-6 (all photos +0.61 pts, H&M W0 +0.031): top 10 = 19% of launches keep 40% (H&M 15%), top 20 = 43%
  keep 53% (42%), top 40 = 64% keep 65%. Value is spread; upper body first if photos are scarce, else embed all.

### For the H&M recommender loop: shared image/text embeddings (final)
`~/.cache/hm/clip_vitl14.parquet` (new, E10l): 105,100 rows, `article_id` int32 + `e0..e767` float16, L2-normalised
OpenCLIP ViT-L-14 laion2b_s32b_b82k image embeddings (white-padded square). Stronger in correlation than B-32 but
not better for picking early winners with a ridge; with the MLP probe + CLIP text it is the E10n keep.
`~/.cache/hm/clip_vitb32.parquet`: 105,100 rows, `article_id` int32 + `e0..e511` float16, L2-normalised OpenCLIP
ViT-B-32 laion2b_s34b_b79k image embeddings (white-padded square). `~/.cache/hm/clip_text_vitb32.parquet`: 105,542 rows,
`article_id` int32 + `t0..t511` float16, L2-normalised CLIP text of prod_name + ". " + detail_desc.
`~/.cache/hm/resnet50_in1k.parquet`: 105,100 rows, `article_id` + `r0..r511` float16 (ImageNet ResNet-50, PCA 512, L2).
`~/.cache/hm/clip_vitb16.parquet`: 105,100 rows, `article_id` + `e0..e511` float16 (OpenCLIP ViT-B-16 laion2b_s34b_b88k, L2).

### Operating rules for this loop (from the main session, 2026-11-28)
No questions to the user and no permission-prompt command shapes: decide, note the choice here, continue. No `rm -rf` /
bulk deletes (move to `trash/` in the worktree), no `kill`/`pkill` (rely on `timeout`), no `sudo`/`chmod`/`chown`, no
writes outside the worktree except `~/.cache/hm/`. Simple single commands with absolute paths; experiments in the
foreground under `timeout`. Git is unrestricted in this throwaway repo, but this branch is still never pushed (original
brief); main is untouched.
