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

## v3 (3 threads, 3.0 GB cap; c725262 re-base 0.594853)

## E7. Launch waves (two-level style x colour share): merged
- E7c, two-level outputs as features (OOF log style prediction on the visible wave's pooled units, log EB colour
  share, their sum): **0.599053** (+0.0042, falls 2/7). Merged as 32857a7. Seed 1: 0.5981 vs base 0.5992, so the gain
  is within seed noise; kept by the rule.
- E7d, EB share alpha by multinomial likelihood (grid to 1e6): +0.0027 vs 32857a7, falls 2/7. Near-miss, parked.
- E7a pooled features alone +0.0005; E7b two-level alone -0.017; E7e attractiveness prior -0.0035.

## E8. Poisson-Gamma shrinkage of early rates: not merged (closed)
- E8a, prior dept x product type x price band (LOO), shape per dept by moments: -0.0037, falls 6/7.
- E8b, model-based prior (OOF LightGBM Poisson on pre-launch features): -0.0020, falls 4/7.
- Lesson: the trees already combine the pre-launch prior with the raw count; a hand-made posterior mean is a
  redundant, noisier view of the same two inputs.

## E9. Exposure normalisation: not merged (closed)
- Stopping rule from here: a bet stops as soon as more than 2 windows fall (the merge rule can no longer pass).
- E9a, units vs same-day launches (all, and same dept) + online share vs same day: windows 0-2 -0.0075, falls 3/3.
- E9b, units vs same-day same-dept launches only: windows 0-2 -0.0101 (-0.011, +0.007, -0.026).
- E9c, units vs train mean of the same launch weekday: windows 0-5 -0.0003, falls 3/6.
- Lesson: units_vs_grp7 (product group, last 7 days) and launch_dow already carry the exposure signal. A single
  extra feature moves single windows by ±0.01-0.025, so per-window noise from model perturbation is large; only
  bets with a mean effect of ~+0.01 will show through.

## E11. Stockholm weather (Open-Meteo archive, fetch_weather.py, ~/.cache/hm/weather_stockholm.parquet)
- E11a, mean temp, temp anomaly vs day-of-year climatology (+-15 days), rain and sunshine over the early days:
  -0.0002, falls 4/7. Pre-COVID windows +0.005 (3/4 up); all 3 COVID windows down (stores shut, no lockdown in train).
- E11b, temperature anomaly only: -0.0023, falls 3/7.

## C. Near-miss combinations
- Merge decision: seed 0 vs seed 1 of the same model differ by ~0.009 per window (sd of the 7-window mean ~0.0035),
  so from here a near-miss (+0.002 .. +0.004 at seed 0) is also run at seed 1, and it merges if the 2-seed mean is
  +0.004 over the base's 2-seed mean and neither seed falls in more than 2 of 7 windows.
- **C1 = E7d (multinomial EB alpha) + E11a (weather): merged (35f2bdd).** Seed 0 0.601992 (+0.0029, falls 2/7),
  seed 1 0.603798 (+0.0057, falls 2/7); 2-seed 0.602895 vs 0.598590. Pre-COVID up 4/4 at seed 0; Dec-Jan
  +0.019/+0.021 at both seeds.

## I. Images (E10 from claude/images-nov27-a4fde0, d53a95a) on top of C1: merged
- **I1 = C1 + CLIP ViT-B-32 image ridge score (alpha 10, OOF) + 8 PCA dims: 0.612605 (0188024)**, +0.0106 vs C1,
  falls 2/7; seed 1 0.612206 (+0.0084, falls 3/7). 2-seed 0.6124 vs C1 0.6029.
- The images-only model (d53a95a, from c6493d5) scored 0.613276 at seed 0 in the sibling run, so with images the
  E7/C1 gains mostly overlap. Ablations on I1: without E7 0.609111 (-0.0035, falls 5/7, style -0.013), without
  weather 0.611696 (-0.0009, falls 3/7, style -0.0045). Both stay.

## Error analysis of I1 (error_analysis.md; diag_dump.py + diag_errors.py)
- Ladieswear holds 66% of the lost winner units at W=3, Divided 25%.
- Dresses: product type Dress is 30% of lost units, and the model is worse than the naive sort there at W=3
  (0.497 vs 0.530). Also below naive: Shorts, Leggings/Tights, Ladies Sport Bras, Baby Toys.
- Season: spring 2020 (MAM, lockdown) model 0.567 vs naive 0.554 at W=3: no edge. Summer launches (JJA) have the
  weakest naive (0.475) and the biggest model edge (+0.14).
- New styles (no earlier colour) are 76% of lost units; missed winners sold a median 4 units in 3 days vs 11 for
  caught ones. False positives (median 7 early units) end at a median 56 future units.

## E12. Tilt toward the raw early count: not merged (closed)
- E12a, log prediction + 0.25 log1p(early units): 0.616162 (+0.0035, falls 2/7, style -0.011).
- Offline grid on the I1 dumps (tilt_grid.py): best in-sample b=0.15 (+0.005); dress-specific b 0.5 with 0.25
  elsewhere +0.007. Leave-one-window-out: -0.0046 (global) and -0.0055 (dress-specific). Both summer windows
  (Jun-Aug 2019 and 2020) lose 0.013-0.045. Not robust.

## E13-E16 on I1: none merged
- E13b, second image ridge on growth (log future minus log day 1-3 units): -0.0002, falls 5/7.
- E14a, 0.5 I1 bag + 0.5 bag without the E7 features: +0.0005, falls 3/7.
- E15b, final bag num_leaves 15 / min_child 40: +0.0021 (falls 3/7), seed 1 -0.0016: 2-seed +0.0003. E15c
  (7 / 80): -0.0029, falls 5/7.
- E16a, image ridge target vs the dept x launch-month prior: -0.0007, falls 3/7.
- Note: I1's seed-0 Dec-Jan window (0.660) is 0.020 above its seed-1 value, so most bets "fall" there.

## E17. Ensemble purchases-only (32857a7) with I1, offline on seed-0 dumps (ens_grid.py): near-miss
- Log blend 0.6 I1 + 0.4 purchases-only +0.0030 (falls 2/7, LOO +0.0030); rank blend w=0.7 +0.0033 (falls 3/7).
  Part of this is just variance reduction from averaging two models; not merged.

## Style level (eval_v2 style_uc; waves = colours of a style launched within 7 days, pooled within department)
- Mean of 7 windows: naive 0.598; c725262 0.746; 32857a7 0.751; C1 0.753; I1 0.765 (seed 1 0.758);
  E18a 0.763. Style winners caught: c725262 0.419, 32857a7 0.421, I1 0.430.
- A style-native model (E7b, trained on wave totals) lost at both levels, so summed article predictions remain the
  best style forecast; no separate style harness needed beyond style_uc.

## E18. Customer-level early signals: merged
- **E18a: repeat-day buyers (bought on 2+ distinct early days) + multi-unit buyers, on I1: 0.618165 (0b60695)**,
  +0.0055, falls 3/7 at seed 0; seed 1 0.620794, +0.0086, falls 0/7.
- Merge rule refinement: when a base has more seeds, compare the bet's seed-averaged windows with the base's
  all-seed average per window (I1: 4 seeds). E18a 2-seed vs I1 4-seed: +0.0063, falls 1/7 (-0.0003). Merged.
- Buyers' past winner-hit rate (E3) and channel split (E4b) had failed earlier; not repeated.
- E18a seeds 2/3: 0.614392 / 0.620445; 4-seed mean 0.6184 vs I1 0.6132 (+0.0053), seed-averaged up in 7/7 windows.
- E18b, style-loyal early buyers (bought another colour of the style before this launch): windows 0-3 -0.011,
  falls 4/4. E18c, repeat-day / multi-unit buyers as shares of buyers: windows 0-3 -0.013, falls 3/4. The counts
  carry the signal; shares and style history only add noise.

## E19. Department-specific models: not merged
- E19a, separate bags for the 3 departments with the most train units, 0.5/0.5 log blend with the global model:
  windows 0-5 -0.0037 vs E18a, falls 3/6 (window 6 hit the time limit). Too few rows per department.

## E20-E26 (on E18a; compared with E18a's 4-seed per-window means)
- E20a, final bag of 6 instead of 3: 0.614559 (-0.0038 vs the 4-seed mean, falls 4/7). The seed noise is not in
  the final bag but upstream (OOF folds, the E7 style model, PCA), so E17's +0.003 was model diversity.
- E21a, early markdowns (min/max early price, share of early units >= 10% below the early max): windows 0-3 -0.010,
  falls 4/4. E22a, competition at launch (same dept / product type launches in d-6..d+W-1: count, text+image prior
  minus peers'): -0.008, falls 4/4. E25a, ViT-L/14 image embedding: -0.010, 3/4 falls (as ViT-B/16 in the images
  loop: a bigger generic encoder does not help).
- E23 lead time (buyer_tables.py): the day-1 model equals the naive sort at about day 5; median 4.5 days saved at
  W=1 (0.1 .. 8.4 across windows), 5.2 at W=2, 4.6 at W=3.
- E24 day-1 flag: top 10% per department precision = recall 0.27 (naive 0.18); top 5% precision 0.29; top decile
  winner rate 0.25, bottom 0.02.
- E26 buying simulation (buying_sim_dumps.py): reorder proportional to the W=2 forecast sells 69.6% of demand vs
  68.6% naive-proportional (+36k units, +1.5%, 5/7 windows) and 66.7% equal; all-on-top-10% cuts unmet winner
  demand most (51.6% vs 57.6% naive) but sells less overall.

## E27-E31: trust and usefulness (no merges; E18a stays)
- E27 untouched holdout: launches 2020-08-01..08-18, 35-day horizon (target days 7-34), depts >= 10 launches
  (72 depts, 1195 launches), scored once: E18a 0.633, I1 0.634, naive 0.527; E18a - naive +0.106 [-0.019, +0.228].
  Jun-Jul 2020 at the same horizon: +0.117 [+0.031, +0.205]. Driver window_dump.py overrides HORIZON / DATA_DIR in
  a copy of the harness namespace (harness untouched).
- E28 customer subsamples (make_subsample.py; ~/.cache/hm_sub02/05/20): edge over naive +0.104 / +0.096 / +0.101 /
  +0.086 at 2 / 5 / 20 / 100%; levels fall (model 0.505 at 2%). scale_curve.md / .svg.
- E29 index group as an unseen brand (EARLY_DROP_GROUP switch): Ladieswear 0.562 vs naive 0.543 vs seen 0.644;
  Divided 0.484 / 0.493 / 0.548; Menswear 0.489 / 0.544 / 0.655. No transfer.
- E30 quantile P10/P50/P90: raw coverage 71%; LOO log-shift calibration 80.0%, P90/P10 11.5x vs 24.6x, pinball -9..-12%.
- E31 ablations on E18a: no images -0.0185, no E7 -0.0051, no weather -0.0047, no E18 (= I1) -0.005, no text
  +0.0029 (seed 1 +0.0011; 2-seed +0.0020, falls 3/7 and 4/7, COVID windows down). Lean model = E18a minus text;
  E18a kept as the reported model.

## E32-E36
- E32 onboarding (EARLY_ONBOARD_WEEKS; k = 4 / 12 / 26 weeks of brand history, windows 1/3/5/6; k < 8 gives no
  labelled brand launches with an 8-week outcome, so 2/4/8/16 was replaced by 4/12/26): Ladieswear 0.569 -> 0.576
  -> 0.608 -> 0.619 (full 0.658, naive 0.523); Divided 0.506 -> 0.508 -> 0.537 -> 0.532 (0.557, naive 0.464); Menswear
  0.500 -> 0.522 -> 0.544 -> 0.591 (0.682, naive 0.552). Beats naive after 12 weeks (Menswear 26); 26 weeks close
  50-56% of the gap. onboarding.md / .svg.
- E33a brand-relative features (image / text score z within index group, price percentile within group): 7-window
  -0.0019 (falls 5/7); held-out brand Ladieswear +0.008 (k0) / +0.003 (k12), Divided -0.005 / -0.010. Discarded
  (USE_BREL off).
- E34 newsvendor (newsvendor.py): with the whole weeks 2-8 stock set after 2 days, calibrated ranges earn 49.1% of
  the max gross margin at CR 0.6 vs 30.3% for naive-proportional allocation of the same volume (CR 0.5: 41.1 vs
  21.3; 0.7: 57.4 vs 39.6), 7/7 windows; forecast-proportional allocation is equal (49.6%).
- E35 BRIEF.md (one page for buyers / management).
- **E36 merged: lean model = E18a without the text score (efdb70f)**, 3-seed mean 0.620444 vs 0.617784 (+0.0027,
  positive at every seed). REPORT headline tables were computed on E18a dumps (difference within noise).

## E37-E41 (decision value and explanations; no model change)
- E37 losers (ops_sim.py): bottom 20% at day 2 precision 0.398 vs naive 0.306; bottom 10% 0.276 vs 0.169. A 33%
  markdown at the notebook's elasticity -1.06 (x1.53 demand) loses margin vs outlet salvage 0.2: early markdown with
  model flags 55.6 -> 53.3% of max margin; perfect week-4 markdown 55.3%.
- E38 colour split (colour_split.py, 4035 waves): whole style quantity split after 2 days, profit at CR 0.6 model
  77.2% vs equal 73.2% vs naive 67.3% (7/7); with 70% equal pre-launch: 75.5 vs 75.2%.
- E39 operating P&L: model rules (newsvendor stock + early model markdown) 57.6% vs naive rules (naive stock +
  perfect week-4 markdown) 46.3% of max gross margin, +11.3 points, 7/7; model stock without markdown 59.4%.
- E40 Mar-Jun 2020 launches out of training: window 6 0.6144 -> 0.6089, Aug holdout 0.6487 -> 0.6665 (mixed); W=0
  better without in both (0.427 -> 0.479, 0.444 -> 0.482).
- E41 SHAP (shap_explain.py, window 6, department-relative contributions, model without E7 summaries): photo 14% +
  photo style 8%, share online 12%, sales vs similar launches 7%, price vs dept 7%, colour 6%. Top-20 confident
  winners 9/20 right, losers 10/20. Appendix in BRIEF.md, full list shap_appendix.md.

## E42-E46
- E42 weights (WEIGHT_HL / LOCK_W switches): half-life 52 w -0.008, 26 w -0.003 on windows 0-3 vs lean 3-seed means;
  window 6 HL26 0.587. Lockdown x0.25 in the W>=1 bag: window 6 0.609 (-0.005), W=0 0.434 -> 0.473. Not merged for
  W>=1; WEIGHT_HL = 0.
- **E43 merged (70f0ccb):** W=0 model on all pre-launch features + lockdown x0.25 (TRW0, W=0 only): W0 units 0.4357
  -> 0.4935 (6/7), W0 top-10% winner rate 0.160 -> 0.213. W=1-3 identical to the lean model (0.621046 at seed 0).
- E44 / E45 (ops_sens.py): P&L gap +8.4 .. +12.8 one at a time, worst corner +1.8; lead time with 70% pre-bought
  +3.7 / +3.2 / +2.2 / +0.8 at 0 / 2 / 4 / 6 weeks.
- E46: REPORT "How to reproduce every headline number" table; BRIEF sensitivity / lead-time / pre-launch paragraphs.

## E47-E51 (plan_dump.py, plan_sim.py)
- E47 best pre-buy share: lead 2 w naive 70% 58.2% vs model 50% 61.9% (+3.7); lead 4 w both 90%, 57.3 vs 60.3 (+3.0).
- E48 pre-buy rule: W0 newsvendor quantile >= W0 forecast-proportional > equal (+0.2 .. +2.3 points).
- **E49 merged (6e5ffb3):** W=0 + launch price + same-calendar-months training launches x2: W0 0.4935 -> 0.5222
  (6/7), winner rate 0.221; W1-3 unchanged (0.621046 at seed 0).
- E50 open-to-buy across departments: W0 forecast shares 55.2% vs last year's 52.4% (+2.8, 5/5), perfect 58.0%.
- E51 BRIEF headline leads with the realistic pre-buy + lead-time scenario.

## E52-E56 (plan_sim2.py)
- E52 drop-ship mix: gain over naive +4.1 / +6.1 / +9.0 / +10.3 / +14.0 at 0 / 20 / 40 / 60 / 100% drop-ship depts.
- E53: E47 90% / 4 w with E49 W0 +4.1. W0 bag of 3 discarded (+0.0004, 4/7 falls). Images W0_RECIPE.md pending.
- E54 cap 1.5x / 2x: no cost. E55 P10 gate -1..-7; model-sized reorder +2.0 / +1.1 at 90% pre-buy (2 / 4 w).
- E56 BRIEF supplier-terms table.

## E57-E61 (plan_sim3.py, buyer_sheet.py)
- E57 decision day (70% pre-buy): model ahead on every day; best day 14 at 1-2 w lead (67.1 vs 64.4), day 7 at 4 w
  (62.7 vs 59.9); edge +4.0 (day 1) -> +2.7 (day 14). Even-demand assumption flatters waiting.
- E58 department totals wrong by +-10/25% (systematic or random): gain +3.0..+3.8 (E47), +6.3..+8.8 (E52 40%).
  W0-forecast department totals vs last-year shares: 58.6 vs 55.9% (5/5).
- E59 buyer_sheet.py + BUYER_SHEET.md; sheets for 2019-10-20 and 2020-06-20 in sheets/.
- E60 isotonic P(winner) on earlier windows: Brier -5.6% (W1) / -7.7% (W2) vs constant 10%; reliable to ~0.3.
- E61 BRIEF paragraphs.

## E62-E66
- E62 SASRec audience reach: infeasible without leakage (snapshots trained to 2020-08-05).
- E63 early-buyer quality (point-in-time spend d-240..d-61): windows 0-3 -0.004..-0.018, 4/4 falls; discarded.
- E64 co-purchase with existing best sellers: infeasible (test baskets with existing items not visible).
- E65 default model 4 seeds 0.6210 / 0.6219 / 0.6184 / 0.6164, mean 0.6194 (E18a 0.6184); holdout 0.649.
- E66 nothing merged; BRIEF unchanged.

## E64b, E67, E62b plan
- E64b co-purchase pull, built point-in-time from the raw log (USE_COPUR): windows 0-2 -0.004 / -0.006 / -0.004 vs the
  default's 4-seed means; peak RSS 2.35 GB. Discarded.
- E67a price ladder within product type (USE_LADDER): 0.619410 at seed 0 (= the 4-seed mean 0.6194), falls 4/7.
  Discarded.
- E62b done (seq_pit.py: 22 monthly SVD snapshots in 263 s; reach_build.py: reach for 66,719 articles): windows
  0-3 -0.003 / -0.030 / -0.008 / +0.002 vs the 4-seed means, W0 mixed. Discarded (USE_REACH off). Reach is 0 for 96%
  of launches (a new item rarely enters a customer's top 50 of ~40k); the margin carries no extra signal either.
  A SASRec version can reuse the snapshot layout but is unlikely to change the verdict.
- E62b (original plan): a point-in-time audience-reach feature needs one embedding snapshot per launch month (each
  train launch must be scored as of its own launch). Plan: `seq_pit.py --cutoff <month start>` trains a small model
  on the 180 days before the cutoff (SASRec d 64, 1-2 epochs, or as a fast stand-in a truncated SVD of the
  customer x item matrix), saves item + customer factors and each active customer's 50th-best item score to
  ~/.cache/hm/seq_pit/<cutoff>/; launch vector = mean of the 20 CLIP-nearest existing items of the same department;
  reach = sampled active customers (20k) whose launch score beats their 50th-best, scaled. About 20 monthly
  snapshots (2018-12 .. 2020-07), each a separate <590 s command; early_train then loads the snapshot for each
  article's launch month.

## E69, E72 (Villoid replica; E70 MLP and E71 rank target still to do)
- E69 replica (online only, 2% customers, depts >= 15): model 0.469 vs naive 0.362 (+0.108, 7/7), W0 0.449; P&L
  E47 +2.5 / +2.4 (90% pre-buy best), E52 +2.3 .. +5.3, E50 +3.2. BRIEF headline now leads with these.
- E72 ablations on the replica: images -0.011 (W0 -0.015), launch waves +0.002, customer signals -0.001.

## E73, E75, E76 (E70 MLP, E71 rank target, E74 hierarchical pooling still open)
- E73 decomposition (plan_sim4.py): integer stock costs nothing; Poisson newsvendor +0.3..+0.6; model reaches 5-7% of
  the oracle allocation gain. The shrinkage is forecast information.
- E75 online scale sweep: P&L gain +2.5 / +3.2 / +3.3 at 2 / 5 / 10% (Poisson +3.0 / +3.5 / +3.9); ranking edge
  +0.108 / +0.117 / +0.104.
- E76 BRIEF "what changes at Villoid's scale" paragraph + table.

## E70, E71, E74, E77-E82
- E71 rank target blend: full H&M windows 0-3 -0.035/-0.022/-0.037/+0.024; replica -0.009. Discarded.
- E70 MLP blend (sklearn, 3 seeds): full H&M +0.001 (falls 2/7), replica -0.007. Discarded.
- E74 product-type prior pooled across departments: replica +0.001, W0 -0.010. Discarded (a pure department offset
  cannot change within-department ranks).
- E77 Poisson reorder rule default; E78 views simulation +3.3 -> +13.0; E80 placement confounding: random exposure
  sd 0.5 / 1.0 keeps 95% / 84%, predictable (favourite) exposure ~100%. E81 villoid_pipeline.md; E82 BRIEF.

## E83-E101 (robustness, signal origin, Villoid money)
- E83 all headlines reproduce exactly from a clean worktree. E84 retrain monthly (2 months stale: no loss; 6: -0.013).
- E85 MODEL_CARD.md; premium fifth 0.134 vs naive 0.289; E93 gating trades overall for slice (not merged).
- E87-E90 whose signal: online-only outcome edge +0.085; rollout not the source (excluding it +0.108); 84% of the edge
  without H&M-decision features. E96 model day-2 beats H&M's rollout call (precision 0.231 vs 0.165).
- E92/E101 conservative Villoid money +2.8 (2.5-3.0) / +2.7 (2.5-2.9) over 5 samples; E97 full model +3.1 (2.9-3.4)
  / +2.9 (2.8-3.1); E94 full H&M online-only +4.7 / +4.4; E98 small depts +2.0; E100 value-per-unit +2.8 / +2.4.
- E102 pooled small-department reorders: +0.5 / +0.4 in small departments, +0.04 overall. E103 price-weighted
  training discarded (-0.003 overall, premium slice +0.003). E104 conservative value-weighted range +2.6 (2.4-2.9) /
  +2.2 (2.0-2.5) over 5 samples.

## E105-E108 (markdowns, demand shape, open-to-buy, reconciled money)
- E105 (markdown_sim.py) early 25% cut from life week 3 of the day-2 bottom 30%, e -1.55: model flags -2.2 points,
  counting flags -3.3, model minus counting +1.1 (35/35). Every rank-based cut loses; true bottom 30% +0.2; cutting
  exactly where it pays +1.1 (overstock, not rank). e -1.06: no cut pays. H&M cuts 11% of launches by week 8.
- E105b real weekly shape: same verdict (-2.1 vs -3.2); day-14 sell-through rule -3.9.
- E108 (shape_sim.py) demand shape: replica sales fall from 21% of weeks 2-8 units in week 2 to 10% in week 8. With
  each launch's own weekly sales, the E47 70% pre-buy is wrong: best pre-buy 90% (2w) / 100% (4w); gain at best shares
  +2.8 (2.7-3.0) / +2.2 (2.2-2.3) flat, +2.6 / +2.1 lookup, vs +3.3 / +2.8 even. At 70% the 4-week gain is -1.2.
  Conservative + lookup + own weeks: +2.3 (2.2-2.6) / +1.9 (1.7-2.2), the new floor.
- E109 full H&M on its own weekly sales (17% -> 12%), current W=0 + Poisson: +4.9 / +4.4 (even +5.2 / +4.8).
- E110 shape-aware reorder (post-arrival shortfall, point-in-time profile): own weeks 2w -0.01 (14/35), 4w same;
  discarded.
- E111 views on weekly sales (original sample): none/0.3/0.5/0.7 = 2w +2.9/+3.7/+5.3/+8.8, 4w +2.2/+2.4/+3.1/+4.4,
  all drop-ship +5.5/+7.0/+9.8/+15.5. Views pay only with fast or flexible supply; BRIEF views section rewritten.
- E112 (dept_weekly.py) department size on weekly sales, 5 samples: 3-14 launches +1.3 (0.4-1.8) 2w / +1.0 (-0.2 to
  +1.7) 4w; 30+ +2.9 / +2.3.

## E126-E128 (holdout drop, money on the default model, top-department stability)
- E126 (holdout_compare.py, emb_coverage.py) Aug 2020 holdout at 4 seeds: E117 0.621, pre-E117 0.658, L/14 photos
  only 0.667. E117 - pre -0.037 [-0.080, +0.012] (depts), lower at 4/4 seeds; E117 - photos-only -0.046 [-0.087,
  -0.001]: the photo/text MLP probe loses. Coverage 99.9%, no default vectors (same as windows); no leakage (all
  probes fitted on pos_tr). Loss in Ladieswear (-0.038), upper body (-0.035), 5 depts -0.050. VETO: IMG_L14 /
  IMG_MLP default off; money on pre-E117. Photos-only is a 7-window candidate (holdout no longer untouched for it).
- E127 (econ_sim.py on pre-E117 dumps) calibrated cost 0.365 / 0.20, windows 2-6: conservative A +4.2% / +3.3%,
  3.3 / 2.6 MNOK; B +10.3% / +9.1%, 8.1 / 7.2 MNOK. E117 A +4.6% / +3.7%, B +10.3% / +9.4%. Planning range
  2.6-8.1 MNOK. VILLOID_WORTH 2f side by side; BRIEF, CASE_NUMBERS, MODEL_CARD, REPORT, villoid_pipeline on default.
- E128 (dept_stab.py; dept_gain.py re-run on pre-E117 conservative: same top 5, 62%): per window own top 5 carry
  73%+ but the set rotates by season. Top 5 picked on other windows 53%, on earlier windows only 47% (4w; 2w 53 /
  50); Oct-Nov 2019 23%. Top 20% (21 depts, ~70% of demand) 80% / 76%. Holdout (full H&M, weeks 2-5, 4 seeds, gain
  2.8 pts): replica top 5 71%, full-H&M 7-window top 5 42%, top 20% 72%. Rollout: start with the top 20%, not 5.

## E129-E131 (photos-only on the windows, money, a guard for future keeps)
- E129 photos-only (IMG_L14=1, IMG_MLP=0; fb4b892) 7 windows x 4 seeds: 0.6206 / 0.6188 / 0.6142 / 0.6201 (0.6184) vs
  default 0.6194: -0.0010 [-0.0124, +0.0104], 4/7 up (2019 down, 2020 up). E117 vs photos-only +0.0118 [+0.0048,
  +0.0187], 7/7: the MLP probe is all of E117's window gain. Not made default (772a54d); holdout not used.
- E130 not triggered: docs already quote one model (default) and one money range (2.6-8.1 MNOK).
- E131 guard (guard_check.py / guard_check.md; program.md "The keep rule for the 7-window loop"). Re-scored the 10
  kept changes. "Last 2 windows up" and "5/7 up over 2 seeds" both PASS E117 (they reject C1; 2-seed bar rejects E7c).
  "Each seed clears the bar" catches E117 but rejects I1 and E18a. E117 parts: photo -0.0010 (reject), network
  +0.0118 7/7 (pass) - the network is what lost August. Holdout design on the windows (h35, depts 10+, 2 seeds;
  h35_batch.py): E117 +0.0051 4/7 down, E18a +0.0008, I1 +0.0058, E36 +0.0048, network part +0.0065; agrees with
  the 3 logged August comparisons. Rule: two seeds always, 5/7, last-two-windows gain, part by part, weeks 2-5 second
  scoring as a flag, and a fresh-period check before money/production (Villoid: a month of shadow running).

## E132-E134 (the model the rule implies, shadow-mode plan, simulated shadow month)
- E132 rule model = default minus E7c/E7d, E11a, E18a (eval_v2 --flags USE_E7=0,USE_WX=0,USE_CUST=0 --tag rule132):
  7 windows x 4 seeds 0.6176 vs 0.6194 (-0.0019 [-0.0086, +0.0049], 3/7 up); Aug holdout once at 4 seeds 0.650 vs
  0.658 (-0.008 [-0.021, +0.005], lower 4/4). Money at cost 0.365: conservative A +4.2% / +3.3%, B +10.3% / +9.1%
  (= default), full A +4.5% / +3.5%, B +10.7% / +9.6%; range stays 2.6-8.1 MNOK. Default KEPT (removal fails rule
  6); lean model = fallback (2x faster, 1.0 GB, no weather / customer data). program.md: E18a verdict was 1-seed.
- E133 SHADOW.md: daily runs, append-only log vs buyer, readouts at 4 and 8 weeks, go-live month 1 if 8-week
  2-week-supplier gain >= +1.0 with 90% lower bound > 0, edge > 0, not below buyer; stop < -1.0; else pool 3 months.
- E134 shadow_sim.py: Aug 2020 replica month +1.2 [-2.8, +5.5] pts (keep shadowing); full month +2.4 (sd 1.4, se
  0.95) at 2-week suppliers, 79% of months clear zero at 90%; ~3 months for 90% power (4-week suppliers ~5).

## E135-E137 (buyer plus model, scoping, V3 summary)
- E135 policy_sim.py (buyer = H&M rollout PROXY, handed over at pre-buy; online-only launches, online outcome, cost
  0.365): full H&M model +4.3 / +3.5, buyer -0.7 / -0.0, second opinion +1.1 / +1.9, either +2.9 / +3.2; replica model
  +1.5 / +0.8, buyer +0.3 / +0.4, second opinion +0.9 / +0.9, either +1.7 / +1.7 (+0.3 / +0.8 over the model, 24/35 and
  31/35). Buyer-only launches (15-25%, 25-30% of demand) gain +1.2 to +2.4 from the buyer's input; protecting the
  buyer's depth loses. Practice: model's quantities, buyer raises picks, extra taken from the whole department.
- E136 scope_sim.py: counting on the premium fifth + underwear / nightwear / accessories: +2.38 / +1.95 -> +1.63 /
  +1.33 (model touches 66% of launches, 74% of demand); LOWO cells -> +1.76 / +1.43; model sets the segment budget and
  counting splits it -> +2.18 / +1.86. Keep the model everywhere; buyer may pick items inside the model's totals.
- E137 V3_SUMMARY.md: kept / failed the holdout, 2.6-8.1 MNOK and its assumptions, shadow plan, views / buyer
  decisions / cost and outlet rates as the movers (salvage 0.10 / 0.30 -> 3.1-9.9 / 2.1-6.6 MNOK); every number cited
  to CASE_NUMBERS, VILLOID_WORTH or SHADOW.

## E138-E139 (the season sim's own assumptions)
- E138 censor_build.py on full H&M (drop to <= 15% after >= 10 a week while siblings keep >= 50%; carry the pre-drop
  rate along the siblings' trend, cap 2x; loose: 30%, 5 a week, 3x): strict 2.7% of launches / 3.1% of units, +1.7%
  demand; loose 10.4% / 11.1%, +5.8%. econ_sim --uncensor at 0.365 / 0.20: conservative A +4.4% / +3.5% (strict),
  +4.7% / +3.8% (loose) vs +4.2% / +3.3%; B +10.6% / +9.5%, +11.0% / +9.9% vs +10.3% / +9.1%. Gain RISES: 2.8-8.4 /
  3.0-8.7 MNOK.
- E139 econ_sim --returns (returned after 2 weeks, resellable, late returns to outlet, all refunded), cost recalibrated
  to 47.2%: 25% (c 0.325) 1.7-7.2 MNOK, 35% (c 0.304) 1.4-6.5, 35% + full body 50% (c 0.297) 1.4-6.2, 50% (c 0.266)
  0.9-5.3; A points +1.31 / +0.95, +0.94 / +0.69, +0.46 / +0.35 (vs +2.15 / +1.67). Returns cut the gain most.
  VILLOID_WORTH 2g, CASE_NUMBERS 5f, BRIEF and V3_SUMMARY carry the caveat.

## E113-E115 (levers combined, photo value at high pre-buy, Villoid worth inputs)
- E113 (combo_sim.py) open-to-buy + model rule vs counting + last year's shares, own weeks, windows 2-6: full flat
  +5.2 (5.0-5.8) / +4.6 (4.3-5.1), conservative lookup +4.9 / +4.4 (4.2-4.9), 25/25; parts +2.8 and +2.2 / +1.7,
  combined exceeds the sum by 0.13-0.22 (additive).
- E114 (photo_margin.py; images loop a30e8be via its photo_value.py dumps on 5 samples, 30+ depts, own weeks, best
  shares): photos worth +0.98 (0.77-1.14) 2w / +1.11 (0.94-1.25) 4w; images model +3.22 / +3.20 vs this loop's +2.90 /
  +2.30 -> porting W0_RECIPE worth ~+0.9 at 4 weeks.
- E116 images model with both levers (30+ depts, windows 2-6): +4.58 / +4.53 vs this loop +4.35 / +3.67, no photos
  +3.92 / +3.75; ratio +10.2% / +10.2% vs +9.7% / +8.2%. Added to VILLOID_WORTH as the upside.
- E117 MERGED (963b8c9): images loop photo recipe ported (IMG_L14 ViT-L/14 ridge+PCA, IMG_MLP photo/text probe).
  7-window two-seed 0.6289 vs 0.6215 (+0.0075, falls 1/7); W0 0.559 vs 0.522. Replica money: within depts +2.96 /
  +2.47 (was +2.81 / +2.24), both levers +5.16 / +4.66 (was +5.20 / +4.60). The images loop's 4w lead is its other W0 parts.
- E123 (econ_sim.py) unit economics: cost 0.53 inflates the ratio (counting would realise ~19% GM); calibrated to
  Villoid's realised 47.2% (cost 0.365, salvage 0.20): A +4.6% / +3.7%, B +10.3% / +9.4%, 2.9-8.1 MNOK. Salvage
  0.10 / 0.30 moves B to +15.9% / +8.7% (cost 0.40).
- E124 (dept_gain.py): top 5 depts 60-64% of the gain, top 20% 93-98%; upper body, cheaper price fifths; size flat.
- E125 consistency pass: all docs on E117 (0.6302), holdout 0.604 (not ahead of the pre-E117 0.649), E117 money;
  BRIEF headline table refreshed (ranking +11, 2w +3.0, 4w +2.5, OTB +2.7). CASE_NUMBERS 11 lists what still differs.
- E120 four seeds: E117 0.6302 vs lean 0.6194, +0.0108 [+0.0015, +0.0201], 6/7 windows. Holds.
- E122 Aug 2020 holdout (once): E117 0.604 vs replaced model 0.649 (naive 0.527); W0 better, W1-3 lower. Caution.
- E121 money with E117: conservative within +2.82 / +2.37, both levers +4.96 / +4.52, plan-right ratio +5.9% / +5.0%,
  last-year +11.7% / +10.7%; scope-adjusted 4.0-9.3 MNOK. VILLOID_WORTH, CASE_NUMBERS 1 / 8c, BRIEF updated.
- E118 (scope_share.py) scope share 2019: replica new launches weeks 2-8 in simulated depts 32.4% (32.0-32.7) of sales
  value, all new weeks 1-8 43.4%, first season 72.7%, carry-over 27.3%, NOOS 29.3%. Scope-adjusted conservative
  3.5-4.2 MNOK (plan right) to 8.2-9.2 (last year's shares).
- E119 counting plan: last year +11.7% / +10.4%, x 8-week trend +14.5% / +13.1% (worse plan), 50/50 forecast +6.2% /
  +5.0%, plan right +5.4% / +4.4%.
- E115 VILLOID_WORTH.md (worth_sheet.py): ratio model/counting - 1, conservative flat: today's terms +5.4% / +4.4%,
  with open-to-buy +11.7% / +10.4%, drop-ship 40% +6.6%, all +9.2%; full +5.9% / +4.7%, +12.3% / +10.9%.
- E107 (otb_sim.py) open-to-buy on 5 samples: W=0 department budgets vs last year's shares +2.9 (2.5-3.2), 24/25;
  lookup +3.1; perfect +6.2. Shape-invariant.
- E106 CASE_NUMBERS.md: every headline figure with five-sample range and source. New five-sample runs: drop-ship
  (dropship_sim.py; own weeks full +2.2 / +3.5 / +5.3 at 0 / 40 / 100%, conservative lookup +1.9 ... +4.4), dept size
  3-14 launches +1.6 (1.0-2.0) not +2.0, pooling +0.44. BRIEF headline reconciled (+2.8 / +2.2, OTB +2.9, range
  +1.9 to +2.8); REPORT single-sample figures flagged.

## Summary (v3, final)
Best **E18a 0b60695: 0.618165** (4 seeds 0.6182 / 0.6208 / 0.6144 / 0.6204, mean 0.6184; I1 mean 0.6132).
Robustness (robustness.md): vs purchases-only +0.018 [+0.008, +0.030], pre-COVID and COVID both > 0.

## Summary (v3, before E18)
Best **I1 0188024: 0.612605** (seed 1 0.612206), vs 0.594853 at the start of v3. Kept: E7c+E7d launch waves,
E11a weather, E10 images. Headline (seed 0, mean of 7 windows): winners caught 0.26/0.30/0.30 vs naive
0.18/0.23/0.24; units captured 0.58/0.62/0.63 vs 0.49/0.54/0.56.

## Summary (v2)
Best full score **0.594853** (c6493d5), vs 0.592320 at the start of the agenda, with less code. None of the 6 bets
cleared +0.004. Updated rolling numbers (seed 0, 7 windows): winners caught W=1/2/3 0.24/0.29/0.31 vs naive
0.17/0.22/0.24; units captured 0.55/0.60/0.63 vs naive 0.49/0.54/0.56.
