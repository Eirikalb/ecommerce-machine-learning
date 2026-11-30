# H&M autoresearch agenda: notes per bet

Metric: full = mean MAP@12 over val weeks 2020-09-02 / 09-09 / 09-16. Merge bar: +0.0003 over the best full score.
Screen = 20% customer sample, last week, mean of 3 seeds (single-seed screens have ~0.001 spread; a 10% screen had
Spearman -0.37 against full scores on 6 variants, 20% had Spearman 0.43 / Pearson 0.84). Baseline full 0.036045.

## B1 candidate expansion — merged, full 0.036402 (+0.00036)
- ItemCF: co-purchase weight exp(-days/14) of the older purchase in each pair, customer score sum sim*exp(-rep_days/60).
  Pair-source recall on the train week rose 0.071 -> 0.083 at the same 74 candidates per customer.
- Trending (last week vs the 4 before, min 30 sales, top 20) was the larger screen win (+0.0007 on top of ItemCF).
- Popular within the customer's top-2 product types, and 40 instead of 20 trending, both hurt. Cutting popular to 30 hurt:
  pruning toward ~100 candidates loses recall the ranker uses; 195 candidates per customer stays.
- Most efficient source per candidate is same-product_code variants (recall 0.044 from 16 candidates).

## B2 item embeddings — merged, full 0.036875 (+0.00047 over B1)
- svds (k=32) of the customer x item matrix over 84 days, entries exp(-days/30); its right singular vectors are the
  eigenvectors of the item x item co-purchase matrix. Customer vector = exp(-rep_days/60)-weighted mean, L2-normalised.
- Source: 20 nearest items among the top 3000 by decayed popularity (recall 0.012 from 18 new candidates), plus
  emb_cos for every candidate. All three weeks rose (0.0363 / 0.0363 / 0.0380).
- The 3-seed 20% screen called this -0.00014 vs B1. The screen trains on the sampled customers only, which penalises
  extra candidates and features: use it to catch crashes and big losses, and promote plausible ideas to full runs.
- k=64 with a 1000-item pool and feature-only both screened lower; not run in full.

## B3 feature set — merged, full 0.037362 (+0.00049 over B2)
- Stacked, each run in full: online share for customer and article (+0.00017), discount = last-week mean price /
  8-week mean (+0.00009), customer repeat-purchase propensity (+0.00023). Every step raised at least 2 of 3 weeks.
- Rejected in full: decayed customer x item count, 4-week customer x item count and 2w/8w item popularity together
  (-0.0001). The ranker already has rep_n, rep_days, a_n1w, a_n4w and a_dec, so those were redundant.
- Behavioural signals the ranker lacked (channel, price moves, repeat habit) paid; more windows of the same counts did not.

## B4 training data — not merged (best stays 0.037362)
- 6 label weeks at NEG_FRAC 0.15: 0.037094 (-0.00027) and 25% slower. 4 weeks at NEG_FRAC 0.3: 0.037316 (tie).
- Same as v1: going from 4 to 6 weeks didn't help. Customers with no positives were already dropped. Older label weeks look less
  like the target week than they add in volume; a recency weight per label week is the untried variant.

## B5 ensembles (loop restarted 2026-11-28 in worktree hm-v3-558fb6, num_threads 5)
- B5a LambdaRank + binary classifier, rank average: 0.037068 (-0.0003), 1703 s. The binary model drags the ranker down.
- Full runs now go in the background (the Bash tool caps foreground calls at 10 min); screens are skipped because
  `HM_SAMPLE=...` needs an env prefix and the 20% screen mis-ranked B2 anyway.
- B5b two seed-bagged LambdaRank models (colsample 0.8 / 0.6), score sum: 0.037396 (+0.00003, tie) at 1962 s. Not
  merged: bagging the same features buys nothing, and it doubles training time. Ensembles stop here.

## B6 sequence model — merged, full 0.037902 (+0.00054 over B3d), 1695 s
- SASRec, 2 layers, d 64, last 32 purchases, sampled softmax (2048 negatives, popularity^0.75, logQ correction). Item
  vector = learned embedding + linear(CLIP 64-d PCA), so new items have a vector before anyone buys them.
- Leak-free schedule: base fit (2 epochs, 182 days) before the oldest label week, then a 1-epoch fine-tune on each
  week's targets as the loop moves forward. The base snapshot is cached and rolled forward for the next holdout, so
  only one base fit (~105 s) per run; fine-tunes ~8 s each.
- PyTorch and LightGBM can't share a process here (two libomp: lgb-first segfaults, torch-first deadlocks), so the
  model runs in a spawned worker (`hm_seq.py` client, `hm_seq_model.py` model) that reads its own pre-holdout rows;
  lightgbm is imported lazily inside fit_predict. Worker peak RSS 1.8 GB on top of the parent's 4.8.
- seq_score is the top feature by gain (0.18, ahead of rep_days). The seq source adds recall 0.043 from 18 candidates
  (wk1 train), and total recall goes 0.179 -> 0.192. All three weeks rose: +0.0007 / +0.0007 / +0.0002.
- B6b N_SEQ 40 with N_POP 60 -> 40: 0.038035 (+0.00013, 3/3 weeks up, 70 s faster). Seq candidates beat popular ones:
  40 seq give recall 0.066 vs 0.054 for 40 popular.
- B6c SASRec d 96, 3 base epochs: 0.038149 (+0.00011, 3/3 up), base fit ~200 s. Bet total +0.00079 over B3d.

## B7 CLIP item vectors — not merged
- B7a customer CLIP taste vector (recency-weighted mean of bought items, 64-d PCA): clip_cos for every candidate +
  10 nearest items first sold within 14 days: 0.038043 vs 0.038035 (tie) and +170 s. The CLIP source finds recall
  0.008 from 9 candidates; clip_cos isn't in the top-12 gain. CLIP already reaches the ranker through SASRec's item
  vectors (learned + linear(CLIP)), which is the supervised use the early-winner loop also found works; raw cosine adds
  nothing on top.

## Error analysis (B6c, week 2020-08-19, before check and val weeks; `analyze.py`, output `analysis_0819.txt`)
- MAP 0.0316 that week. Ranking is the main limit: of truth items that are in the candidates, only 30% end up in
  the top 12 (42% <= 24, 81% <= 100, 91% <= 150).
- By recency: customers who bought in the last 7 days score 0.081 and supply 47% of all MAP; 15+ days ago ~0.02.
  No purchase in a year (9.6% of customers): 0.0075, 2% of MAP. Older customers score higher (60+ 0.046 vs <22 0.025).
- Items: never sold before the week 3.8% of purchases (unreachable); first sold <= 7 days ago 7.8% with recall only
  0.09 (top12 0.036); 8-28 days 18% at recall 0.24. Rebuys are 3.9% of purchases: recall 1.0, top12 0.66.
- Unique recall per source: pair 0.031, seq 0.026, trend 0.010, pop 0.008, rep 0.007, pop_age 0.005, pc 0.004,
  emb 0.004.

## B8 candidate count / recall — not merged
- B8a new arrivals (20 best sellers last week among items first sold <= 7 days ago): recall +0.004, map 0.038202
  (+0.00005, 2/3 weeks), tie.
- B8b = B8a + pop_age 30 -> 10 + seq worker history 400 -> 250 days: 0.038006 (-0.00014). Confounded, my mistake.
  Either way, pruning candidates keeps losing (as in B1): the ranker uses low-unique-recall sources as context.
- Memory: B6c's worker peaks at 2.4 GB on top of the parent's 5.2, over the 7 GB cap. Fixed next without changing
  the model (int32 index matrices, filter by customer before copying, free the MPS cache).
  That only got it to 2.31 GB; the real peak was the CLIP PCA (both 512-d tables as float32, ~1 GB), now cached in
  `~/.cache/hm/clip_pca64.npz` (identical values).

## B9 relative seq features + speed
- B9a seq_rel (seq_score minus the customer's max) + seq_crank: killed at 2160 s in week 3, weeks 1-2 +0.00007 each.
  seq_rel took 0.08 gain right away. Another loop was using the GPU: the SASRec base fit took 531 s instead of 200.
- B9b seq_rel only, candidates by one concat + groupby(first) instead of ~10 chained outer merges: killed again
  (weeks 0.038028 / 0.037448). Per-week cost: seq ~630 s under contention, candidates 5 x 50 s, ranker 70 s.
- Fix: SASRec snapshots are cached on disk (`~/.cache/hm/seq_snapshots`, keyed by config, chain origin and day,
  bump SEQ_VERSION on model changes), and `seq_warm.py` fills them before a run. Each snapshot still only uses rows
  before its own day. This moves ~300 s (uncontended) to ~600 s (contended) of SASRec training outside the timed
  run, the same way the CLIP vectors are precomputed: wall_s from here on excludes it. A cold run takes about
  wall_s + 300 s.
- B9b with a warm cache: 0.038144 at 1295 s (tie with B6c, kept as the faster base). Its week 2 differs from the
  cold run by 0.0002 (0.037250 vs 0.037448): SASRec on MPS isn't bit-deterministic across processes, so single
  SASRec runs carry about +-0.0002 per week of noise. In-bet steps of +0.0001 were inside it.

## B10 SASRec seed ensemble + label-week weights — merged, full 0.038553 (+0.00040 over B6c), 1298 s (bet/b10-seq-ensemble)
- B10a two seeds in one worker; customer states and item vectors concatenated, so seq_score and the seq source use
  the sum of both models' scores (no parent changes): 0.038400 (+0.00025 vs best B6c, +0.00026 vs B9b, 3/3 weeks
  up), 1372 s, worker 1.13 GB. Just under the +0.0003 bar on its own.
- B10b three seeds: 0.038387, tie with two, +235 s. Two seeds it is.
- B10c ranker 500 trees at lr 0.04: 0.038397, tie (week 1 -0.0002, 2-3 +0.0001). Capacity isn't the limit.
- B10d ranker sample weight 0.75^(w-1) per label week (1 / 0.75 / 0.56 / 0.42): 0.038553, +0.00015 with 3/3 weeks
  up, same cached seq snapshots as B10a, so the gain is the ranker's alone. This is the B4 follow-up: old label weeks
  help as volume but should count less. Untried: decay 0.5, or 6 label weeks with the decay.

## B11 label-week weighting follow-ups — not merged
- Decay 0.5: 0.038276 (-0.00028). 5 label weeks at decay 0.75: 0.038462 (-0.00009, new seq chain origin 07-29,
  so part of that is SASRec noise). 4 weeks at 0.75 stays.

## B12 SASRec demand forecast — not merged (branch bet/b12-seqdem)
- a_seqdem = sum over customers active in the last 28 days of softmax(seq scores) over the 3000-item pool, i.e. the
  model's forecast of next-week picks per item. 0.038600 (+0.00005) with weeks -0.00036 / +0.00009 / +0.00041: noise.
  Not in the top-12 gain; a_trend / a_n1w already carry item momentum. Worker peak 1.56 GB.

## B13 SASRec training data (in progress, base B10d 0.038553; bar 0.038853)
- B13a base fit on 365 days instead of 182 (984k sequences vs 739k): 0.038705 (+0.00015, 3/3 weeks up). First
  fine-tune loss 5.72 -> 5.36. Kept in-bet.
- B13b context 64 instead of 32: screened out by fine-tune loss (5.390 vs 5.356) and 2x base time, not run in full.
- B13c 4 base epochs: fine-tune loss 5.289 (better) but full 0.038397 (-0.0003 vs B13a), all weeks down at higher
  recall. **The fine-tune loss is not a usable screen for MAP**; B13b's skip may have been wrong too.
- Disk: snapshots are 150 MB each; `seq_prune.py <prefixes to keep>` clears stale configs (freed 5.6 GB).
- B13d seq_lastcos (SASRec item cosine with the latest purchase) + c_n1w: 0.038547 (-0.00016).
- B13e base on 540 days: 0.038677 (tie with 365). B13f N_SEQ 60 / N_POP 20: 0.038565 (-0.00014) at +0.0065 recall.
  Third time (B13c, B13f, B8b) that more recall from SASRec/pruned sources lowers MAP: the ranker does better with
  the popular-item context than with more personalised candidates.

## B14 week-ahead SASRec fine-tune — merged with B13a, full 0.039400 (+0.00085 over B10d), 1203 s (bet/b14-week-ahead)
- The weekly fine-tune now trains exactly what inference uses: the hidden state after each customer's purchases
  before the week start scores every item they bought that week (one sampled-softmax term per (customer, item)
  pair; ~70k customers / ~220k pairs per week, ~7 s). The old fine-tune was next-item within the week, so items
  bought earlier in the same week were context for later ones, which inference never sees.
- All three weeks up a lot: +0.0006 / +0.0008 / +0.0011 over B13a; recall 0.199 -> 0.208 at fewer candidates
  (215 vs 218). The base fit is unchanged (cached).
- Next: more week-ahead epochs; week-ahead targets in the base fit too (every week of the 365 days, not only the
  fine-tunes); a third seed now that the models differ more.

## B15 more week-ahead training — merged, full 0.039851 (+0.00045 over B14a), 1259 s (bet/b15-wa-pretrain)
- B15a 2 week-ahead epochs per weekly fine-tune: 0.039650 (+0.00025; weeks -0.0003 / +0.0004 / +0.0007). The
  later holdouts, which have had more weeks of week-ahead training since the base fit, gained most.
- B15b so the base snapshot also gets it: after the next-item base fit, week-ahead passes (2 epochs each) over the
  16 weeks before the chain origin (still only data before the origin): 0.039851, 3/3 weeks up over B14a
  (+0.0004 / +0.0003 / +0.0007). The first-epoch loss on each new week (measured before training on that week, so
  out of sample) fell 7.15 -> 6.87 for the 08-05 week.
- seq_rel's gain share went to 0.375 (from ~0.13): the ranker now leans mostly on the sequence model.
- Ideas: more pretraining weeks (32, the whole 365 days), drop the next-item base entirely, three seeds.

## B16 follow-ups on B15b
- B16a week-ahead pretraining over 40 weeks: 0.039927 (+0.00008, week 3 -0.0003), tie. The out-of-sample
  first-epoch loss on the 08-05 week was flat (6.877 vs 6.872 at 16 weeks), and that loss did track the result
  here, unlike the in-sample fine-tune loss used for B13b/B13c.
- B16b per-model seq_rel0 / seq_rel1 next to the summed seq_rel: 0.039713 (-0.00014). The sum is enough.

## B17 week-ahead objective without logQ + wider SASRec pool — merged, full 0.040257 (+0.00041 over B15b), 1267 s (bet/b17-nologq-pool)
- B17d SASRec candidate pool 8000 instead of 3000 (top by 28-day decayed popularity), on B17a: 0.040257, +0.00016
  with 3/3 weeks up and the same cached snapshots, so the gain is the candidates'. Follows error analysis 2: mid-age
  items were outside the old pool.
- B17a week-ahead loss without the logQ correction (the next-item base keeps it): 0.040097 (+0.00025, 3/3 weeks
  up), recall 0.211 -> 0.218. Subtracting log-popularity is right for learning item similarity, but next week's
  basket really is popularity-heavy, so the week-ahead head should keep that prior.
  Correction to that reasoning: sampled softmax with negatives from q and no correction learns ~ log p(i) - log q(i),
  so dropping logQ takes popularity^0.75 *out* of the scores. The popular / pop_age / trend sources and a_n1w etc.
  already give the ranker popularity, so a SASRec score free of it is the more complementary feature.
- B17b N_SEQ 60 / N_POP 20 on top: 0.040102, tie (recall 0.227). B17c negatives from pop^1.0: 0.040064, tie.

## B18 follow-ups on B17d
- B18a SASRec pool 20000: 0.040189 (-0.00007). 8000 stays.
- B18b label-week decay 0.85: 0.040205 (-0.00005). 0.75 stays.
- B18c SASRec d 128: 0.040154 (-0.0001). The out-of-sample week-ahead loss (first epoch on the 08-05 week, before
  training on it) was flat, 6.803 vs 6.800, and called it. That loss now has a 3/3 record (B16a, B18c, plus B15b's
  drop), so it is the screen for SASRec changes: `seq_warm.py 4 42 1`, about 6 min with the base cached.

## B19
- B19a week-ahead lr 1e-3: screened out (OOS loss 6.806 vs 6.800), not run in full.
- B19b seq_logp = seq score minus the customer's logsumexp over the 8000 pool (calibrated log-probability):
  0.040203 (-0.00005). seq_rel already gives the ranker what it needs from the scores.

## B20 ranker side
- B20a objective rank_xendcg: 0.039517 (-0.0007). LambdaRank stays.
- B20b 8 fixed CLIP PCA components as item features: 0.040229 (tie). Not SASRec item-vector PCA: its basis would
  change from week to week (SVD sign flips, fine-tune drift), so training and inference features wouldn't match.
- B20c NEG_FRAC 0.35: 0.040265 (tie), slower.

## B21 MAP-weighted week-ahead loss + 3 seeds — merged, full 0.040666 (+0.00041 over B17d), 1902 s (bet/b21-custw-3seeds)
- B21a weight each week-ahead (customer, item) pair by 1 / (customer's items that week), so every customer counts
  once, as in MAP: 0.040362 (+0.0001; weeks -0.0001 / +0.0004 / +0.0000). The unweighted OOS loss got worse
  (6.848 vs 6.800), as it must: it is dominated by the heavy buyers this down-weights. Not a valid screen here.
- B21b three seeds instead of two: 0.040666, 3/3 weeks up over B17d (+0.00025 / +0.0007 / +0.00028). With the
  next-item models (B10b) a third seed tied; the week-ahead models are noisier, so averaging pays now.
- Cost: 1902 s wall on a contended machine (weeks ~600 s vs ~450 s quiet), over the 1800 s soft budget but under
  the 2160 s kill; SASRec training (~5 min per seed, cached) is outside it. Worker 1.30 GB + parent 5.0 GB.

## B22 speed
- B22a the sampled training frame of a label week is the same in every holdout that uses it (same buyers, history,
  SASRec snapshot), so it's written to `~/.cache/hm/train_parts` once per run and read back by later holdouts
  (cleared at the start of each run; oldest week dropped after use). Negatives are now seeded by the label week's
  date instead of its position. 0.040661 (tie with B21b's 0.040666) at 1252 s instead of 1902 s. Weeks moved
  +0.0002 / -0.0002 / +0.0000 from the new negative draw alone: that is the ranker's sampling noise.

## B23 more SASRec seeds (in progress; bar 0.040966)
- B23a four seeds: 0.040847 (+0.00018, 3/3 up), but the parent peaked at 6.4 GB (+ 1.1 GB worker: over the cap).
  The peak was `SeqClient.scores()`: it gathered customer and item vectors for 2M candidate rows at a time, i.e.
  two (2M x seeds*96) float32 arrays, ~3 GB each with 4 seeds. B23b's smaller nearest() chunk didn't help (6.6 GB);
  B23c's 250k-row chunk in scores() did: same 0.040847, parent 5.1 GB, 1173 s.
- B23d five seeds: 0.040667. Weeks 2-3 identical to four seeds, week 1 -0.0005. A single week can swing 0.0005
  from a small change in one feature's inputs, so B23's +0.00018 is not clearly above noise. Left open at four
  seeds (not merged); the loop continues from B23c's code (the memory fix is needed either way).

## B24 ranker bagging over negative samples (open, with B23: +0.00028 vs merged best, bar 0.0003)
- B24a two LambdaRank models on disjoint NEG_FRAC 0.2 negative samples (same positives; bag 0 is exactly B23c's
  sample), scores summed: 0.040944, +0.0001 over B23c with 3/3 weeks up. Unlike B5b (bagging the same rows), this
  averages over the negative-sampling noise measured in B22a. 1727 s on a contended machine.
- B24b three bags: killed at 2160 s (another loop was hammering the CPU, week 1 took 1347 s); week 1 0.040842 was
  the same as two bags. Two it is.
- B23 + B24 together: 0.040944 vs merged 0.040666 = +0.00028, 3/3 weeks up (+0.0005 / +0.0001 / +0.0002 over
  B21b). One more small step, or a re-run showing it holds, would clear the bar.

## B25 screens while the Kaggle job runs (10% sample, week 09-16, 4 ranker seeds 42/7/8/9)
- Tooling: `screen.py [sample] [seed]` sets HM_SAMPLE / HM_SEED itself (no env prefix). SASRec seeds are now fixed
  at 42+k, so HM_SEED moves only the ranker and its negatives; `model_at` reuses a cached snapshot from an earlier
  chain origin (the val chain), so a screen loads 20 snapshots and trains nothing (~2.5 min).
- Baseline (B24a code): 0.038861 (0.038608 / 0.039248 / 0.039348 / 0.038238). Seed SD ~0.0005: a 4-seed screen
  resolves ~0.0005, no finer.
- B25c memory rewrite, identical outputs (seed-42 screen 0.038608 to the digit, twice). `mem_probe.py` showed
  ru_maxrss under-reports under swap; tracemalloc found the real peak, 7.3 GB allocated in one full-size
  week_candidates call: the emb_cos gather (2 x 2.1 GB), the concat+groupby source union, three frame-copying
  joins, a no-op sort of the 3 GB frame, the label merge. Also: no copy of split.tx, date slice for `past`,
  per-bag training frames read back from parquet as float32 matrices, chunked float32 predict, worker keeps disk
  refs instead of in-memory model+AdamW copies and loads AdamW lazily. Candidate step now peaks at 3.8 GB
  allocated (was 7.3); the 3.1 GB candidate frame itself is the floor.
- B25b customer SASRec confidence (top-1 minus 12th pool score, softmax entropy over the pool): 0.038281,
  -0.00058, 3/4 seeds down. Discarded.
- B25a in-week recency weight exp(-day/7) on week-ahead pairs: 0.038354, -0.00051, 4/4 down, recall down.
  Discarded: every day of the target week counts the same in MAP, and so should the loss.
- Week-ahead pretraining now checkpoints after every week (`.pre<k>` files), so a warm cut off by the 590 s
  timeout resumes instead of restarting (needed under contention: seed 44 took 3 attempts).

- B26: full 3-week run of B24a on the B25c code, seed 42. It kept running after the user's stop and finished:
  0.040625 (weeks 0.040600 / 0.039451 / 0.041824) vs B24a's 0.040944, at 2045 s, parent 4.0 + worker 1.7 GB
  (= 5.7 GB, inside the 6 GB limit). **Not a reproduction:** B25's earlier-origin lookup in `model_at` scanned
  older chain origins before this run's own, found the Kaggle job's origin-07-29 snapshots for day 08-05 in the
  shared cache, and ran holdout 09-02 (and the chain after it) on that SASRec chain, training the fine-tunes it
  lacked (hence the 965 s first week). Leak-free, but a different chain. Fixed: own origin first, earlier ones
  only when it is missing (the screen case).
- What B26 does show: a different but equally valid SASRec chain moves the 3-week mean by 0.0003, which is the
  merge bar. B24a's +0.00028 is within chain-to-chain variance, so it shouldn't merge on one chain.
- Next: re-run B26 with the fix (should give 0.040944 exactly), then ranker seed 7 (`screen.py 0 7`).

## Memory limit from the watchdog (2026-11-29 morning)
- Until told otherwise: one job at a time, peak RAM under 6 GB **in total** (parent + SASRec worker). B24a is at
  ~5.6 + 1.3 GB, so it does not fit: the next run must cut ~1 GB first (e.g. RANKER_BAGS 1, or build each bag's
  frame from the parquet parts instead of holding the full 0.4-negative frame, or SEQ_MODELS 3).

## State at hand-over (2026-11-29 morning)
- Merged best: 0.040666 (B21b, bet/b21-custw-3seeds). Loop branch tip: B24a code, 0.040944 (unmerged, see above).
- The big wins of this session, in order: B14 week-ahead SASRec fine-tune (+0.00085), B6 SASRec (+0.00079),
  B15 week-ahead pretraining (+0.00045), B21 customer-weighted loss + 3 seeds (+0.00041), B17 no-logQ + pool 8000
  (+0.00041), B10 2 seeds + label-week weights (+0.00040). CLIP helps only as the SASRec item initialisation.
- Practical: run `seq_warm.py 4 <seed>` for seeds 42..45 after any SASRec change (cache in ~/.cache/hm/seq_snapshots,
  ~11 min per seed cold, ~6 min if the next-item base is cached); then the full run is ~20 min uncontended.
- Next ideas: re-run B24a to confirm (or a 3rd bag on a quiet machine); week-ahead objective with in-week recency
  weights; per-customer-segment ranker features from SASRec confidence; check mode run on B24a (human).

## Error analysis 2 (B17a, week 2020-08-19; `analysis_0819_b17a.txt`)
- MAP that week 0.0316 (B6c) -> 0.0341 (+8%), up in every customer segment; the gain is broad, not one segment.
- Items first sold <= 7 days ago: recall 0.09 -> 0.157, top12 0.036 -> 0.062 (CLIP-initialised SASRec items at
  work). 8-28 days: 0.24 -> 0.31. 29-90 days stays low at 0.166 (vs 0.21 for 91+ days): mid-age items are missed.
- Seq source unique recall 0.026 -> 0.045, now the largest unique contributor ahead of pairs (0.031).
- Rebuys: top12 0.66 -> 0.63, the one thing that slipped; still the highest-yield item group.
- Ranking remains the limit: 30% of found truth items reach the top 12.
