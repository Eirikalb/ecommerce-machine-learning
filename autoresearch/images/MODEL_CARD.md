# Model card: product-photo features for the early-winner model (H&M backtest)

*E18, Nov 2026. Code: `early_train.py` at a30e8be (the E10 block and the `MLP` probe), `clip_embed.py`. Evidence:
`REPORT.md` (sections E10, E10n, E13a, E15, E16), `REPRO.md`, `results_img.tsv`.*

## What it is

Three features computed from each article's single catalogue photo, plus the article's name and description. They
are known before launch. They feed the LightGBM Tweedie models that rank a department's new launches, both before
launch (W=0) and after 1–3 days of sales.

| Feature | Input | How |
|---|---|---|
| `img_score` | ViT-L/14 photo embedding (768-d) | Ridge (alpha 10) to the department-relative log 7-week outcome; out-of-fold (5 random folds) for training launches, fit on all training launches for new ones |
| `img_pc0..7` | same | First 8 principal components |
| `img_mlp` | ViT-L/14 photo (768-d) + ViT-B/32 text of "name. description" (512-d), standardised, + a learned 16-d department code | MLP 1,296 → 256 → 128 → 1 (GELU, dropout 0.1 in / 0.3 hidden), AdamW lr 1e-3, wd 1e-4, batch 512, ≤60 epochs with early stopping on a 10% hold-out (patience 4), bag of 3; same out-of-fold scheme; trained on the Mac GPU |

- **Embeddings.** OpenCLIP ViT-L/14 `laion2b_s32b_b82k` (vision tower only, fp16) and OpenCLIP ViT-B/32
  `laion2b_s34b_b79k` (text tower). The photo is padded to a white square (portrait shots keep collar and hem) and
  resized to 224 px. Outputs are L2-normalised and stored as float16 parquet (`article_id` + `e0..e767` / `t0..t511`).
  The first image model (d53a95a) used ViT-B/32 photo embeddings with the ridge + PCA only.
- **No text prompts.** The photo tower is used as a feature extractor. Zero-shot prompt labels (E11b, E14) were tried and
  are not part of the model.
- **Target.** log1p(units sold on days 7–55 after launch) minus the department mean over training launches.

## What it predicts, and how well

7 rolling launch windows, Jun 2019–Jul 2020. Winners are the top 10% of their department by weeks 2–8 units. Means
over windows, seed 0. Intervals are 95% paired bootstraps over test articles within department, 200 resamples.

| Question | Without photo features | With | Gain [95% CI] / robustness |
|---|---|---|---|
| Before launch, share of winners' units captured | 0.504 | **0.566** | +0.062; 4 seeds 0.563–0.575 |
| Before launch, winners caught | 0.209 | **0.255** | +0.046 |
| Day 1–3 score (units captured, mean of W = 1–3) | 0.5949 | **0.6192** | first step +0.018 [+0.007, +0.029], 26/28 window × seed pairs up; second step +0.006 [−0.014, +0.018], positive on 4/4 seeds (mean +0.009) |
| Second step, before launch | – | – | +0.042 [+0.019, +0.066] units captured, +0.026 [+0.009, +0.046] winners caught |
| Season gross margin (E47 simulation, % of achievable) | 51.3% (replica) / 62.3% (H&M) | 52.3% / 63.5% | **+0.96 / +1.23 points**, 7/7 windows (2-week reorder lead; 4-week +0.94 / +1.48) |
| Photo alone (image-only ridge), within-department Spearman with units | – | 0.205 | the photo + text network alone: 0.26–0.28 |

- **Confirmed effect sizes (E33).** Picked on windows 0–3, confirmed on windows 4–6 over two seeds: the photos as
  ridge + PCA +0.021 on the day 1–3 score and +0.031 before launch; the photo + text network on top +0.008 and
  +0.020; PCA 8 alone +0.004 (below the bar). The confirmation windows had been seen before, so these are optimistic.
- **Untouched holdout (E30, `HOLDOUT.md`).** August 2020 launches, 4 seeds. All photo features vs none: +0.006 on
  days 1–3 and +0.043 before launch. The photo + text network vs ridge + PCA only: −0.004 [−0.029, +0.024] on days
  1–3 and +0.026 before launch. All intervals include zero. The pre-launch gain carries over; the network's day 1–3
  gain is not confirmed out of sample. **Money that holds up:** +0.7 to +1.0 points of margin at Villoid's size.
  The lower end is the conservative floor without the network.
- **Shipped default (E34, `SHIP.md`).** `ship.py score` freezes photos as ridge + PCA 8 with no network, and aligns
  every non-house brand's photos and text to the house. Its split is the harness's exactly (H&M window 6, difference
  0). It runs end to end from the JPEGs on the replica's held-out August 2020 launches in 40 s a week, under 2.3 GB.
  Pre-launch scores need no launch-day sales: planned prices give the same scores. Its margin value at Villoid's
  size is +0.80 points [+0.63, +0.93] over five replica samples (2-week lead; +0.84 with 4 weeks). Upper body holds
  59% of it (E35). With brand alignment a re-photographed brand keeps 42.6–53.0% of the picks (fair 46.5%) under
  every photo change tested; unaligned it gets 0.4–26%.
- **Leakage check.** CLIP's pretraining crawl (to 2021) may contain H&M's own photos. An ImageNet ResNet-50 from about
  2012 keeps about 80% of the first-step gain (+0.014 vs +0.018). The pre-launch part can't be separated this way.
- **Where it helps most.** Launches tied at one early sale, which counting can't separate: at Villoid's size that is 81%
  of launches after day 1, and photos add +0.033 units captured among them (7/7; E20). New colours of existing styles
  before launch (winners caught 0.152 → 0.250). Brand-new
  styles mostly after day 1 (via the network). Upper-body garments hold about half of the margin value; accessories
  gain most per item.
- **What it reads, in words (E21).** Within a department the photo score is higher for dark, neutral, simple items,
  and lower for pale, embellished (lace, ruffles, sequins) and statement pieces. Best-sellers follow the same traits:
  dark garments +5.0 points of best-seller rate, top vs bottom fifth, 7/7 windows; embellished −4.0. These 13
  readable traits explain 16% of the score's within-department variance. The rest has no simple name.
  As a substitute for the photo features, a ridge on the 13 traits recovers about 0% of their margin value (E26).
  Sixteen cheap garment-pixel colour statistics (no CLIP; 4 CPU minutes per 100k photos) recover 12–16% of it (E27).
  They add nothing on top of the CLIP features.
- **Explaining a score (E23).** The five most similar earlier launches by photo and their sales make a readable
  explanation (`neighbours_example.md`). As a forecast they trail the photo network (Spearman 0.241 vs 0.296), and
  inside the full model they add nothing (E11a).
- **By product group, five seeds (E28).** Margin value at Villoid's size: upper body +1.35 [+1.26, +1.52] points
  (half the total), swimwear +1.48, underwear +1.24, accessories +1.04, lower body +0.74, full body +0.60, shoes
  +0.37, socks & tights −3.2. On H&M, 13 of 53 large departments gain on every seed.
- **Where it doesn't.** Shoes (no margin gain), socks and tights (negative, tiny group), basics (jersey basic). The
  value fades by day 3 as sales take over.

## Failure modes

1. **Background shift (E15).** Put the same products on a white, beige or dark background and the score drops
   1.9–4.8 standard deviations. A half of the assortment shot that way wins 0.5–13% of the predicted top 25% instead of
   50%, and its internal ranking degrades (Spearman 0.01–0.18 vs 0.26–0.28). Framing (crop, zoom, mirror) is harmless
   for the network. A plain ridge is fragile to everything.
   **In the full model (E22):** a re-photographed half of a window gets 1–4% of the department picks on a new
   background (fair 46.5%), 22–26% after a ±12% colour-temperature shift, 34–39% at low resolution. It stays shut out
   even after two days of sales. Crops and mirroring are harmless.
2. **Old-stock photos teach the background penalty (E14, E15, E22).** About 1,500 training "launches" are old stock
   first seen late, shot in H&M's pre-2018 pure-white style, with median 0 units. They are the only non-grey
   backgrounds the model sees. **Fix for a multi-brand catalogue:** `PROBE_DROP_WHITE = True` plus `pca=0` in `E10`
   and `E10_W0`. The first switch alone is half a fix, because the trees also learn the PCA dimensions of those
   photos. With both, a re-photographed brand keeps 37–54% of the picks in every variant tested. Cost on H&M:
   0.6180 vs 0.6192, pre-launch 0.559 / 0.253 vs 0.566 / 0.255. Training on random background colours makes the
   probes alone style-neutral (±0.2 SD) at about −0.015 accuracy.
   **Cheapest fix (E24): brand alignment.** Shift each new brand's photo embeddings so their mean equals the house's
   launches of the same period, then renormalise. A re-photographed brand keeps 42–51% of the picks under every
   transformation tested, even when the offset comes from 100 photos or a product-skewed sample of 200. H&M's own
   score is unchanged because the house photos aren't touched. Projecting out photo-style directions fixes everything
   except white backgrounds, so it is not enough.
3. **New-brand descriptions (E25).** Short copy or copy without H&M's type words is harmless. Copy reduced to colour
   and material, a marketing template, or no copy cuts a brand to 21–28% of the picks (fair 46.5%), because its text
   scores lose their spread. Aligning the brand's text (CLIP text embedding to the house mean, TF-IDF score to the
   house's mean and spread) brings it back to 38–44%.
4. **New-brand photography and cold start (E13a, E16c).** With no history for the brand, the photo + text + price +
   attributes model recovers about half of the own-history value before launch. That is 0.455 vs 0.574 units
   captured for H&M Ladieswear (random 0.335) and 0.392 vs 0.498 on the Villoid-size replica. Menswear transfers worst
   (about a fifth on H&M; not measurable on the replica). A brand that shoots differently will do worse unless failure
   mode 1 is fixed.
5. **It favours familiar looks.** The most novel fifth of a department wins 2.4% of the time against 7.0% for the most
   familiar. The model learns that. It is therefore weakest on bold new looks, the ones a buyer most wants to judge.
6. **GPU nondeterminism.** MPS training of the network is not bit-reproducible: ±0.003 on the 7-window score between
   runs. Outputs are cached per window (`.mlp_cache/`); a fresh run lands within that spread (`REPRO.md`).
7. **Category proxies.** The photo encodes product type strongly. Zero-shot "style" labels on these photos are
   category proxies (E14 audit), so photo-style conclusions can't be read off this model.

**Encoder choice (E10l, E29).** Swapping ViT-L/14 for the smaller OpenCLIP ViT-B/16 throughout is equal within noise
over two seeds (score +0.0014, pre-launch units −0.004). Adding B/16 or an ImageNet ResNet-50 as a second ridge score
hurts (−0.003 / −0.006). One CLIP encoder read by the network is the recipe. B/16 is the cheaper option.

## Compute and cost to embed a new catalogue

Measured on the Mac used here (Apple-silicon GPU via MPS, 3 CPU threads):

| Step | Throughput / time | Memory |
|---|---|---|
| ViT-L/14 photo embedding | 23–29 images/s; 105k photos in about 55–65 min; about 35–45 ms per photo amortised | peak about 2.2 GB (in-place weight loading) |
| ViT-B/32 photo embedding (first model) | 105k in about 7 min | 1.6 GB |
| ViT-B/32 text embedding | 105k texts in about 3 min | not measured separately |
| Probe training (ridge + PCA + network, one window, 30–45k training launches) | network 20–40 s; ridge and PCA a few seconds | the whole model run peaks under 2.5 GB |
| Storage | float16: 1.5 KB per photo (ViT-L/14), 1 KB per text; 105k articles = 160 + 100 MB parquet | – |

- A new photo needs one forward pass of the ViT-L/14 vision tower. Batch throughput works out to about 40 ms of GPU
  time per photo. A single upload's latency and the one-off model load were not timed separately. Store the
  embedding with the article. The probes are retrained when the forecast models are, for example weekly.
- No paid API is involved: the models are open weights (OpenCLIP, LAION-2B). The cost is compute only. Cloud GPU
  throughput was not measured here.
- `clip_embed.py image|text|finish --model clip_l14` writes the parquet files. Runs are resumable chunks of 4,096
  photos, each under a 10-minute budget.
