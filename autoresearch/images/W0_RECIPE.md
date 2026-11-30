# W0_RECIPE: the best pre-launch (W=0) model, for porting

Branch `claude/images-v3-f88f7c`, `autoresearch/early/early_train.py` at HEAD (functionally commit a30e8be; every later
experiment switch is off, and the file reproduces a30e8be exactly: score 0.619224, W=0 0.5659 / 0.2554).

## Result (7 rolling windows, department-level, seed 0)

| Pre-launch model | Winners caught | Units captured |
|---|---|---|
| attributes + season (purchases-only loop) | 0.16 | 0.44 |
| + TF-IDF text + image ridge score + 8 PCA dims (d53a95a) | 0.211 | 0.494 |
| + photo + text MLP probe `img_mlp` (E10n) | 0.238 | 0.536 |
| + earlier colours' sales, seasonal prior, Tweedie bag of 3 (E10s2) | 0.244 | 0.553 |
| **+ channel-normalised launch price (E10u2) = current** | **0.255** | **0.566** |

Seed 1: 0.256 / 0.563. Over seeds 0-3 the current W=0 units captured are 0.566 / 0.563 / 0.575 / 0.571 against
0.494 / 0.501 / 0.503 / 0.502 for d53a95a. Per window (seed 0), units / winners caught, to check a port:
2019-06 0.5889 / 0.278, 2019-08 0.5777 / 0.238, 2019-10 0.5130 / 0.226, 2019-12 0.5851 / 0.283, 2020-02 0.5249 / 0.235,
2020-04 0.6014 / 0.246, 2020-06 0.5703 / 0.282.

## Files needed (all in `~/.cache/hm/`)

- the Kaggle parquet files the harness already uses (`articles.parquet`, `transactions.parquet`, ...)
- `clip_vitl14.parquet`: OpenCLIP ViT-L-14 laion2b_s32b_b82k image embeddings, 105,100 rows, `article_id` + `e0..e767`
  float16, L2-normalised, photo padded to a white square. Build: `clip_embed.py image --model clip_l14` repeatedly
  (resumable chunks, ~55 min total on MPS), then `clip_embed.py finish --model clip_l14`.
- `clip_text_vitb32.parquet`: OpenCLIP ViT-B-32 laion2b text embeddings of `prod_name + ". " + detail_desc`, `t0..t511`.
  Build: `clip_embed.py text` (~3 min). The ViT-L-14 text tower was no better.

## Pre-launch features (`pre_cols` in early_train.py)

1. `ATTRS` (8 categoricals: product type, graphical appearance, colour group, perceived colour value, department,
   index group, section, garment group), `launch_month`, `launch_dow`.
2. `text_score`: TF-IDF (1-2 grams, min_df 5, 20k features, sublinear) of name + description -> ridge (alpha 3) on
   log1p(target) minus the department mean; out-of-fold over 5 random folds for train, fit on all train for test.
3. `img_score`: ridge (alpha 10) from the L-14 embedding to the same department-relative target, same OOF scheme.
   `img_pc0..7`: PCA(8) of the L-14 embedding fitted on train articles.
4. **`img_mlp`** (the big one): input = [L-14 image, B-32 text] (1,280 dims, each column standardised on train rows)
   + a learned 16-d department embedding -> Linear 256 -> GELU -> Dropout 0.3 -> Linear 128 -> GELU -> Dropout 0.3 ->
   Linear 1 (input dropout 0.1). Target: log1p(units weeks 2-8) minus the department's train mean (MSE). AdamW lr 1e-3,
   weight decay 1e-4, batch 512, up to 60 epochs, early stopping on a random 10% of the fit set (patience 4), bag of 3
   seeds. Out-of-fold over the same 5 random folds for train (random, NOT grouped by product: grouped folds lost
   0.006), fit on all train for test. PyTorch on MPS (`_probe()` in early_train.py).
5. `psib_n`, `psib_any`, `psib_u28_mean`, `psib_u28_max`, `psib_u28_last`: the product's earlier colours and their
   first-28-day units, point in time (cutoff = own launch day for train, test start for test).
6. `te_dep_month`: OOF (department, launch month) prior of log1p(target), smoothed to the department mean (k = 10).
7. `price0_cn`: launch-day price normalised per sales channel: for each channel the article sold in on its day 0, its
   mean price / the department x channel median over train launches; averaged over the channels.

## Model

LightGBM, objective Tweedie (variance power 1.3) on raw units weeks 2-8, 400 trees, learning rate 0.05, 31 leaves,
min_child_samples 20, subsample 0.8 (freq 1), colsample 0.8, extra_trees, categorical_feature = ATTRS. Bag of 3
(random_state SEED*100 + b); the prediction is the mean of log1p(predicted units). Ranking is within department.

## Gotchas

- **MPS training is not bit-reproducible**, and LightGBM amplifies the low bits (the same window moved 0.012 in W=1
  units). Cache the probe output per (window, config) and reuse it; report gains as means over several runs/seeds.
- **Torch on CPU segfaults next to LightGBM** (two OpenMP runtimes). Train the probe on MPS.
- **Memory (3 GB watchdog):** read embeddings arrow -> float16 numpy (no pandas copies), standardise with
  `mean(where=)` instead of copying the train rows; store inputs fp16 on the device if the input gets wider.
- **Leak to avoid:** the raw launch-day mean price encodes the online share of launch-day sales (+0.14 rank correlation),
  which predicts the outcome (-0.20). It looked like +0.022 units; the channel-normalised price is clean
  (`diag_price0.py`, `price0_check.txt`).
- The day-1-3 models use the same `img_score`, PCA 8, `img_mlp`, SIB and seasonal prior, plus the early-sales features;
  their price is the raw mean over the first W days (fine once sales are visible). Only `price0_cn` is W=0-specific.
- **Before using the photo probe on another brand's photos (E15, `style_robust.py`):** H&M's ~1,500 old-stock
  "launches" with pre-2018 pure-white photos teach the probe that a non-grey background means dead stock. On a white,
  beige or dark background its score drops 2–5 SD. Drop those launches (min background RGB ≥ 0.97 in
  `photo_pix.parquet`) from the probe's training set, and ideally also train each photo once more on a random background
  colour. Framing changes (crop, zoom, mirror) are harmless for the MLP probe. A plain ridge is fragile to everything.

## Tried for W=0 and not worth porting

Image analogs (k = 5 / 20 / 50 nearest finished same-department launches: units -0.002..-0.006), visual novelty
(winners caught +0.009 but units flat), photo type and pixel statistics (+0.008 / -0.002 on two seeds), a
ranking-loss probe (added: units flat; instead of the MSE probe: -0.009), a probe with tabular inputs (not robust),
smaller or larger trees, half-photo detail crops, the L-14 text tower, a larger CLIP alone.
