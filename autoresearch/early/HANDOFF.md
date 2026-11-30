# Hand-off: photo scores in the early-winner pipeline (E19)

For a retailer running the daily pipeline in `villoid_pipeline.md` (branch `claude/early-v3-ca58e3`). The photo
features are worth +0.7 to +1.0 points of achievable gross margin at Villoid's size (REPORT E16 and E31). The low
end needs no photo + text network: the ViT-L/14 ridge score and 8 PCA dimensions alone. On the untouched August 2020
holdout the network neither failed nor was confirmed (`HOLDOUT.md`). If in doubt, ship the simpler version first:
`MLP["on"] = False`. What they are and how they
fail: `MODEL_CARD.md`.

**The simpler version is now one frozen command (E34, `SHIP.md`).** `ship.py score` takes the sales history, a
launch table (with descriptions, planned prices and optional brands) and a photo folder. It returns pre-launch and
day 1–3 scores, with the weekly checks next to them. Photos are the ridge score + 8 PCA dimensions with brand
alignment built in; the network is optional. Its split is the harness's exactly, and it runs end to end from the
JPEGs in 40 s a week at Villoid's size. Use it instead of porting the E10 block by hand when the pipeline can call
Python. Future changes to it go through the design / confirmation keep rule in `program.md` (E33). It is worth
+0.80 points of margin at Villoid's size [+0.63, +0.93 over five replica samples]. Brand alignment keeps a
re-photographed brand at 43–53% of the picks (fair 46.5%) without the network too.

## 1. What changes in the pipeline

| Pipeline step | Today | With the current photo features |
|---|---|---|
| 1. Data in | photos embedded once into `clip_vitb32.parquet` | photo embeddings in `clip_vitl14.parquet` and description embeddings in `clip_text_vitb32.parquet`, kept up to date daily (section 3) |
| 2. Weekly planning dumps | ridge score + 8 PCA dims of the B/32 photo | port the E10 block and the photo + text network from `early_train.py` (a30e8be); `W0_RECIPE.md` lists the switches and pitfalls. Set `PROBE_DROP_WHITE = True` for a multi-brand catalogue |
| 3. Daily buyer sheet | "+ photo" among the top reasons | unchanged interface: the photo features feed the pre-launch and day 1–3 forecasts, P(winner) and the target stock. Optionally add "looks like these five past launches, which sold X" (`visual_neighbours.py`, format in `neighbours_example.md`) as the explanation of the photo reason |

Don't replace the photo score with a checklist of readable traits (dark, neutral, embellished, …). A ridge on 13
such traits recovers about none of the photo score's margin value (E26). Use the traits and the visual neighbours to
explain a score, not to make one. Without a GPU, garment-pixel colour statistics (`photo_stats.py pixels`, CPU only)
are a stopgap worth about a sixth of the CLIP features (E27): +0.16 vs +0.96 points of margin at Villoid's size.

**Where to start (E28, five seeds).** If photos can only be embedded for part of the catalogue, do upper-body
garments first: half of the margin value, +1.35 points [+1.26, +1.52]. Then dresses, swimwear (+1.48) and lingerie
or underwear (+1.24). Skip socks, tights and nightwear, and expect little from shoes and kids' basics.
`photo_places_departments.csv` lists the gain per department.
With the shipped default (no network, E35), upper body holds 59% of the value: about 44% of launches for about 60% of
the value. Ranking single departments by their past photo gain doesn't concentrate it much better: the top 10
departments are 19% of launches for 40% of the value, confirmed on later windows. Embedding a week's launches takes
under a minute, so embed everything once the photos exist.

## 2. File formats

- **`articles.parquet`** (as today): `article_id` (int), `prod_name`, `detail_desc`, `department_no`, attributes,
  `product_code` as the style id.
- **Photos:** one main packshot per article, JPEG, any size. Stored at
  `<data>/images/<first 3 digits>/<10-digit zero-padded article_id>.jpg` (the Kaggle layout read by `img_path`), or
  change `img_path` in `clip_embed.py`. Photos are padded to a white square and resized to 224 px; there is no cropping.
- **`clip_vitl14.parquet`:** `article_id` int32, `e0..e767` float16, L2-normalised (OpenCLIP ViT-L/14
  `laion2b_s32b_b82k`). 1.5 KB per article.
- **`clip_text_vitb32.parquet`:** `article_id` int32, `t0..t511` float16, L2-normalised (OpenCLIP ViT-B/32 text of
  `prod_name + ". " + detail_desc`). 1 KB per article.
- **Probe outputs** are cached per window in `.mlp_cache/<hash>.npy` (one value per article). Clear the cache when the
  embeddings or the training set change, for example at the weekly retrain.

## 3. Embedding a new photo on upload

```bash
$PY $E/clip_embed.py new --model clip_l14
$PY $E/clip_embed.py newtext
```

- `new` embeds every article that has a photo but no embedding row; `newtext` does the same for descriptions. Both
  rewrite the parquet atomically.
- A re-shot photo or edited description: add `--ids 123,456`. The run prints the cosine between the old and new rows:
  about 1.000 for an unchanged photo, so a low value flags a changed photo or a broken pipeline. `--dry-run` only
  counts; `--out` writes elsewhere.
- **Cheaper encoder:** OpenCLIP ViT-B/16 (`clip_embed.py --model clip_b16`) gave the same 7-window score within noise
  (E29) at a fraction of the compute. Use it if ViT-L/14 is too slow. Don't combine two encoders: it hurts.
- **Cost on a Mac GPU:** about 10 s for a small batch including model load (measured: 3 photos in 10.9 s), then
  23–29 photos/s. A full rebuild (`image` then `finish`) takes about an hour per 100k photos. No paid API.
- Run it after the daily data export and before the buyer sheet, so every launch of the day has its embedding.

## 4. Before scoring a new brand

- Check its photography against the house style. The H&M-trained score drops 2–5 SD on a white, beige or dark
  background. Framing is harmless (E15).
- **Align the brand to the house before scoring (E24, the cheap fix).** For each brand other than the house, keep a
  brand offset: the mean of its photo embeddings minus the mean of the house's photos. Use department-matched means
  if the brand covers only some departments. Subtract the offset from the brand's embeddings and renormalise, both
  in training and at scoring time. 100–200 photos are enough to estimate it, and no sales are needed. A
  re-photographed brand then keeps 42–51% of the picks (fair 46%), and the house's own scores don't change.
- **Do the same for the brand's text (E25).** Align its CLIP text embeddings to the house mean, and match its TF-IDF
  text score to the house's mean and spread (`BRAND_TXT_ALIGN` override in `early_train.py`). Sparse or templated
  copy (colour and material only, marketing boilerplate, none at all) otherwise halves the brand's share of the
  picks. Short copy and copy without the house's type words are harmless.
- The alternative is retraining with `PROBE_DROP_WHITE = True` and `pca=0` in `E10` / `E10_W0` (E22): 37–54%, at a
  cost of 0.001 on H&M's score. Either way, check with `style_robust.py mixed` on a sample of the brand's photos.
- Until the brand has about 6 months of launches, expect about half of the own-history value before launch (E13a, E16c).

## 5. What to monitor (weekly)

| Signal | How | Alert when |
|---|---|---|
| Coverage | share of the day's launches with both embeddings at launch | below 100% (a missing photo silently drops the feature) |
| Embedding health | `new --ids` on 20 random old articles; vector norms | cosine below 0.99, or norm ≠ 1 |
| Photo style per brand | border colour of the photo (`photo_stats.py pixels`: `px_bg_r/g/b`) by brand vs the training set | a brand's background drifts from the house grey |
| Score fairness per brand | a brand's share of each department's predicted top 25% vs its share of actual winners on finished windows | ratio below about 0.5 or above 2 |
| Value still there | `photo_value.py` on the last finished windows (with vs without photos) | pre-launch units-captured gain below about +0.01 (replica: +0.027) |
| Network stability | the retrained network's 7-window score vs the last realisation | moves by more than about 0.005 (normal is ±0.003) |
| Training data hygiene | old-convention or relaunch photos among training launches (E14) | any new photo convention tied to dead stock |
