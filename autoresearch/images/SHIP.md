# SHIP: the frozen photo default for Villoid (E34)

One command scores a table of new launches with the simplest photo configuration that held up out of sample. The
configuration is frozen in `ship.py` (`SHIP_OVR`). Change it only through the keep rule in `program.md`: design on
windows 0–3, confirm once on windows 4–6.

| Part | Setting | Why |
|---|---|---|
| Model | the a30e8be LightGBM models (pre-launch, day 1, 2, 3), unchanged | the loop's best |
| Photos | ViT-L/14 photo embedding → out-of-fold ridge score + 8 PCA dimensions | confirmed +0.021 on the day 1–3 score and +0.031 before launch (E33); the pre-launch gain held on the Aug 2020 holdout (E30) |
| Photo + text network | off (`--network` turns it on) | passes the inner check after the fact (+0.008), but the holdout didn't confirm it (E30) |
| New brands | photo embeddings shifted to the house mean (E24); text score moved to the house launches' mean and spread (E25) | the identity on a one-brand shop; stops a brand that shoots differently from being shut out (failure mode 1 in `MODEL_CARD.md`) |

## Run it

Weekly, after the data export (the paths are examples):

```bash
/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python autoresearch/early/ship.py score --data ~/villoid/export --launches ~/villoid/launches_this_week.csv --photos ~/villoid/photos --as-of 2020-08-21 --out ~/villoid/scores_2020-08-21.csv
```

Optional flags: `--network` (the photo + text network back on), `--no-photos` (fallback when photos or the GPU are
missing), `--house BRAND` (the reference brand; default: the brand with most articles), `--seed`, `--work DIR` (where
this shop's own photo store and the run files live; default `autoresearch/early/.ship/`).

Checks of the code itself (run after any change to `ship.py`, `early_train.py` or the data export):

```bash
/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python autoresearch/early/ship.py selftest --mode equiv
```

```bash
/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python autoresearch/early/ship.py selftest --mode holdout
```

```bash
/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python autoresearch/early/ship.py selftest --mode brand
```

```bash
/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python autoresearch/early/ship.py selftest --mode newart
```

`equiv` and `newart` must stay exact. `holdout` re-scores the August 2020 holdout with the frozen default. Treat it as a check
that the pipeline still runs, never as a way to compare variants: `program.md` allows one holdout score per shipped
default. `brand` checks the new-brand path and the weekly flags on a design window. They take about 1 (`equiv`), 2.5
(`newart`), 4 (`holdout`) and 1.5 (`brand`) minutes.

## Inputs

- **`--data`**: the sales history in the harness format. `transactions.parquet` (`t_dat`, `cid`, `article_id`,
  `price`, `sales_channel_id`) and `articles.parquet` (the article master; an optional `brand` column labels the
  history's brands). Sales on or after the as-of day are never read.
- **`--launches`**: CSV or parquet, one row per new launch.
  - Required: `article_id`, `launch_date` (planned, or the actual first sale), `price` (the planned launch price).
  - Optional: `channels` (`2` online, `1,2` both; default `2`) and `brand`.
  - For articles not yet in `articles.parquet`, also the master columns: `product_code`, `prod_name`, `detail_desc`,
    `department_no`, `product_type_no`, `graphical_appearance_no`, `colour_group_code`, `perceived_colour_value_id`,
    `index_group_no`, `section_no`, `garment_group_no`, `product_group_name`, `index_group_name`. Master columns given
    here replace the stored ones, for example an edited description.
  - The table may span up to two months of launch dates, the validated window.
- **`--photos`**: one main packshot per launch, JPEG, as `<article_id>.jpg`, `<10-digit id>.jpg` or the H&M layout
  `0xx/0xxxxxxxxx.jpg`. Photos already embedded are skipped. New embeddings are kept in the shop's store
  (`<work>/store_l14.parquet`), so each photo is embedded once.

## Output

`--out` is a CSV with one row per launch:
- `score_prelaunch` for every launch.
- `score_day1` to `score_day3` once the launch has that many days of sales.
- `score_now`, the latest of these, with `dept_rank_now`, `pick_now` and `pick_prelaunch` (the department's top 10%).
- `img_score` and `has_photo`.

Scores are log forecasts of weeks 2–8 units. What is validated is the ranking within a department. `<out>.checks.txt`
holds the weekly checks below.

## Run time and memory

Measured on this Mac (Apple-silicon GPU through MPS, 3 CPU threads) while other jobs shared the machine. Every step
runs in its own process, so its memory is freed before the next step starts.

| Step | Villoid size (replica: 885 launches, 38,599 training launches) | Full H&M (4,366 launches, 52,040 training launches) |
|---|---|---|
| Photo embedding, ViT-L/14 | 884 photos in 43 s, including 6 s model load (about 24 photos/s); peak 1.7–2.2 GB | not timed here; 23–29 photos/s (`MODEL_CARD.md`) |
| Merged photo file (stores + brand alignment) | 3–4 s; writes 160 MB to `--work` | 3 s |
| Model run (split, 4 LightGBM models, checks) | 29–30 s; peak 1.2 GB | 45 s; peak 1.8 GB |
| Model run with `--network` | 48 s; peak 1.3 GB (the network trains on the GPU) | not timed here (about +20–40 s) |
| **Whole weekly command** | **40 s** with photos already embedded, 78 s with 885 new photos | 50 s |

Nothing comes near the 3 GB cap. No paid API: the encoders are open weights (OpenCLIP, LAION-2B).

## Tests

**Same split as the harness (`selftest --mode equiv`).** `ship.py` builds its own leak-proof split from the launch
table. On H&M window 6 (launches of Jun–Jul 2020) its four forecasts score exactly what the harness scores for the
same configuration: pre-launch units captured 0.511213, day 1–3 score 0.598534. The largest difference over every
metric is 0.

**New articles from the launch table (`selftest --mode newart`).** I removed 795 launches (1–14 October 2019) from
`articles.parquet` and gave their names, descriptions and attributes only in the launch table. Their four forecasts
are identical to those scored from the stored master (difference 0).

**End to end on a held-out window (`selftest --mode holdout`).** The Villoid-size replica's launches of 1–18 August
2020: the untouched holdout of E30, never used for tuning. 885 launches, of which 480 are in the 33 departments with
10+ launches. Photos were re-embedded from the JPEGs, not read from the store: cosine to the stored embeddings is at
least 0.9991, median 1.0000. Outcome: units on days 7–34. Seed 0.

| Run | As of | Days of sales | Pre-launch units captured | Day 1 | Day 2 | Day 3 | Day 1–3 score | Time |
|---|---|---|---|---|---|---|---|---|
| Frozen default, before launch (no sales visible, planned prices) | 1 Aug | 0 for all | 0.382 | – | – | – | – | 78 s |
| Frozen default | 21 Aug | 3 for all | 0.382 | 0.407 | 0.437 | 0.488 | **0.444** | 40 s |
| `--no-photos` | 21 Aug | 3 | 0.393 | 0.390 | 0.432 | 0.446 | 0.423 | 30 s |
| `--network` | 21 Aug | 3 | 0.435 | 0.390 | 0.426 | 0.410 | 0.409 | 63 s |

- The pre-launch score computed with no sales visible, from planned prices, equals the one computed later with the
  sales visible. The largest difference is 0, so the pre-launch path doesn't need the launch-day sales.
- With 480 scored launches one window can't measure the value. Photos vs none is −0.011 before launch and +0.021 on
  days 1–3; the network on top is +0.053 and −0.035. Both are noise at this size (E30: ±0.03–0.05 on days 1–3 with
  1,195 launches). The value is measured on the seven windows below.

## Checks to run each week

Every `score` run writes them to `<out>.checks.txt`, and a line containing `FLAG` needs a look. Act on a flag before
the buyer uses the photo part of the ranking.

| Check | What it compares | Flag when | What to do |
|---|---|---|---|
| Photo coverage | share of the week's launches with a photo embedding | below 95% | find the missing photos. A launch without one is scored without photo features (`has_photo` = 0), silently worse |
| **Photo-score drift** | mean photo score (`img_score`) of the week's launches, overall and per brand, against the training launches, in SD | beyond 0.5 SD, beyond every weekly training cohort of the last year, and beyond 3 standard errors (brands with 20+ launches) | a new studio, background, light or camera. Compare the photos with last month's. For another brand, alignment is automatic; for the house, re-shoot or wait for the style to enter training |
| **Brand share of picks** | a brand's share of the department top 10%, before launch and now, against its share of the week's launches | below half (brands with 20+ launches) | check the brand's photos (`style_robust.py mixed`) and copy (E25). Eight weeks later, compare its share of the picks with its share of the actual top 10% |

**The checks catch the failure they're for** (`selftest --mode brand`). On a design window of the replica (launches of
1–14 October 2019), 51 of 795 launches were given white-background photos as a new brand. That is failure mode 1 of
`MODEL_CARD.md`.

| Run | Brand share of launches | of the true top 10% | of the picks before launch | after day 3 | Flags | Pre-launch units captured | Day 1–3 score |
|---|---|---|---|---|---|---|---|
| Frozen default (brand aligned) | 6.4% | 3.8% | 3.8% | 3.8% | 0 | 0.500 | 0.524 |
| `--no-align` (diagnostic) | 6.4% | 3.8% | 0.0% | 0.5% | 3: drift −1.62 SD, shut out twice | 0.469 | 0.493 |

Unaligned, the brand is shut out of the picks and the window loses 0.03 of units captured; aligned, it gets exactly its
fair share. Fifty launches is a small test. `style_robust.py mixed --no-mlp` repeats it at full size below.

Monthly, or after a change:
- `selftest --mode equiv` and `--mode holdout`. The first must stay exact, and the second's cosine must stay above
  0.99.
- Once 8 weeks of outcomes are in: the photo value on the last finished windows (`photo_value.py`, with vs without
  photos). Alert if the pre-launch units-captured gain falls below about +0.01.

## What it is worth

The season simulation of E16 (E47: price 1, cost 0.40, outlet 0.20 after week 8; each department buys its weeks 2–8
demand, part before launch by the pre-launch score and the rest after 2 days of sales by the day-2 score). The
photo value is the margin of the frozen default minus the same model without photo features, each at its own best
pre-buy share. It is measured on the 7 rolling windows of five independent Villoid-size replica samples (2% of
customers each, online), seed 0 (`photo_value.py shipvalue`, `ship_value.txt`).

| Replica sample | Scored launches | Pre-launch units captured, with / without photos | Day 1, with / without | Margin value, 2-week reorder lead | Windows ahead | 4-week lead | Windows ahead |
|---|---|---|---|---|---|---|---|
| 0 | 12,318 | 0.475 / 0.464 | 0.486 / 0.460 | +0.73 | 6/7 | +0.72 | 6/7 |
| 1 | 11,832 | 0.456 / 0.434 | 0.463 / 0.437 | +0.93 | 7/7 | +0.95 | 7/7 |
| 2 | 12,025 | 0.498 / 0.481 | 0.495 / 0.479 | +0.63 | 5/7 | +0.74 | 7/7 |
| 3 | 12,302 | 0.460 / 0.448 | 0.471 / 0.453 | +0.78 | 6/7 | +0.84 | 7/7 |
| 4 | 12,371 | 0.494 / 0.459 | 0.473 / 0.463 | +0.93 | 7/7 | +0.91 | 7/7 |
| **Mean [range]** | | | | **+0.80 [+0.63, +0.93]** | | **+0.84 [+0.72, +0.95]** | |

**Expect +0.6 to +0.95 points of the achievable gross margin, about +0.8 on average**. With a 60% intake margin that
is about 0.4–0.55% of sales, roughly €50k a year per €10M of sales. The network adds about +0.15 points on top
(sample 0: +0.96 / +0.94 with it), but the holdout didn't confirm its day 1–3 gain (E30). These are in-sample windows,
so treat the low end as the planning figure. The ranges are sampling ranges of the Villoid-size data (different 2%
customer draws), with one model seed.

## New brands: the alignment holds in the shipped configuration

E24 tested brand alignment with the network on. It is repeated here on the frozen default
(`style_robust.py mixed --window 2019-10-01 --no-mlp [--fix align]`, `ship_robust.txt`). A random half of one H&M
window's launches is re-photographed synthetically, as if from a new brand. Its fair share of each department's top 10%
is 46.5%.

| Photo change for the new brand | Ridge photo score shift, unaligned (SD) | Share of the picks before launch / day 1 / day 2, **unaligned** | **aligned** (shipped) |
|---|---|---|---|
| none (sanity) | +0.00 | 52.6% / 48.7% / 45.2% | 53.0% / 49.1% / 45.2% |
| pure-white background | −5.46 | 0.9% / 2.2% / 5.7% | 47.0% / 47.0% / 42.6% |
| beige background | −3.89 | 1.7% / 7.8% / 12.6% | 47.8% / 47.0% / 44.3% |
| dark background | −5.45 | 0.4% / 1.7% / 7.4% | 46.5% / 47.0% / 42.6% |
| warmer light (+12% red) | −2.57 | 14.3% / 17.8% / 21.3% | 49.1% / 47.4% / 45.2% |
| cooler light | −2.74 | 10.4% / 16.1% / 18.7% | 49.1% / 47.0% / 47.0% |
| low resolution | −1.73 | 25.7% / 26.1% / 25.7% | 50.4% / 47.4% / 43.9% |

Without alignment the no-network model shuts a differently shot brand out as badly as the full model did (E22).
With it, the brand keeps 42.6–53.0% under every change tested. That is why alignment, not E22's `PROBE_DROP_WHITE`
with no PCA, is the brand-robust setting of the default: it keeps the 8 PCA dimensions and leaves the house's own
scores untouched. Needed for it: a `brand` label on every article, and 100+ photos per brand for its offset (E24).

## If photos are scarce at first (E35)

Embedding a week's launches takes under a minute, so compute is never the reason to embed only part of the
catalogue. Missing photos can be:
- **Upper-body garments** hold 59% of the default's photo value, +1.16 points [+0.89, +1.51]. They are about 44% of
  launches.
- **Swimwear and full body** hold 13% each.
- **Ranking single departments** by their past photo gain doesn't concentrate the value much. Ranked on the design
  windows and confirmed on windows 4–6, the top 10 departments (19% of launches) keep 40% and the top 20 (43%) keep 53%
  (`photo_value_depts.txt`).

## What is not in the default, and why

- **The photo + text network:** off. It is worth about +0.15 points more in-sample, but out of sample its day 1–3
  gain wasn't confirmed (E30). Turn it on with `--network` once a few months of live picks confirm it under the keep
  rule.
- **Readable-trait checklist or pixel statistics instead of CLIP:** no. They recover about 0% and 12–16% of the photo
  value (E26, E27).
- **A second image encoder:** no. It hurts (E29). ViT-B/16 instead of L/14 is equal within noise and cheaper to embed.
  Switching is a change to validate, not a free swap.
