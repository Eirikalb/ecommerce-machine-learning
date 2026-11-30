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

«TBD: brand test, value, checks»
