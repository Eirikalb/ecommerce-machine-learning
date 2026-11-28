# Villoid daily pipeline (demo on the Villoid-sized replica of H&M) — E81

What a daily run looks like for a small online retailer, end to end, on the replica (online purchases only, 2% of
H&M's customers: about 445,000 purchases over two years). Every step is one command. `PY` is
`/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python` and `E` is `autoresearch/early` (use absolute
paths in practice).

## 1. Data in (once, then append daily)

```bash
$PY $E/make_villoid_replica.py ~/.cache/hm_villoid 2
```

For Villoid itself, this step is replaced by an export with the same three tables:
- `transactions.parquet`: `t_dat, cid, article_id, price, sales_channel_id`;
- `articles.parquet`: product attributes, `prod_name`, `detail_desc`, department, colour, `product_code` as the
  style ID;
- `customers.parquet`.

Product photos are embedded once with the images loop's `clip_embed.py` into `~/.cache/hm/clip_vitb32.parquet`.
Weather comes from `fetch_weather.py`.

## 2. Calibration and planning dumps (weekly, not daily)

```bash
$PY $E/plan_dump.py 0,1,2,3,4,5,6 <pdumps> --data ~/.cache/hm_villoid --min-group 15
```

Run it twice if it stops at the time budget; it resumes. This step:
- trains the lean model and the pre-launch (W=0) model on rolling windows;
- saves forecasts, ranges and early sales per launch;
- provides the P(winner) calibration and the planning simulations below.

## 3. The two forecasts and the buyer's sheet (daily)

```bash
$PY $E/buyer_sheet.py 2020-06-20 $E/sheets/villoid_sheet_2020-06-20.csv --calib <pdumps> --calib-pat 'plan{}.npz' --data ~/.cache/hm_villoid
```

It takes about 2 minutes. For every product launched in the last 3 days:
- the pre-launch and early-sales forecasts;
- calibrated P(winner) and P10/P50/P90 for weeks 2–8;
- a target stock from the range (`target_stock`) and from the count-based Poisson rule (`target_stock_poisson`,
  the default for reorders at this volume, E77);
- the top 3 reasons.

The sample `sheets/villoid_sheet_2020-06-20.csv` has 184 launches in 65 departments. Excerpt (Dress department):

| Product | Colour | Days | Units so far | P(winner) | P10 / P50 / P90 | Poisson target | Top reasons |
|---|---|---|---|---|---|---|---|
| Oriane Dress | Green | 2 | 1 | 0.20 | 0 / 3 / 14 | 6 | + photo; + price vs department; + section |
| Picasso | Black | 1 | 1 | 0.18 | 0 / 6 / 19 | 8 | + photo; + colour; + department |
| Picasso | Off White | 1 | 1 | 0.13 | 0 / 5 / 19 | 7 | + photo; + section; + colour |
| Janeiro Dress | Light Green | 2 | 2 | 0.11 | 0 / 5 / 14 | 6 | + photo; − colour; + price vs department |

At this volume every product has sold one or two units, so the photo, price and department history drive the
ranking (E72). Reorder = Poisson target − stock on hand.

## 4. Season planning (before each season)

```bash
$PY $E/plan_sim.py <pdumps> $E/villoid_plan_sim.md
```

```bash
$PY $E/plan_sim2.py <pdumps> $E/villoid_plan_sim2.md
```

These give the best pre-buy share for your supplier lead time (70% with 2-week reorders, 90% with 4-week), the
open-to-buy split across departments, and the drop-ship mix (E47–E52, Poisson reorders by default).

## 5. What it is worth (replica, 7 periods)

+3.3 points of gross margin with 2-week reorders, +3.0 with 4-week, +4.0 with 40% of brands on drop-ship terms.
With a day-1 views feed, that rises to +4.7 (weak), +7.7 (moderate) or +13.0 (strong signal) in simulation (E78).
See `BRIEF.md`.
