# REPRO: re-running the image work's headline numbers from a fresh copy (E17, 2026-11-29)

Every headline number in `REPORT.md` that rests on the image features was re-run from fresh `git worktree` copies
under `~/.cache/hm/repro_images/`. The runs used only the commands documented in REPORT's "How to run it" plus the
`eval_v2.py` lines added there by this check. Result: **everything reproduces**. Numbers that don't involve the
GPU-trained photo network match to the last digit. The ones that do move within the run-to-run spread already
documented for that network. Log: `results_repro.tsv`.

## Setup

```bash
git worktree add --detach ~/.cache/hm/repro_images/head 484e4d2
git worktree add --detach ~/.cache/hm/repro_images/c6493d5 c6493d5
git worktree add --detach ~/.cache/hm/repro_images/d53a95a d53a95a
```

- **Python:** a fresh worktree has no `.venv`, so use the main checkout's
  (`/Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python`). Every script finds its own folder, so it can be
  started from anywhere.
- **Data in `~/.cache/hm/`:** the Kaggle parquet files, `clip_vitb32.parquet` (for d53a95a), `clip_vitl14.parquet` and
  `clip_text_vitb32.parquet` (see REPORT "How to run it" for how to build them). The replica is in
  `~/.cache/hm_villoid` (`make_villoid_replica.py` on `claude/early-v3-ca58e3`).
- **Fresh caches:** a fresh copy has no `.mlp_cache/`, so the photo + text network is retrained on the Mac GPU. That
  is the realistic test: MPS training is not bit-reproducible.

## Results

| Number (REPORT) | Command (in the copy) | Logged | Reproduced | Verdict |
|---|---|---|---|---|
| 7-window score, purchases-only base | `eval_v2.py full --no-log` at c6493d5 | 0.594853 (pre-launch 0.4356) | 0.594853 (0.4357) | exact |
| 7-window score, first image model | same at d53a95a | 0.613276 (pre-launch 0.4935 / 0.2113) | 0.613276 (0.4935 / 0.2113) | exact |
| **E10 gain** (d53a95a − base) | – | +0.0184 | +0.0184 | exact |
| 7-window score, current model | `eval_v2.py full --no-log` at 484e4d2 | 0.6192 | 0.6180 | −0.0012, within noise |
| **Pre-launch units captured / winners caught** | same | 0.566 / 0.255 | 0.568 / 0.258 | within noise |
| **E16a photo value**, replica, 2 / 4-week lead | `photo_value.py dump --data villoid`, `sim` | +0.96 / +0.94 points | +0.98 / +0.95 | within noise, 7/7 both |
| **E16a photo value**, full H&M, 2 / 4-week lead | `photo_value.py dump --data hm`, `sim` | +1.23 / +1.48 | +1.24 / +1.48 | within noise, 7/7 both |
| **E13a cold start**, full H&M, before launch (photo + text + price + attributes) | `transfer_eval.py run --group G` (x3), `report` | 0.455 / 0.451 / 0.388 | 0.455 / 0.451 / 0.388 | exact |
| E13a, transferred full model | same | 0.456 / 0.489 / 0.411 | 0.458 / 0.495 / 0.411 | within noise |
| **E16c cold start**, replica (photo + text + price + attributes; full model) | `transfer_eval.py run --data villoid --group G` (x3), `report --data villoid` | 0.392 / 0.352; 0.409 / 0.378 | identical | exact |
| E16c in-brand reference, replica | same (reads the photo_value dumps) | 0.498 / 0.457 | 0.494 / 0.465 | within noise |

Groups are Ladieswear / Divided / Menswear. In the fresh copy the current model's first two windows (Jun–Sep 2019)
matched the logged run to the digit. The other five moved by −0.006 to +0.001. That is the photo network's
realisation spread: REPORT documents ±0.003 on the 7-window score, and five realisations of E10n gave +0.0025 to
+0.0108. Against d53a95a the fresh realisation gains +0.0047. The four logged seeds averaged +0.0086, and every one
was positive.

**What is exact and what is not.** LightGBM with fixed seeds and 3 threads is deterministic, and so are the ridge
scores, the PCA and every part of the no-image models. So the base, d53a95a, the no-image variants and both
transferred image + text models match exactly. Anything containing `img_mlp` (the photo + text network) moves a
little: on the order of ±0.002 on the score and up to ±0.008 on units captured per group. That covers the current
model, the "with photos" side of E16, the transferred full model (its network carries a department code) and the
in-brand references.

## Mismatches found and fixed

1. **The headline numbers had no documented command.** `eval_v2.py` was not in REPORT's "How to run it", and the
   E10 gain needed the two older commits. Fixed: REPORT now documents `eval_v2.py full --no-log` and the
   detached-worktree route to c6493d5 and d53a95a.
2. **Stale labels.** `photo_value.py` printed "E15a/E15b", the main session's numbering, while REPORT calls the work
   E16a/b. Fixed in the script.
3. **The replica's origin was undocumented.** REPORT now says `~/.cache/hm_villoid` comes from
   `make_villoid_replica.py ~/.cache/hm_villoid 2` on `claude/early-v3-ca58e3`.
4. **A fresh worktree has no virtual environment.** Documented above: use the main checkout's `.venv`.
5. **The in-brand references depend on the network realisation.** For H&M, `transfer_eval.py report` reads the
   committed `predictions/` CSVs, which hold the logged realisation. For the replica it reads the `photo_value.py`
   dumps of whichever realisation produced them. Documented here; the differences are within noise.

No code bug changed a number.

## Not re-run

These are secondary to the image work's headline and were not re-run here: E13e/E13f (learning curve, held-out buying
sim), E14 content analysis, the E15 style-robustness runs, the buying simulation and gallery (they read the
committed predictions), and the 4-seed spreads. Their commands are in REPORT "How to run it".

## Wall clock (Mac, MPS, 3 threads, other loops running)

| Step | Time |
|---|---|
| `eval_v2.py full` at c6493d5 / d53a95a / current (with network training) | 4 / 4.5 / 6.5 min |
| `photo_value.py dump`, replica / full H&M (14 runs each) | 10 / 11 min |
| `transfer_eval.py run`, replica / full H&M (63 runs each) | 25 / 45 min |
| `sim`, `report`, `small` | under a minute each |

About 1 h 45 min in all, in chunks under the 10-minute tool limit; every step resumes from its cache.
