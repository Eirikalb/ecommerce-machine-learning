# C134: the case's headline numbers from a fresh copy of the code

A new `git worktree add --detach` of commit ed318ac at `/Users/eirikalb/.cache/hm/repro_churn/c134-ed318ac`, with an empty `.cache/`, run with the main checkout's `.venv` Python on the same raw files (`~/.cache/hm`, `~/.cache/hm_villoid*`). Commands, from `autoresearch/churn/` in the fresh copy: `run_part.py part repro <date> --dump-tag best` for the six test dates; `replica_sweep.py run <salt>` for salts 0–4; `annual.py score <salt> 0 52` for salts 0–4, then `annual.py simulate`, `annual.py combined` and `annual.py bgonly`. `repro_case.py` compares the fresh copy's caches with this checkout's. **exact** = identical to the last stored digit; **within noise** = different but below the precision the case quotes; **changed** = otherwise.

| number | this checkout | fresh copy | status | from |
|---|---|---|---|---|
| PR-AUC, full H&M, mean of 6 dates | 0.829674 | 0.829674 | exact | run_part.py ×6, best dumps |
| 5% list's reach of the value at risk, full H&M | 20.8683% | 20.8683% | exact | best dumps × trailing spend |
| PR-AUC, Villoid replica (sample 0) | 0.851836 | 0.851836 | exact | replica_sweep.py run 0 |
| 5% list's reach, replica (sample 0) | 20.4799% | 20.4799% | exact | replica_sweep.py run 0 |
| message at 10% per 1,000 contacts, replica (sample 0) | €3,737.9 | €3,737.9 | exact | replica_sweep.py run 0 |
| PR-AUC, replica, five samples | 0.851008 | 0.851008 | exact | replica_sweep.py run 0-4 |
| 5% list's reach, replica, five samples | 20.4423% | 20.4423% | exact | replica_sweep.py run 0-4 |
| message at 10% per 1,000 contacts, five samples | €3,741.0 | €3,741.0 | exact | replica_sweep.py run 0-4 |
| C112 cadence (a) margin a year at 10% | €19,532 | €19,532 | exact | annual.py simulate (5 samples) |
| C112 cadence (b) margin a year at 10% | €11,996 | €11,996 | exact | annual.py simulate (5 samples) |
| C112 cadence (c) margin a year at 10% | €19,188 | €19,188 | exact | annual.py simulate (5 samples) |
| C112 cadence (a10) margin a year at 10% | €30,203 | €30,203 | exact | annual.py simulate (5 samples) |
| C112 cadence (a0) margin a year at 10% | €17,947 | €17,947 | exact | annual.py simulate (5 samples) |
| C115 list + nudge (56-day value) at 10% | €33,874 | €33,874 | exact | annual.py combined (5 samples) |
| C115 list + nudge (182-day value) at 10% | €47,122 | €47,122 | exact | annual.py combined (5 samples) |
| C127 full model at 10% | €22,018 | €22,018 | exact | annual.py bgonly (5 samples) |
| C127 BG/NBD x spend at 10% | €22,050 | €22,050 | exact | annual.py bgonly (5 samples) |

- Full H&M predictions: largest difference in P(churn) over the six dates 0.00e+00.
- Replica sweep: 515 stored numbers compared, largest relative difference 0.00e+00.
- C112 weekly scores: 260 of 260 sample-weeks re-scored, largest difference in P(churn) 0.00e+00.
- C112 cadence table (simulate): 535 stored numbers compared, largest relative difference 0.00e+00.
- C115 combined programme: 160 stored numbers compared, largest relative difference 0.00e+00.
- C127 BG/NBD × spend against the full model: 105 stored numbers compared, largest relative difference 0.00e+00.

**17 of 17 headline numbers are exact**, and every stored number behind them (predictions, per-date and per-sample results) is bit-identical: LightGBM runs deterministically (fixed seeds, `deterministic=True`, row-wise histograms, 3 threads) and every random draw uses a fixed seed. Unlike the C89 reproduction of `BRIEF.md`, no command crashed or depended on order: each step rebuilt its inputs from the raw files in an empty cache. The headlines as quoted: PR-AUC 0.830 (H&M) and 0.852 (replica sample 0; 0.851 over five samples), the 5% list's reach 20.9% and 20.5% (20.4% over five), €3.7k per 1,000 contacts at 10% win-back, C112's cadence table, C115's €33.9k / €47.1k, and C127's €22.0k / €22.1k.

Not covered: the other CASE_NUMBERS sections (their scripts read the same weekly scores, which are identical) and the timings (a weekly replica fit took 20–45 s depending on what else ran).

