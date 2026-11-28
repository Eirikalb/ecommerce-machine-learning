# C89: reproducing the BRIEF.md headlines from a fresh copy

A fresh `git worktree add --detach ~/.cache/hm/repro_churn ee63b2d` (the BRIEF commit), empty `.cache/`, the
commands of `BRIEF.md` run in its order with the repo's `.venv` Python. Each reproduced file was compared with
the committed one (`diff`).

| headline | committed | reproduced | status |
|---|---|---|---|
| 3. churn PR-AUC, H&M (mean of 6 dates) | 0.829674 (RFM 0.770, recency 0.725) | 0.829674 (RFM 0.770122, recency 0.725111) | identical, every date to 6 decimals |
| 1, 2. lists and worth, H&M | 20.9% / 3.5% / 5.0%; +€3,214; 7.7% | crashed; after the fix 20.9% / 3.5% / 5.0%; +€3,214; 7.7% | **bug, fixed** (mismatch 5) |
| 3. churn PR-AUC, replica | 0.851836 (RFM 0.814354) | 0.851836 (RFM 0.814354) | identical |
| 1, 2. lists and worth, replica | 20.5% / 2.6% / 4.7%; +€3,738; 6.0% | same | identical (`diff` empty for `analysis_economics_villoid.md`) |
| 4. bidding, H&M | 1.58× / 1.50× | 1.58× / 1.50× | headline identical; see mismatch 3 |
| 4. bidding, replica | 1.63× / 1.60× | 1.63× / 1.60× | identical |
| 5. payback | month 2–6 online, 5–8 store; replica 2 and 5 | same | identical after the order fix (mismatch 2) |
| 6. segment playbook | +€0.6–1.3k; break-even 23–41% | same | identical |
| 7. department budgets | 34% / 43%; 10.1% / 11.3%; replica 46% / 54%, 12.8% / 14.2% | same | identical |
| 8. markdowns | −1.36; blanket −0.6 to −3.8; targeted ≈ 0 | same | identical |
| 8. price tests | replica largest department 9 / 4 weeks | same | identical (whitespace, mismatch 4) |
| 9. complete the look, H&M | 13.0% vs 3.9% | 13.0% vs 3.9% | identical (`diff` empty) |
| 9. complete the look, replica | 9.6% vs 2.7%; €6k / €15k | same | identical |

The model card's numbers (`modelcard.py`, C91) were also computed on the fresh copy's dumps.

## Mismatches and fixes

1. **`BRIEF.md` would have overwritten a document.** Its replica command was `replica.py lists --out
   analysis_villoid.md`, but `analysis_villoid.md` is a hand-written summary (C60–C62) that only quotes the lists
   table. Fixed: the command now writes `analysis_villoid_lists.md`, which is committed. The numbers match.
2. **Order dependency.** `payback.py` adds its value-based-bidding table only when the new-customer predictions
   (`newcust.py --extra`) exist; run first, it silently leaves the table out. Fixed in `BRIEF.md`: payback runs
   after the bidding step.
3. **`analysis_newcust.md` holds more than one run.** Its sensitivity lines and profile tables come from separate
   runs (`newcust.py`, `--snapshot`, `--profile --extra`; without `--extra` the profile drops its three postal-code
   rows). Re-run with today's code, four lines move in the third decimal: without the C54 features Spearman 0.698 →
   0.699, repeat 0.205 → 0.206, 12-month 1.45× → 1.46×; with the snapshot flags 0.704 → 0.703 and, at 12 months,
   0.581 / 0.249 → 0.580 / 0.250. The committed lines came from base and snapshot runs made at 20:23, before C61
   (commit 186232c, 20:53) changed the postal-code size to count only the data's own customers. The headline run
   (`--extra`) came after C61 and is identical. Fixed: `BRIEF.md` lists the extra runs, and the committed file is
   replaced by the reproduced one.
4. **`analysis_pricetest.md` was edited by hand** after the run (one blank line). Replaced by the script's output.
5. **`economics.py` crashed on H&M** (`KeyError: 'y'`). The C72 replica change put `if x.eur_per_unit:` between
   the 56-day branch and its `else`, so the 6-month branch ran for every H&M 56-day dump. The committed H&M file
   predates C72; the replica path (with `--eur-per-unit`) was unaffected. Fixed: the `else` belongs to the
   horizon test again. With the fix the main checkout (which has the 6-month dumps) regenerates the committed
   `analysis_economics.md` byte for byte. The fresh copy has no 6-month dumps (they come from `horizon6m.py`), so
   its file lacks that table, and its random-list row moves a little (602 → 603 churners per 1,000), because the
   shared random generator is no longer drawn for the 6-month lists. `BRIEF.md` now names the `horizon6m.py` runs.
