# C144: the early-winner loop's keep rule applied to this loop's kept steps

The rule of `autoresearch/early/program.md` (E131), translated to six windows and this loop's merge bar (+0.0005): 1 two seeds, 2 at least 5 of 6 windows up, 3 a gain on the last two windows, 4 bundles part by part, 5 a second scoring at the deployment's design (the replica, C140), 6 a fresh-period check (the four fresh dates, C140). Rules 1–3 replay the logged per-window results. Where seed 1 was not logged, the seed-0 figures are used and rule 1 is marked as not checked.

| step | seeds (base / step) | gain, 2-seed mean | windows up | last two windows | 1–3 | 4 (parts) | 5: replica | 6: fresh H&M | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C1 lifetime model as input (BG/NBD) | 0 only | +0.0074 | 6/6 | +0.0103 | pass (1 not checked) | 5 BG/NBD outputs, one model: not separable | +0.0006 | +0.0004 | kept |
| C2 rich RFM (windows, decay, gaps, overdue) | 0 only | +0.0005 | 5/6 | +0.0012 | pass (1 not checked) | bundle of 4 families, parts not logged | – | – | kept (no fresh-date check) |
| C4 what they buy (mix) | 0 only | +0.0019 | 6/6 | +0.0018 | pass (1 not checked) | bundle (discount, price, online share, departments, fading department), parts not logged | +0.0010 | +0.0004 | kept |
| C5 customer attributes | 0 only | +0.0034 | 6/6 | +0.0042 | pass (1 not checked) | parts logged: age alone +0.0016, flags on top +0.0018 (both over the bar) | +0.0051 | +0.0024 | kept |
| C9 same season last year | 0 only | +0.0009 | 5/6 | +0.0001 | pass (1 not checked) | one block of 5 related features | +0.0004 | -0.0002 | rule 6 fails: switch off |
| C10c neighbours (postal-code churn) | 0 only | +0.0022 | 6/6 | +0.0008 | pass (1 not checked) | rate and code size; size not logged apart | +0.0013 | +0.0037 | kept |
| C19b co-buyers (product and article churn) | 0+1 | +0.0006 | 6/6 | +0.0005 | pass | parts logged: product level alone (C19) +0.0005, article level on top +0.0001 | +0.0002 | +0.0003 | kept |
| C20 postal rate over the whole population | 0+1 | +0.0009 | 6/6 | +0.0005 | pass | a change of computation, not a bundle | +0.0013 | +0.0037 | kept |
| C25/C29 DART boosting | 0+1 | +0.0006 | 5/6 | +0.0012 | pass | DART plus the placeholder-NaN fix (C29, +0.0000) | +0.0063 | -0.0005 | rule 6 fails: switch off |
| C35 market state | 0+1 | +0.0008 | 5/6 | +0.0018 | pass | 2 features: online share, units vs a year earlier | +0.0003 | -0.0005 | rule 6 fails: switch off |

- **Rules 1–3 would have rejected:** none. Rule 1 could not be checked for 6 of 10 steps: seed 1 was logged only from C10c on, and for C10c only on the step's side. C9 passes rule 3 by +0.0001 only.
- **Rule 4 would have rejected one part:** C19b's article-level churn, +0.0001 on top of the product level (+0.0005). C5's two parts (age, flags) each clear the bar. For C2 and C4 the parts were never logged.
- **Rule 5 (the replica) fails nothing:** every step is positive at Villoid's size, DART most (+0.0063).
- **Rule 6 (the fresh dates) would switch off C9, C25/C29, C35:** same season, DART and market state, the three steps whose logged gains were nearest the bar. As the early loop found (E132), the whole model the verdict implies must then be checked, not each part alone: that is C142's pre-registered test.
