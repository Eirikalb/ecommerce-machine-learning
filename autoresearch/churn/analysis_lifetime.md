# C130: stronger classic models for the simple implementation

The 13 four-weekly wave dates of the C112 year on five replica samples; PR-AUC of P(no purchase in 56 days) for the active base, the 5% list's share of the value at risk, and the year's programme (cadence (a) + day-14 nudge, 35% returns). Keep rule: a variant must beat BG/NBD on every sample by more than BG/NBD's own range across the samples.

| variant | PR-AUC | 5% list reach | programme at 10%, share of net revenue | vs BG/NBD at 10%, per sample | fit per date | kept |
|---|---|---|---|---|---|---|
| BG/NBD × trailing spend (C127 baseline) | 0.835 | 20.3% | 1.29% |  | 0.1 s | baseline |
| Pareto/NBD × trailing spend | 0.840 | 20.3% | 1.29% | €-10 (€-97 – €+75) | 1.0 s | no |
| BG/NBD per tenure band | 0.839 | 20.5% | 1.29% | €+58 (€-64 – €+262) | 0.2 s | no |
| BG/NBD per first-basket band | 0.837 | 20.3% | 1.29% | €+12 (€-25 – €+31) | 0.2 s | no |
| BG/NBD on the last 12 months | 0.829 | 20.3% | 1.29% | €-19 (€-53 – €+23) | 0.1 s | no |
| BG/NBD × Gamma-Gamma spend | 0.835 | 18.2% | 1.24% | €-873 (€-1,043 – €-730) | 0.3 s | no |

BG/NBD's own range across the samples: €881 at 10%, 0.5 points of reach. The money is computed on trailing-spend value at risk, so a different value term (Gamma-Gamma) is scored against the measure it does not use.

- **No variant is kept.** Pareto/NBD and BG/NBD per tenure band rank who lapses a little better (PR-AUC 0.840 and 0.839 against 0.835; Pareto/NBD at every date, the tenure bands at most), but the list and the money do not move: within ±€100 a year at 10% on average, far inside the samples' range.
- **Last-12-months BG/NBD is slightly worse**, and Gamma-Gamma spend loses reach because the value at risk is defined on trailing spend; its smoother spend would only help if value were measured as future spend.
- **Plain BG/NBD × trailing spend stays the simple implementation.** The ranking's money is set by trailing spend, not by how lapsing is modelled (as C127 found for the full model).

