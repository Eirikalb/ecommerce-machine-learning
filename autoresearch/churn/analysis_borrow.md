# C133: borrowing a big retailer's model

The full churn model and BG/NBD fitted on full H&M (stores and online, 717k active customers a date) at each of the 13 four-weekly wave dates of the C112 year, then applied as is to the Villoid replica (5 samples, online only, about 10k active customers a date), every feature computed from the replica's own purchase log. Level shift: one logit constant so the mean prediction equals the replica's churn rate at its latest training cutoff. Money: the C112-year programme (cadence (a) + day-14 nudge, 35% returns).

| model | PR-AUC | 5% list reach | level error (points) | programme at 10% a year | share of net revenue | vs own model at 10%, mean (per sample) |
|---|---|---|---|---|---|---|
| replica's own full model (C112) | 0.848 | 20.3% | 4.0 | €22.0k | 1.29% |  |
| BG/NBD on the replica × spend (C127) | 0.835 | 20.3% | 5.0 | €22.1k | 1.29% | €+32 (€-120 – €+172) |
| H&M-trained model, as is | 0.855 | 20.8% | 3.6 | €22.2k | 1.30% | €+231 (€+145 – €+393) |
| H&M-trained model, level shifted to the replica | 0.855 | 20.8% | 3.3 | €22.3k | 1.30% | €+254 (€+96 – €+449) |
| 50/50 blend: own + H&M-trained (level shifted) | 0.854 | 20.8% | 3.6 | €22.2k | 1.30% | €+192 (€+100 – €+246) |
| BG/NBD fitted on H&M × spend | 0.832 | 20.2% | 7.0 | €22.0k | 1.28% | €-20 (€-221 – €+138) |

PR-AUC against the replica's own model, per sample: BG/NBD on the replica × spend (C127) -0.0135 (-0.0153 – -0.0124); H&M-trained model, as is +0.0068 (+0.0056 – +0.0076); H&M-trained model, level shifted to the replica +0.0068 (+0.0056 – +0.0076); 50/50 blend: own + H&M-trained (level shifted) +0.0062 (+0.0055 – +0.0066); BG/NBD fitted on H&M × spend -0.0161 (-0.0180 – -0.0142).

The donor on its own customers (a 50k check sample a date): PR-AUC 0.828, churn 60.3%. BG/NBD parameters (r, α, a, b) on H&M at the first and last date: [0.71, 6.57, 0.05, 1.12], [0.57, 6.64, 0.12, 1.98].

- **A model trained on the big retailer ranks the small one's customers better.** PR-AUC 0.855 against 0.848 (+0.0068, higher on every sample and more than the own model's spread across samples, 0.0035); the 5% list reaches 20.8% of the value at risk against 20.3%; the level misses by 3.6 points against 4.0 (3.3 after the shift). About 14 times more training rows (up to 600k a date against about 40k) outweigh the mismatch: stores in the training data, and product and postal statistics that on the replica rest on few customers.
- **The money barely moves:** €+231 a year at 10% (+1.0%), higher on 5 of 5 samples but inside the own model's range across samples (€968). As in C127 and C130, the list's money is set by trailing spend; the blend adds nothing over the borrowed model alone.
- **BG/NBD does not transfer:** H&M's parameters, fitted on store and online customers, rank the online replica worse (0.832 against 0.835) and miss the level by 7.0 points. Its four numbers describe how often H&M's customers buy, which is not how often an online shop's do.
- **An upper bound.** The donor is the same retailer: the same assortment, prices and country, and its training data includes the replica customers' own past purchases (never their test windows). A real bigger business's model would fit less well. For Villoid: a model from a bigger, similar business is worth taking for ranking if one is on offer, with the level reset to its own churn rate; it does not change the case's money, and BG/NBD × trailing spend stays enough to start.

