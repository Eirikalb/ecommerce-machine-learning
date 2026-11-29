# C127: start with the simple model? BG/NBD × trailing spend against the full model

The C112 year on five samples, cadence (a) (5% every 4 weeks, 28-day cap on both arms, 10% holdout), the day-14 nudge, value net of an assumed 35% returns. The full model is the weekly-refitted gradient-boosted churn model; the simple one ranks by BG/NBD P(no purchase in 56 days) × trailing-180-day spend, refitted at every wave (monthly). Means of five samples, min – max.

| | full model | BG/NBD × spend |
|---|---|---|
| 5% list reach of the value at risk (one wave) | 20.3% | 20.3% |
| contacts a year | 6,281 | 6,269 |
| programme margin a year at 5% (share of net revenue) | €11.0k (0.64%) | €11.0k (0.64%) |
| programme margin a year at 10% (share of net revenue) | €22.0k (1.29%) | €22.1k (1.29%) |
| programme margin a year at 20% (share of net revenue) | €44.0k (2.57%) | €44.1k (2.57%) |
| difference at 10%, per sample | | +0.2% (-0.5% – +0.8%) |
| fit time per refit, replica | 44 s | 0.25 s |
| inputs per customer | 74 features | 4 numbers: purchase days, first and last purchase day, spend |
| data needed | purchases with article and channel, the article file, customer age and postal code, product and postal statistics, market and season series | the purchase log alone (customer, day, amount) |

- **The simple model does the job.** Over a year it reaches the same share of the value at risk and brings the same money (+0.2% at 10%, inside ±1% on every sample), at a fraction of a second per refit and with nothing but the purchase log.
- **Why the full model's edge disappears:** its PR-AUC lead (0.851 against RFM's 0.813, CASE_NUMBERS §1) is about *who* lapses; the money is about *whose* lapse costs, and that is mostly trailing spend, which both use. C60 found the same on one wave (BG/NBD 20.5% / 33.1% vs model 20.5% / 33.0%).
- **For Villoid: start with BG/NBD × spend** as a small nightly script on the order table (the `lifetimes` package or 40 lines of SciPy). Keep the full model for what it adds elsewhere: reasons for the CRM text, segment rules, and new data (engagement, returns) when it arrives.

