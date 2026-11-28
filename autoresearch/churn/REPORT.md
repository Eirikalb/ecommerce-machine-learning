# Churn and short-term customer value: what an overnight research loop found

*H&M public purchase log (31M purchases, 1.4M customers, Sep 2018 – Sep 2020) as a stand-in for a multi-brand
fashion retailer. Task: at a date T, for every customer who bought in the last 180 days, predict whether they buy
again in the next 56 days ("churn" if not) and how much they spend. Scored on six rolling dates from Oct 2019 to
Jul 2020, including the COVID lockdowns; every model only sees data from before its date.*

## Result

| | churn PR-AUC | ROC-AUC | churn rate in top 10% ÷ average | lost value reached by contacting 10% of the valuable segment |
|---|---|---|---|---|
| "hasn't bought for a while" (recency rule) | 0.725 | 0.656 | 1.32× | 16% |
| RFM logistic regression (standard practice) | 0.770 | 0.736 | 1.34× | 16% |
| gradient-boosted trees on basic RFM (start) | 0.810 | 0.755 | 1.51× | 17% |
| **final model + value-aware targeting** | **0.830** | **0.775** | **1.54×** | **25%** |

**Robustness.** Final model, two seeds: 0.82967, 0.82944. Each of the last four steps was confirmed on a second
seed; an earlier version scored 0.82663 / 0.82654 / 0.82671 on three (sd 0.00008). Bootstrap 95% intervals per
date are about ±0.0011. The model's lead over RFM is +0.049 to +0.092 per date, each with a paired interval of about ±0.001. It
holds up in COVID: pre-COVID (2 dates) 0.828 vs RFM 0.777; COVID (4 dates) 0.830 vs RFM 0.767. At the June 2020
reopening RFM fell to 0.717 while the model stayed at 0.810.

## What moved the needle (in order of size)

1. **A classic customer-lifetime model as an input (+0.007).** BG/NBD, a 4-parameter "purchase rate + dropout"
   model from 2005, fitted in 2 s with no labels, beats RFM regression on its own (0.803).
2. **Neighbours (+0.003).** The historical churn rate of the customers at the same (very granular) postal code:
   households and buildings shop, and leave, together. Its second half came from computing the rate the way it
   is used, over everyone and only from outcomes known at the date, instead of on the training sample.
3. **Customer attributes (+0.003).** Age and newsletter/club flags. CRM and email engagement would be stronger.
4. **What people buy (+0.002).** Customers whose favourite department is fading from the assortment, and
   bargain hunters, churn more.
5. **Same season last year (+0.001).** Whether the customer bought in this window a year ago.
6. **Dropout boosting (+0.0009).** DART, a boosting variant that randomly drops trees while training, so later trees
   do not just patch earlier ones. The only model-side change that helped; bigger models and stacking did not.
7. **The market's state at the date (+0.0008).** The online share of recent sales and sales vs a year earlier, the
   same for every customer. The model can read customer signals differently in a lockdown; at the June 2020
   reopening it gained +0.003.
8. **What other buyers of the same products did (+0.0006).** For every product and article, how much more often
   than average its past buyers churned, using only outcomes known at the date. Up on all 6 dates and on a second
   seed. A product's buyers say more than its department does (department-level: no gain).

What did **not** help (each below the +0.0005 bar on the full data): image-based taste (CLIP embeddings of what
they bought, drift of recent taste, fit with new arrivals: +0.0002), purchase-sequence features (gap trends,
markdown-only last baskets: 0), stacking the trees with a survival model and BG/NBD (+0.0003), promotion-day
acquisition, weighting recent training dates more (−0.0015), survival modelling alone, separate models for new vs
loyal customers (−0.003), neighbourhood activity now, recency per channel, a neural network as a second model,
more data, older training dates, bigger models, tuning.
At about 0.83, purchase data alone runs out of signal; new signal must come from new data (returns, browsing,
email, service contacts).

## The biggest lever is not the model: it is whom you contact

- Contact the 10% **most likely to churn** and you reach mostly one-time, low-spend buyers: 92% of them do churn,
  but they hold only **7%** of the value at risk (random contact: 10%).
- Rank by **expected lost value = P(churn) × recent spend** instead and the same 10% holds **33%** (5×). It costs
  nothing: it re-ranks the same predictions. **`target_customers.py <date> <budget>`** writes that list with
  P(churn), predicted spend, expected lost value and three reasons per customer; a 5% list covers 21% of the
  spend at risk (random 5%, recency 3–4%, P(churn) alone 3%).
- **What a list is worth** (per 1,000 contacts, top-5% list, 56 days, 50% margin, basket assumed at €40; net
  contribution at win-back rates of 5% / 10% / 20% of the contacted would-be churners):

  | list | value at risk reached | message, no incentive | €5 voucher | break-even win-back with €5 voucher |
  |---|---|---|---|---|
  | expected lost value | €64k | +€1.6k / +€3.2k / +€6.4k | −€0.8k / +€0.7k / +€3.6k | 7.7% (6 months: 4.4%) |
  | P(churn) only | €11k | +€0.3k / +€0.5k / +€1.1k | −€0.2k / −€0.2k / −€0.1k | 37% |
  | random | €15k | +€0.4k / +€0.8k / +€1.5k | −€1.8k / −€1.5k / −€1.0k | 42% |

  The cost of an incentive is the 45% of the list who would have bought anyway and redeem it; a 10%-off voucher on
  these heavy spenders needs a 24% win-back to pay. So: send messages to the value-ranked list, and run a
  **randomised holdout** before spending on incentives, to measure the real win-back (uplift).

## Six months ahead (customer lifetime value)

- A second harness (`horizon6m.py`) predicts no purchase in 182 days and 6-month spend (4 dates, Oct 2019 – Mar
  2020). Churn PR-AUC: model 0.685, BG/NBD 0.634, RFM 0.566, recency 0.503. 6-month spend: rank correlation 0.60 vs
  0.54 for BG/NBD × Gamma-Gamma, but the share of actual spend in the predicted top 10% is almost the same (37.7% vs
  37.3%): for finding the top future spenders the 2005 model is nearly as good.
- A 5% list by expected lost value covers **23% of the 6-month value at risk** (random 5%, P(churn) only 7%).
- **The 56-day model ranks 6-month churn better** than a model trained on 6-month labels (0.696 vs 0.684):
  6-month labels force training on data at least 6 months old, and the neighbour and product statistics need
  outcomes that have ended. Use the 56-day model's ranking; keep the 6-month model for the money level.

## For value-based ad bidding

- Use two value models: an L2 model on log spend for **ranking** (Spearman 0.48) and a **Tweedie** model for
  **money** (total within −19% to +22% per window, its top 10% holds 36–41% of actual spend; the log model
  under-predicts by 45–65%).
- Churn probabilities are well-ordered and calibrated within a window, but the market-wide level misses by up to
  7 points (0.62 predicted vs 0.56 actual at the June 2020 reopening; the market features fix the ranking, not the
  level). Correct the level with the trading forecast.

## Where the model is blind

- **Loyal customers who simply stop** (12+ purchase days a year, top-20% spend: 8–9% of the base, churn 12–21%):
  the model's AP within the segment is only 0.24–0.35. Shrinking baskets, lower prices, channel switches,
  lengthening gaps and narrowing departments add nothing on top of it (≤ 0). Their last months look like stayers'.
- Single-purchase newcomers are 23% of the base and churn 86%; the model can barely tell them apart (ROC 0.65). A
  second-purchase programme is a product question, not a modelling one.

## Caveats

- Customer attributes are a snapshot from the end of the data, not point-in-time.
- **The placeholder postal code is not a leak.** One code holds 120k customers (3–7% of each date's base, churn
  81–93%). If addresses were wiped when accounts lapsed, placeholder customers would never buy again (6% bought in
  the last 28 days of the data), the oldest cohort would hold most of them (2018 cohort 4.4% vs autumn 2019 31%),
  and their share would grow with distance from the snapshot (flat at 3–7%). It looks like a registration route
  that captures no address. All quoted scores hide it; using it is admissible and was worth +0.0009 (0.8275 vs
  0.8266 on an earlier version).
- Offline metrics only. No returns, margins or contact costs are in the data; the € figures rest on the stated
  assumptions (`economics.py` takes margin, voucher and basket value as flags).

*Details per experiment: `agenda.md`; analysis tables: `analysis_best_full.md`, `analysis_6m.md`,
`analysis_economics.md`, `analysis_c17_stack.md`; all runs: `results.tsv`, `results_6m.tsv`.*
