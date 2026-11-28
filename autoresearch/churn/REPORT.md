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
| **final model + value-aware targeting** | **0.827** | **0.772** | **1.53×** | **25%** |

Run-to-run noise is about ±0.0003 PR-AUC, and every change below was checked on all six dates.

## What moved the needle (in order of size)

1. **A classic customer-lifetime model as an input (+0.007).** BG/NBD, a 4-parameter "purchase rate + dropout"
   model from 2005, fitted in 2 s with no labels, beats RFM regression on its own (0.803). Its strength is
   shrinkage: it knows a customer with two purchases is uncertain.
2. **Customer attributes (+0.003).** Age and newsletter/club flags. A retailer's CRM and email engagement would be
   stronger here.
3. **Neighbours (+0.002).** The historical churn rate of other customers at the same (very granular) postal code:
   households and buildings shop, and leave, together. Its gain was largest in the lockdown window.
4. **What people buy (+0.002).** Customers whose favourite department is fading from the assortment, and
   bargain hunters, churn more.
5. **Same season last year (+0.001).** Whether the customer bought in this window a year ago (Christmas, sales).
   It grows with history: a retailer with 3+ years of data gets it in every window.

What did **not** help: trend slopes, survival/time-to-event modelling (+0.0004), separate models for new vs loyal
customers (−0.003), the neighbourhood's activity right now, more training data, bigger models. Above about 0.825,
purchase data alone runs out of signal.

## The biggest lever is not the model: it is whom you contact

- Contact the 10% **most likely to churn** and you reach mostly one-time, low-spend buyers: 92% of them do churn,
  but they hold only **7%** of the value at risk (random contact: 10%).
- Rank by **expected lost value = P(churn) × recent spend** instead and the same 10% holds **33%** of the value at
  risk (5×). Within the top-20% spenders, 25% vs 18%. This costs nothing: it re-ranks the same predictions.
- Half of that group (55% churn) would have bought anyway. The next step is a **randomised holdout** to measure
  uplift (who changes behaviour when contacted), not more prediction accuracy.

## For value-based ad bidding

- Use two value models: one tuned for **ranking** (L2 on log spend, Spearman 0.48 with actual spend) and a
  **Tweedie** model for **money**. The log model under-predicts total spend by 45–65%; the Tweedie model's total is
  within −16% to +23% per window, and its top decile holds 36–41% of actual spend.
- The remaining money error is a **market-wide level shift** (Christmas, lockdown, reopening): churn probabilities
  are well-ordered and calibrated within a window, but the average misses by up to 7 points (0.63 predicted vs
  0.56 actual at the June 2020 reopening). Correct the level with the trading forecast before converting to bids.

## Where the model is blind

- **Loyal customers who simply stop** (12+ purchase days a year, high spend) are the costliest misses; nothing in
  purchase history flags them. Returns, browsing, email opens and service contacts are the data to add.
- Single-purchase newcomers are 23% of the base and churn 86%; the model can barely tell them apart (ROC 0.65). A
  second-purchase programme is a product question, not a modelling one.

## Caveats

- Customer attributes are a snapshot from the end of the data, not point-in-time. One placeholder postal code (3%
  of customers, 81% churn) may reflect deleted accounts. It is excluded from the headline (including it: 0.8275).
- Offline metrics only. No returns, margins or contact costs are in the data.

*Details per experiment: `agenda.md`; analysis tables: `analysis_best_full.md`; all runs: `results.tsv`.*
