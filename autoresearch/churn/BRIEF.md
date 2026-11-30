# Keeping, winning and selling more to customers: what the data says

*A one-page summary for management. Tested on two years of H&M's public sales log (31.8M purchases, 1.4M
customers) as a stand-in for our own data, and on a **Villoid-sized replica** (online purchases only, 2% of the
customers: 445,000 purchases, 10–12k active customers at any time). Every model only sees data from before the
date it is scored on. Money is at a fixed scale (mean basket €40 at H&M, €49 on the replica, 50% gross margin).
Details: `REPORT.md`; the model's limits and monitoring: `MODEL_CARD.md`; how to re-run each number: the table
at the end, checked from a fresh copy in `REPRO.md`.*

## The headlines

| | What we found | At Villoid's size |
|---|---|---|
| **1. Whom to contact** | Rank customers by **expected lost value** (chance of leaving × recent spend), not by chance of leaving. A 5% list then reaches **21% of the value at risk**; ranking by chance of leaving reaches 3.5%, a random list 5%. | 20.5% vs 2.6% (random 4.7%) |
| **2. What a list is worth** | Per 1,000 contacts, a message with no incentive earns **+€3.2k** of margin at a 10% win-back. A €5 voucher breaks even only at a 7.7% win-back: most of the list would have bought anyway and redeems it. | +€3.7k; voucher break-even 6.0% |
| **3. The churn model** | Ranks churners at PR-AUC **0.830** against 0.770 for the standard RFM regression, ahead on all six test dates, COVID included. | 0.852 vs 0.814. A simple customer-lifetime model (BG/NBD) × spend gives the same list (20.5%). |
| **4. Bidding for new customers** | Report the first order's value as the conversion value. Each krone then buys **1.58×** the 6-month value of flat cost-per-acquisition bidding; the order value alone gives 1.50×. | 1.63× vs 1.60×: all of it from the order value |
| **5. Payback** | The first order alone pays a 100–200 NOK acquisition cost. At 400 NOK, online customers pay back in month 2–6, in-store ones in month 5–8. | month 2 (Q1 cohort) to 5 (Q3) |
| **6. Segment playbook** | A message pays in every segment (**+€0.6–1.3k per 1,000** at a 10% win-back). A €5 voucher sent to a whole segment never does (break-even 23–41%). | (computed on the replica) |
| **7. Department budgets** | One forecasting model across all departments beats smoothing beyond the next month (error 34% vs 43%, weeks 5–12). The budget it puts in the wrong department falls from 11.3% to **10.1%**. | 46% vs 54%; 14.2% → 12.8% |
| **8. Markdowns (a negative)** | Demand rises 1.36% per 1% price cut, but marking down early slow sellers **loses 0.6–3.8 points of gross margin**. Restricted to price-sensitive departments it breaks even; only a 40% cut from week 4 there gains (+0.3). | No department can be price-tested on its own except the largest. |
| **9. Complete the look** | Suggesting add-ons from what is bought together puts the customer's real next item in the top 5 for **13.0%** of orders, against **3.9%** for department best sellers. | 9.6% vs 2.7%; worth €6–15k of margin a year |

## What to do

1. **Run weekly retention waves to the value-ranked list, with a randomised holdout.** At Villoid's size the classic
   lifetime model × spend is enough to rank; keep the gradient-boosted model for budgets. About 1,300 customers per
   arm detect a 10% win-back; measure on the churn rate, not spend (5× more customers). Refit the model monthly and
   after any market shock: left alone for 40 weeks it loses only 0.002 PR-AUC, because its inputs are recomputed
   each week, but a lockdown cost two to three times that.
2. **No vouchers to whole segments.** Messages to everyone on the list; vouchers only to its top, after the holdout
   shows they pay.
3. **Bid on value.** Send the order value to the ad platforms. Lower bids for sale-day and all-markdown first
   orders (0.8× the average repeat value); raise them for big first orders (5+ items or top-quarter spend: 1.5×).
4. **Stop blanket markdowns.** Use early slow-seller flags to stop reorders, and send inelastic ranges (swimwear,
   lingerie, accessories) straight to the outlet.
5. **Ship a "complete the look" slot built on co-purchase counts.** Judge it on its own add-to-cart rate (about
   1,000 views per arm). Its effect on order value (+0.5%) is too small to measure at our volume.
6. **Set department budgets with one model across departments**, refitted every month.

## Caveats

H&M, not our data. No returns, margins, ad or contact costs are in the data: the euro figures rest on the stated
assumptions. Win-back rates are assumptions until the holdout measures them. Purchase data alone tops out at about
PR-AUC 0.83. The next gains need new data: returns, browsing and email engagement.

## Reproduce

From `autoresearch/churn/` with the repo's `.venv` Python (`python` below), after `~/.cache/hm` (the H&M files) and
`~/.cache/hm_villoid` (`make_villoid_replica.py`, branch `claude/early-v3-ca58e3`) exist. `.cache/` is rebuilt on
first use. Each command runs in under 10 minutes; run the groups in this order.

| headline | commands | where the number is |
|---|---|---|
| 3. churn model, H&M (writes the `best` predictions that 1, 2 read) | `python run_part.py part repro <date> --dump-tag best` for each of 2019-10-22, 2019-12-17, 2020-02-11, 2020-04-07, 2020-06-02, 2020-07-28; then `python run_part.py combine repro --bet C35 --desc repro --status repro` | printed summary and `results.tsv`: score 0.8297, RFM 0.770 |
| 1, 2. lists and their worth, H&M | `python economics.py --out analysis_economics.md` (its 6-month table also needs `python horizon6m.py part c14c <date>` for 2019-10-22, 2019-12-17, 2020-02-11 and 2020-03-24; without it the table is left out) | first table: 20.9% / 3.5% / 5.0%; +3,214; 7.7% |
| 3. churn model, replica (writes the `villoid` predictions) | `python replica.py run best` | `results_villoid.tsv`: 0.852; RFM row 0.814 |
| 1, 2. lists, replica | `python replica.py lists --out analysis_villoid_lists.md`; `python economics.py --data villoid --eur-per-unit 409 --out analysis_economics_villoid.md` | 20.5% / 2.6% / 4.7%; +3,738; 6.0% |
| 4. bidding | `python newcust.py --extra --out analysis_newcust.md`; `python newcust.py --data villoid --extra --out analysis_newcust_villoid.md` (the sensitivity lines and profile tables of `analysis_newcust.md` also need `python newcust.py`, `python newcust.py --snapshot` and `python newcust.py --profile --extra`, then `python newcust.py --extra --report-only --out analysis_newcust.md`) | per-krone rows: 1.58× / 1.50×; 1.63× / 1.60× |
| 5. payback (after 4: its bidding table reads the new-customer predictions) | `python payback.py --out analysis_payback.md`; `python payback.py --data villoid --out analysis_payback_villoid.md` | payback columns |
| 6. segment playbook (after the replica run) | `python playbook.py --out analysis_playbook.md` | message +€0.6–1.3k; break-even 23–41% |
| 7. department budgets | `python deptfc.py --out analysis_deptfc.md`; `python deptfc.py --data villoid --out analysis_deptfc_villoid.md` | WAPE 34% / 43%; budget-share 10.1% / 11.3%; replica 46% / 54%, 12.8% / 14.2% |
| 8. markdowns | `python elasticity.py --out analysis_elasticity.md`; `python markdown_sim.py --out analysis_markdown.md`; `python pricetest.py --out analysis_pricetest.md` | −1.36; blanket −0.6 to −3.8, targeted −0.5 to +0.0; replica largest department 9 weeks |
| 9. complete the look, H&M | `python crosssell.py --data hm --build 2019-10-22 2019-11-05 2019-11-19`; `python crosssell.py --data hm --build 2019-12-03 2020-02-25 2020-05-19 2020-08-11`; `python crosssell.py --data hm --report --train 2019-10-22,2019-11-05,2019-11-19 --test 2019-12-03,2020-02-25,2020-05-19,2020-08-11 --out analysis_crosssell.md` | 13.0% vs 3.9% |
| 9. complete the look, replica | `python crosssell.py --data villoid --build` followed by the training dates (every 14 days from 2019-04-09 to 2019-11-19, 17 dates) and the four test dates; `python crosssell.py --data villoid --report --train <the 17 dates, comma-separated> --test 2019-12-03,2020-02-25,2020-05-19,2020-08-11 --out analysis_crosssell_villoid.md` | 9.6% vs 2.7%; €6k / €15k |
