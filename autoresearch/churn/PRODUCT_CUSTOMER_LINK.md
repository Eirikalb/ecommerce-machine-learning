# Product to customer value: the link the early-winner case is missing

The early-winner case's operating plan lists "customer value per product: not linked" as a gap. This note closes
it. It says what each launch is worth in customers as well as in units, and what that changes for buying.
Evidence: C108–C110 (`prodcust.py`, `analysis_product_customer.md`, `analysis_product_customer_villoid.md`,
`case_data.json` key `c108_c110`). Descriptive work uses full H&M; the money uses the Villoid replica and its four
alternative samples (C104).

## In one paragraph

A launch's customer value is mostly its unit margin. New customers are 8.4% of a launch's early buyers. Credited
by their share of the first basket, their 12-month margin adds 11–23% to each unit's own margin: most on cheap
items such as socks and accessories, least on shoes. That share is stable by product group and price band, but it
cannot be measured for a single launch: realised per-launch values are noise (split-half reliability 0.23).
Weighting units by their buyers' total value (ranking ii) changes about a fifth of the winners. It favours launches
that loyal customers buy, and those customers would have spent the money anyway. As a reorder rule it **lost**
2–11% of incremental value: −42k NOK a year at Villoid (−35k to −47k across five samples). Ranking by margin plus
new-customer value (iii) gains +19k NOK a year (+14k to +30k). Margin alone gains about as much (+25k). **For the
early-winner case: value each forecast unit at its margin plus a per-category new-customer allowance from
`product_value_per_unit.csv`. Do not weight units by their buyers' value.**

## Definitions

- **Launch:** an article whose first sale in the data falls between 2019-06-01 and 2020-07-28. This is
  `early_prepare.py`'s eligibility, with 56 days of follow-up; full H&M has 37,796 such launches. Weeks 0–8 =
  days 0–55 after the first sale; weeks 2–8 = days 7–55, the early-winner target.
- **New customer:** a customer whose first purchase in the data (from Sep 2018) is on that day. A new customer
  is credited to each launch in the first basket by that launch's share of the basket's spend. A first basket
  spans 3.0 launches on average.
- **Customer value:** spend after the purchase day, over 6 or 12 months.
  - Realised where the data allows: 6 months for launches up to Jan 2020, 12 months up to Jul 2019.
  - Otherwise predicted by a time-respecting model at the purchase. This is C50's new-customer model extended to
    returning buyers. It is retrained every 28 days on purchases whose outcome had ended, and its Spearman with
    realised 6-month value is 0.64–0.68.
  - One aggregate look-ahead: each class (new, returning) is rescaled to its realised level over the period. The
    data's short history makes early "new" customers impure, and the raw model over-predicts 1.2–2.3×.
  - 12 months = 6 months × 1.89 (new) or × 1.84 (returning).
- **Money:** 1 data unit = 4,700 NOK (C70, the parent's C63); gross margin 50%. Returning buyers' value is
  *reached*, not *created*. Incremental value = margin on the units plus the new customers' credited 12-month
  margin.

## What we found

**C108, acquisition value per launch (full H&M).**

| | value |
|---|---|
| new customers among weeks 0–8 buyers | 8.4% (launches with 50+ buyers: median 7.7%, 10th–90th percentile 3.9–13.2%) |
| new customers' realised value after the first order | 6 months 0.123 units (~€50 at the replica scale); 12 months 0.234 (~€96) |
| all early buyers' predicted 6-month value | 0.646 units (new ones 0.121) |
| reliability of a launch's realised new-customer value index | split halves Spearman 0.13; full index 0.23 |
| predicted index at week 8: reliability / correlation with realised | 0.67 / 0.41; quintiles of predicted 1.03 → 1.85 realise 1.04 → 1.61 |

- Which launches bring high-value new customers? Full-body garments (index 1.57), shoes (1.50), lower body (1.42),
  ladieswear (1.38) and pricier items within a department. By product type: swimsuits, boots, skirts, sandals,
  dresses and sneakers. At the bottom: socks and tights (0.93), accessories (1.14), nightwear, and by product type
  hoodies, caps and necklaces.
- Swimwear and hoodies bring the most new customers (10.6% and 9.8% of their buyers), but hoodie customers are
  worth little.
- Index 1.00 is the average new customer of the same weeks. A launch's new customers average above 1 because big
  first baskets touch several launches. Credit-weighted, the index is 1.04.

**C109, do winners change? (full H&M, top 10% per department × 13-week period, 473 groups.)**

| ranking on weeks 2–8 | overlap with (i) | units | gross margin | buyers' value reached | new-customer value acquired |
|---|---|---|---|---|---|
| (i) units, the early-winner target | 100% | 100% | 100% | 100% | 100% |
| (ii) units × buyers' 12-month value | 78% | 97.7% | 100.3% | 102.4% | 95.1% |
| (iii) margin + new-customer value | 68% | 92.8% | 108.1% | 95.0% | 106.9% |
| margin alone, for reference | 68% | 92.5% | 108.2% | 95.2% | 104.5% |

- (ii) moves the winners slightly up the price ladder: the department's top price fifth goes from 11% to 13% of
  winners. Dresses, skirts and leggings move up; T-shirts, hoodies and necklaces move down.
- (iii) moves the winners strongly to price: the top price fifth goes to 30% of winners and the lowest from 27% to
  10%. It overlaps margin alone by 91%: new-customer value is 12% of (iii). Swimsuits and hoodies move up on new
  customers.
- Ranking (ii) on realised value overlaps (i) by 72% and the predicted (ii) by 84%, so the predicted value tells the
  same story.

**C110, the money of switching reorder rules (Villoid replica, five samples).** At day 28 a buyer reorders the
top 10% of launches per group. Assumption: the reorder brings the launch's actual weeks 5–8 sales.

| rule at day 28 | incremental value vs (i), NOK a year | with realised new-customer value | buyers' value per unit | weeks 5–8 units |
|---|---|---|---|---|
| (ii) units × buyers' value | −41.7k (−47.2k to −35.2k) | −16.3k (−25.1k to −4.1k) | +3.7% | −11.3% |
| (iii) margin + new-customer value | +19.4k (+14.2k to +30.3k) | +10.5k (+5.9k to +16.9k) | +1.8% | −8.7% |
| margin alone | +25.5k (+14.7k to +32.6k) | +14.3k (+9.7k to +17.2k) | +2.6% | −8.4% |

- The reorders under rule (i) carry about 429k NOK a year of incremental value.
- Full H&M, with no small-sample noise, shows the same thing: (ii) −2.3% (realised −1.4%), (iii) +6.1% (+5.2%),
  margin alone +6.9% (+5.7%).
- With perfect foresight, (ii) at Villoid's size picks single-unit launches bought by one valuable customer:
  −157k NOK a year.

## What the early-winner case should do with it

1. **Value per unit = unit gross margin + a new-customer allowance per category.**
   - `product_value_per_unit.csv` has 45 rows: product group × price band within department, aggregates only, in
     data price units.
   - Each row gives `margin_per_unit`, `new_customer_margin_per_unit` and the scale-free
     `new_customer_share_of_unit_margin` (10–26% by row, 11–23% by product group), plus `new_customers_per_unit`
     and `buyer_value_per_unit_vs_department`.
   - Multiply forecast weeks 2–8 units by `margin_per_unit × (1 + new_customer_share_of_unit_margin)`.
2. **Keep the allowance per category, not per launch.** One launch's new customers are too few to measure. The
   predicted index is reliable at product-type level, and a per-launch term at day 28 added noise: (iii) did no
   better than margin alone.
3. **Do not rank by buyers' total value.** It is reach, not value created, and it cost money as a reorder rule.
4. **Rank on margin rather than units where the decision is about money.** This is the larger effect: about +6–8%
   of incremental reorder value, against a few percent from customers.

## Caveats

- **Credit:** new customers are credited to the launches in their first basket by spend share. Whether a launch
  *caused* the acquisition is not identified; this is the natural attribution, not an experiment.
- **Purchases only:** full H&M mixes stores and online, and Villoid is online only. The replica runs confirm the
  direction. Customer value is gross spend before returns, and the pricier, full-body items have the higher return
  rates in fashion.
- **Model:** one aggregate look-ahead (class levels) and one fixed scale factor (12 months ÷ 6 months). Rankings
  inside a class are time-respecting.
- **Stand-in assumption:** "the reorder brings the launch's weeks 5–8 sales" stands in for the early-winner case's
  stock simulation. Plugging the allowance into `plan_sim` would test it properly.

## Reproduce

Run each command from `autoresearch/churn` with the project venv. The replicas take seconds; full H&M takes about
3 minutes in all, so split `score` over two calls.

| step | command | output |
|---|---|---|
| events | `prodcust.py events --data hm` (and `--data villoid`, `villoid_s1` … `villoid_s4`) | `.cache/prodcust/<data>/` |
| value model | `prodcust.py score --data hm --blocks 0 1 2 3 4 5`, then `--blocks 6 … 17` | `pred182.npy`, `blocks.json` |
| launches | `prodcust.py launches --data hm` | `launches.parquet` (products only) |
| C108–C109 | `prodcust.py report --data hm` | `analysis_product_customer.md`, `product_value_per_unit.csv` |
| C110 | `prodcust.py money --data <each>`, then `prodcust.py money_report` | `analysis_product_customer_villoid.md` |
| case data | `prodcust.py case` | `case_data.json` key `c108_c110` |
| diagnostic | `prodcust.py levels --data hm` | value by purchase block, new vs returning |
