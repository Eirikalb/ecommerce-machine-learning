# C119: how much the money depends on returns (assumption-driven)

**Everything here is an assumption.** The data has no returns. Value is taken net of a return rate: a flat 25%, 35% or 50% of spend, or a variable rate per basket that rises with the number of items and with the share of items whose product type appears twice or more in the same basket (a stand-in for buying several sizes, which the data does not record), scaled to the same 35% spend-weighted mean as the flat case. The churn model, its rankings and the outcomes are unchanged; only the euro value of each basket is cut. Margin 50% of net value; no handling cost per return.

Variable rates: 10th–90th percentile of baskets 15%–39%; 56% of baskets hold two or more items of one product type. Year as in C112/C115 (weekly-refitted model, five samples); the programme is the 4-weekly 5% value list plus the day-14 nudge, customers on both counted once.

| returns | 5% list reach of net value at risk: ranked on gross / net value | net value at risk per 1,000 | €5 voucher break-even | programme margin a year at 10% | share of gross revenue at 5 / 10 / 20% | share of net revenue at 10% |
|---|---|---|---|---|---|---|
| none | 20.3% / 20.3% | €75.4k | 6.1% (5.9% – 6.4%) | €33.9k (€33.0k – 34.5k) | 0.64% / 1.29% / 2.57% | 1.29% |
| flat 25% | 20.3% / 20.3% | €56.6k | 8.4% (8.1% – 8.8%) | €25.4k (€24.7k – 25.8k) | 0.48% / 0.96% / 1.93% | 1.29% |
| flat 35% | 20.3% / 20.3% | €49.0k | 9.9% (9.5% – 10.3%) | €22.0k (€21.4k – 22.4k) | 0.42% / 0.84% / 1.67% | 1.29% |
| flat 50% | 20.3% / 20.3% | €37.7k | 13.4% (12.8% – 14.0%) | €16.9k (€16.5k – 17.2k) | 0.32% / 0.64% / 1.29% | 1.29% |
| variable, mean 35% | 16.0% / 16.4% | €39.5k | 13.3% (12.5% – 14.1%) | €20.1k (€19.7k – 20.4k) | 0.38% / 0.76% / 1.52% | 1.17% |

- **A flat return rate scales every euro down and moves nothing else.** The list reaches the same 20.3%, and the programme's share of *net* revenue stays at 1.29%. It cuts the money in proportion (35% returns: €22.0k a year at 10% instead of €33.9k) and makes vouchers dearer: the €5 break-even rises from 6.1% to 8.4% / 9.9% / 13.4%.
- **Returns that rise with basket size hurt more, at the same 35% average.** The value list's best customers buy big baskets, so their net value shrinks most: the list reaches 16.0% of the net value at risk instead of 20.3%, the €5 break-even is 13.3% (flat 35%: 9.9%), and the programme brings 1.17% of net revenue (0.76% of gross). Ranking on net value recovers only 0.4 points of reach: the value is simply less concentrated.
- **What to do:** log returns per order line from day one (CASE_OUTLINE §10). Until then, quote money net of an assumed 35%, and expect vouchers to need a win-back of about 10–13%, not 6%.

