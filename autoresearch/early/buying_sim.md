# E26 buying simulation on the final model (E18a) and purchases-only (32857a7), seed 0, 7 windows

Initial buy 70% split equally before launch; reorder 30% after 2 days of sales.
Total demand 3,611,015 units.

| reorder policy | sold % of demand | unmet demand on winners % | overstock on losers % | reorder on winners % | extra units sold vs equal |
|---|---|---|---|---|---|
| equal | 66.7 | 67.2 | 31.4 | 9.2 | +0 |
| naive_top | 62.1 | 57.6 | 24.0 | 25.8 | -164,725 |
| purch_top | 63.4 | 53.3 | 22.1 | 30.3 | -118,853 |
| final_top | 63.9 | 51.6 | 21.7 | 32.5 | -100,732 |
| naive_prop | 68.6 | 60.0 | 27.0 | 16.5 | +68,122 |
| final_prop | 69.6 | 61.8 | 28.0 | 14.3 | +104,319 |

- final_top vs naive_top: more sold in 6/7 windows, +63,993 units (+2.85%)
- final_top vs purch_top: more sold in 6/7 windows, +18,121 units (+0.79%)
- final_prop vs naive_prop: more sold in 5/7 windows, +36,196 units (+1.46%)
