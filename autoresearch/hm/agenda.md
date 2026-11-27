# H&M autoresearch agenda: notes per bet

Metric: full = mean MAP@12 over val weeks 2020-09-02 / 09-09 / 09-16. Merge bar: +0.0003 over the best full score.
Screen = 20% customer sample, last week, mean of 3 seeds (single-seed screens have ~0.001 spread; a 10% screen had
Spearman -0.37 against full scores on 6 variants, 20% had Spearman 0.43 / Pearson 0.84). Baseline full 0.036045.

## B1 candidate expansion — merged, full 0.036402 (+0.00036)
- ItemCF: co-purchase weight exp(-days/14) of the older purchase in each pair, customer score sum sim*exp(-rep_days/60).
  Pair-source recall on the train week rose 0.071 -> 0.083 at the same 74 candidates per customer.
- Trending (last week vs the 4 before, min 30 sales, top 20) was the larger screen win (+0.0007 on top of ItemCF).
- Popular within the customer's top-2 product types, and 40 instead of 20 trending, both hurt. Cutting popular to 30 hurt:
  pruning toward ~100 candidates loses recall the ranker uses; 195 candidates per customer stays.
- Most efficient source per candidate is same-product_code variants (recall 0.044 from 16 candidates).
