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

## B2 item embeddings — merged, full 0.036875 (+0.00047 over B1)
- svds (k=32) of the customer x item matrix over 84 days, entries exp(-days/30); its right singular vectors are the
  eigenvectors of the item x item co-purchase matrix. Customer vector = exp(-rep_days/60)-weighted mean, L2-normalised.
- Source: 20 nearest items among the top 3000 by decayed popularity (recall 0.012 from 18 new candidates), plus
  emb_cos for every candidate. All three weeks rose (0.0363 / 0.0363 / 0.0380).
- The 3-seed 20% screen called this -0.00014 vs B1. The screen trains on the sampled customers only, which penalises
  extra candidates and features: use it to catch crashes and big losses, and promote plausible ideas to full runs.
- k=64 with a 1000-item pool and feature-only both screened lower; not run in full.

## B3 feature set — merged, full 0.037362 (+0.00049 over B2)
- Stacked, each run in full: online share for customer and article (+0.00017), discount = last-week mean price /
  8-week mean (+0.00009), customer repeat-purchase propensity (+0.00023). Every step raised at least 2 of 3 weeks.
- Rejected in full: decayed customer x item count, 4-week customer x item count and 2w/8w item popularity together
  (-0.0001). The ranker already has rep_n, rep_days, a_n1w, a_n4w and a_dec, so those were redundant.
- Behavioural signals the ranker lacked (channel, price moves, repeat habit) paid; more windows of the same counts did not.

## B4 training data — not merged (best stays 0.037362)
- 6 label weeks at NEG_FRAC 0.15: 0.037094 (-0.00027) and 25% slower. 4 weeks at NEG_FRAC 0.3: 0.037316 (tie).
- Same as v1: going from 4 to 6 weeks didn't help. Customers with no positives were already dropped. Older label weeks look less
  like the target week than they add in volume; a recency weight per label week is the untried variant.

## B5 ensembling — not merged (best stays 0.037362); stopped when the loop was superseded by v3
- B5a, LambdaRank plus a binary classifier, rank-averaged: 0.036709 / 0.036561 / 0.037935 = 0.037068 (-0.00029).
  All 3 weeks fell, and the run took 1703 s, close to the 1800 s budget. A second objective trained on the same
  features adds cost but not signal.
- B5b, two LambdaRank models (the second with colsample 0.6 and seed+1000), scores summed: committed at 5973ad3 but
  not evaluated. Its full run was stopped during week 1 training. It should take about 1.6x the single-model time,
  so it fits the budget.
