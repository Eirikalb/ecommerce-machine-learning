# E126: holdout comparison (Aug 2020 launches, weeks 2-5 outcome, departments with 10+ articles: 1195 articles, 72 departments)

| model | seeds | W1-3 score per seed | mean | W=0 per seed | W=0 mean |
|---|---|---|---|---|---|
| rule-model | 4 | 0.6427 / 0.6536 / 0.6528 / 0.6505 | **0.6499** | 0.5359 / 0.5987 / 0.5666 / 0.5633 | 0.5661 |
| default | 4 | 0.6487 / 0.6662 / 0.6591 / 0.6578 | **0.6580** | 0.5359 / 0.5987 / 0.5666 / 0.5633 | 0.5661 |

Paired differences (seed means), 95% bootstrap intervals:

| comparison | W1-3 difference | over departments | over articles | W=0 difference | over departments |
|---|---|---|---|---|---|
| rule-model - default | -0.0080 | [-0.0213, +0.0047] | [-0.0298, +0.0096] | +0.0000 | [+0.0000, +0.0000] |

Difference rule-model - default by index group (contribution to the W1-3 score; parts sum to the total):

| index group | articles | contribution |
|---|---|---|
| Divided | 245 | -0.0071 |
| Menswear | 58 | -0.0009 |
| Baby/Children | 383 | -0.0006 |
| Ladieswear | 480 | -0.0000 |
| Sport | 29 | +0.0005 |

Difference rule-model - default by product group (contribution to the W1-3 score; parts sum to the total):

| product group | articles | contribution |
|---|---|---|
| Garment Upper body | 639 | -0.0040 |
| Garment Lower body | 183 | -0.0031 |
| Swimwear | 10 | -0.0006 |
| Shoes | 39 | -0.0005 |
| Underwear | 49 | -0.0005 |
| Nightwear | 4 | -0.0000 |
| Socks & Tights | 15 | -0.0000 |
| Cosmetic | 1 | +0.0000 |
| Unknown | 3 | +0.0000 |
| Garment Full body | 169 | +0.0003 |
| Accessories | 83 | +0.0003 |

Difference rule-model - default by department (contribution to the W1-3 score; parts sum to the total):

| department | articles | contribution |
|---|---|---|
| 1643 (Basic 1) | 37 | -0.0044 |
| 1647 (Tops Knitwear) | 28 | -0.0023 |
| 1626 (Knitwear) | 27 | -0.0021 |
| 1343 (Projects Dresses) | 17 | -0.0015 |
| 1612 (Jersey/Knitwear Premium) | 26 | -0.0013 |
| 2032 (Jersey) | 14 | -0.0009 |
| 3708 (Loungewear) | 13 | -0.0007 |
| 5848 (Jersey Fancy) | 13 | -0.0007 |
| 1334 (Casual Lingerie) | 23 | +0.0007 |
| 1344 (Dresses) | 12 | +0.0008 |
| 1212 (Suit) | 12 | +0.0008 |
| 1522 (Blouse) | 24 | +0.0009 |
| 1510 (Blouse) | 10 | +0.0017 |
| 1201 (Outwear) | 28 | +0.0019 |

29 of 72 departments lower; the 5 worst sum to -0.0116 of the total -0.0080.
