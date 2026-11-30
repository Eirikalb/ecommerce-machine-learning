# E126: holdout comparison (Aug 2020 launches, weeks 2-5 outcome, departments with 10+ articles: 1195 articles, 72 departments)

| model | seeds | W1-3 score per seed | mean | W=0 per seed | W=0 mean |
|---|---|---|---|---|---|
| E117 | 4 | 0.6037 / 0.6297 / 0.6133 / 0.6373 | **0.6210** | 0.5094 / 0.4519 / 0.4783 / 0.5344 | 0.4935 |
| pre-E117 | 4 | 0.6487 / 0.6662 / 0.6591 / 0.6578 | **0.6580** | 0.5359 / 0.5987 / 0.5666 / 0.5633 | 0.5661 |
| photos-only | 4 | 0.6712 / 0.6640 / 0.6736 / 0.6595 | **0.6671** | 0.4679 / 0.4997 / 0.4534 / 0.4900 | 0.4777 |

Paired differences (seed means), 95% bootstrap intervals:

| comparison | W1-3 difference | over departments | over articles | W=0 difference | over departments |
|---|---|---|---|---|---|
| E117 - pre-E117 | -0.0370 | [-0.0803, +0.0122] | [-0.0737, +0.0116] | -0.0727 | [-0.2259, +0.0610] |
| E117 - photos-only | -0.0461 | [-0.0869, -0.0009] | [-0.0638, -0.0047] | +0.0158 | [-0.0508, +0.0968] |
| photos-only - pre-E117 | +0.0091 | [-0.0193, +0.0377] | [-0.0272, +0.0287] | -0.0884 | [-0.2228, +0.0080] |

Difference E117 - pre-E117 by index group (contribution to the W1-3 score; parts sum to the total):

| index group | articles | contribution |
|---|---|---|
| Ladieswear | 480 | -0.0376 |
| Divided | 245 | -0.0018 |
| Sport | 29 | +0.0002 |
| Menswear | 58 | +0.0008 |
| Baby/Children | 383 | +0.0014 |

Difference E117 - pre-E117 by product group (contribution to the W1-3 score; parts sum to the total):

| product group | articles | contribution |
|---|---|---|
| Garment Upper body | 639 | -0.0351 |
| Shoes | 39 | -0.0015 |
| Garment Lower body | 183 | -0.0012 |
| Underwear | 49 | -0.0012 |
| Cosmetic | 1 | +0.0000 |
| Unknown | 3 | +0.0000 |
| Nightwear | 4 | +0.0000 |
| Socks & Tights | 15 | +0.0001 |
| Swimwear | 10 | +0.0004 |
| Accessories | 83 | +0.0008 |
| Garment Full body | 169 | +0.0009 |

Difference E117 - pre-E117 by department (contribution to the W1-3 score; parts sum to the total):

| department | articles | contribution |
|---|---|---|
| 1643 (Basic 1) | 37 | -0.0120 |
| 1222 (Suit jacket) | 10 | -0.0119 |
| 1626 (Knitwear) | 27 | -0.0112 |
| 1722 (Trouser) | 15 | -0.0091 |
| 1660 (Jersey) | 15 | -0.0056 |
| 1647 (Tops Knitwear) | 28 | -0.0037 |
| 1641 (Jersey) | 12 | -0.0028 |
| 1444 (Skirts) | 11 | -0.0022 |
| 3708 (Loungewear) | 13 | +0.0011 |
| 1244 (Outdoor/Blazers) | 22 | +0.0013 |
| 1772 (Denim Trousers) | 22 | +0.0013 |
| 1344 (Dresses) | 12 | +0.0042 |
| 1522 (Blouse) | 24 | +0.0050 |
| 1747 (Trousers) | 14 | +0.0082 |

24 of 72 departments lower; the 5 worst sum to -0.0498 of the total -0.0370.
